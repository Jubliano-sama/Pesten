import sys
from pathlib import Path

import pytest
import torch

from privileged_critic import (
    DEFAULT_GAMMA,
    load_privileged_value_checkpoint,
)
from train_puffer_fast import (
    DEFAULT_PRIVILEGED_CRITIC,
    _update_autocast,
    _validate_privileged_target_gamma,
    parse_args,
)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bfloat16_forwards_observe_each_optimizer_step_inside_update_context(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    policy = torch.nn.Linear(1, 1, bias=False, device=device)
    with torch.no_grad():
        policy.weight.fill_(1)
    optimizer = torch.optim.SGD(policy.parameters(), lr=.25)
    inputs = torch.ones(1, 1, device=device)
    forwards = []
    with _update_autocast(device, "bfloat16"):
        for _ in range(3):
            optimizer.zero_grad()
            prediction = policy(inputs)
            forwards.append(float(prediction.detach()))
            prediction.float().square().sum().backward()
            optimizer.step()
    assert forwards == pytest.approx([1, .5, .25])


def _parse(monkeypatch, *extra: str):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_puffer_fast.py",
            "--resume",
            "actor.pt",
            "--output-dir",
            "output",
            *extra,
        ],
    )
    return parse_args()


def test_gamma_0p995_and_matching_mlp_are_defaults(monkeypatch):
    args = _parse(monkeypatch)

    assert args.privileged_critic == DEFAULT_PRIVILEGED_CRITIC
    assert args.privileged_critic.is_file()
    assert args.gamma == DEFAULT_GAMMA
    assert args.decision_reward == pytest.approx(-0.01)
    assert args.draw_reward == pytest.approx(-0.75)
    assert args.gamma == pytest.approx(0.995)
    assert args.gamma**20 == pytest.approx(0.9046104802746175)
    _, critic_payload = load_privileged_value_checkpoint(
        args.privileged_critic, device="cpu"
    )
    assert _validate_privileged_target_gamma(
        critic_payload, args.gamma
    ) == pytest.approx(0.995)


def test_default_privileged_critic_has_explicit_opt_out(monkeypatch):
    args = _parse(monkeypatch, "--no-privileged-critic")

    assert args.privileged_critic is None


def test_privileged_critic_can_be_overridden(monkeypatch):
    replacement = Path("custom.pt")
    args = _parse(
        monkeypatch,
        "--privileged-critic",
        str(replacement),
        "--gamma",
        "0.97",
    )

    assert args.privileged_critic == replacement
    assert args.gamma == 0.97


def test_mismatched_critic_return_target_is_rejected():
    assert _validate_privileged_target_gamma(
        {"target_gamma": DEFAULT_GAMMA}, DEFAULT_GAMMA
    ) == pytest.approx(DEFAULT_GAMMA)
    assert _validate_privileged_target_gamma({}, 0.97) == 0.97

    with pytest.raises(ValueError, match="does not match PPO gamma"):
        _validate_privileged_target_gamma({"target_gamma": 0.97}, DEFAULT_GAMMA)


def test_privileged_discounted_return_targets_support_draw_outcomes():
    from privileged_critic import discounted_return_targets

    remaining = torch.tensor([[2, 1], [2, 1]])
    won = torch.tensor([[False, False], [False, False]])
    draw = torch.tensor([[False, False], [True, True]])
    targets = discounted_return_targets(
        remaining,
        won,
        gamma=1.0,
        decision_reward=-0.01,
        draw_reward=-0.75,
        draw=draw,
    )
    assert torch.allclose(targets[0], torch.tensor([-1.02, -1.01]))
    assert torch.allclose(targets[1], torch.tensor([-0.77, -0.76]))


def test_length_bucketed_persistent_ppo_normalizes_advantages_globally(monkeypatch):
    import temporal_training
    from temporal_observation import (
        OBSERVATION_SIZE,
        PlayerPrivateObservation,
    )
    from temporal_puffer_agent import DecisionInput, TrajectoryStep
    from temporal_puffer_v4 import NativePufferTemporalPolicy

    policy = NativePufferTemporalPolicy(hidden_size=8, num_layers=1)
    optimizer = torch.optim.SGD(policy.parameters(), lr=0.0)

    def make_episode(length: int, won: bool):
        steps = []
        for _ in range(length):
            decision = DecisionInput(
                observation=PlayerPrivateObservation(
                    tuple([0.0] * OBSERVATION_SIZE)
                ),
                public_events=(),
                legal_actions=tuple([True] + [False] * 54),
            )
            steps.append(
                TrajectoryStep(
                    decision=decision,
                    action=0,
                    old_log_prob=0.0,
                    value=0.0,
                )
            )
        return (tuple(steps), won)

    # Short winning episodes vs long losing episodes: per-bucket normalization
    # would re-center both buckets to zero mean, erasing the win/loss signal.
    episodes = [
        make_episode(1, True),
        make_episode(1, True),
        make_episode(5, False),
        make_episode(5, False),
    ]
    seen_batch_means = []
    original_update = temporal_training._ppo_update_prepared

    def spy_update(pol, batch, opt, **kwargs):
        seen_batch_means.append(
            (batch.samples, float(batch.advantages.mean()), kwargs["normalize_advantages"])
        )
        return original_update(pol, batch, opt, **kwargs)

    monkeypatch.setattr(temporal_training, "_ppo_update_prepared", spy_update)
    temporal_training.ppo_update_batched_epochs(
        policy,
        episodes,
        optimizer,
        update_epochs=1,
        minibatch_trajectories=2,
        seed=0,
        target_kl=None,
        gae_lambda=0.95,
        normalize_advantages=True,
        length_bucketed_minibatches=True,
        persistent_prepared_batches=True,
    )

    by_samples = {samples: (mean, norm) for samples, mean, norm in seen_batch_means}
    assert by_samples[2][1] is False
    assert by_samples[10][1] is False
    assert by_samples[2][0] > 0.5
    assert by_samples[10][0] < -0.1
