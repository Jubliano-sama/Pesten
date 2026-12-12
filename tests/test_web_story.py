"""Keep the opening-hand illustration in the AI story faithful to the web player."""
import re
from pathlib import Path

import pytest

from web_server import GameState, PlayerState, app, get_web_card_data, is_web_card_playable


@pytest.mark.parametrize("players, move, caption", [
    (2, 54, "HERO draws a card."),
    (4, 7, "HERO plays the Eight of Hearts."),
])
def test_story_opening_decision(players, move, caption):
    # The December weights are a local production artifact, optional in a source-only checkout.
    weights = Path(__file__).resolve().parents[1] / "models/best/hero_warm_20261203_min540.pt"
    if not weights.is_file():
        pytest.skip("This checkout does not contain the December HERO weights")
    from web_hero_player import WebHeroPlayer

    html = app.test_client().get("/").get_data(as_text=True)
    top, *hand = map(int, re.findall(r'data-example="(\d+)"', html))
    assert top == 4 and len(hand) == 7
    assert {10, 7} <= set(hand)
    assert caption in html
    assert f'data-players="{players}"' in html
    seats = [PlayerState("hero", "HERO", hand, is_ai=True)]
    deck = [i for i in range(54) if i not in (48, top, *hand)] + [49]
    for i in range(1, players):
        seats.append(PlayerState(str(i), f"Player {i}", deck[:7]))
        del deck[:7]
    card = get_web_card_data(top)
    state = GameState(
        players=seats, current_player_index=0, direction=1,
        current_sort=card["sort"], current_true_number=card["truenumber"],
        penalty_amount=0, game_deck=[top], grab_deck=deck, game_over=False, winner=None,
        turn_count=0, sorts_played=[0] * 5, starting_player_count=players,
    )
    assert {n for n in hand if is_web_card_playable(n, state)} == {7, 10}
    model = WebHeroPlayer(model_path=weights)
    assert model.choose_action(seats[0], state) == move
    # Re-dealing every hidden card while preserving the public counts cannot change this decision.
    for seat in seats[1:]:
        seat.hand, state.grab_deck = state.grab_deck[:7], state.grab_deck[7:] + seat.hand
    assert model.choose_action(seats[0], state) == move
