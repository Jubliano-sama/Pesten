import { paintCard } from './cards.js?v=4';
import { nameError, randomName } from './ui.js?v=4';
import { openTable } from './entry.js?v=4';

const $ = id => document.getElementById(id);
const form = $('room-form');
const nameField = $('player-name');
const codeField = $('room-code');
let joining = false;
let pending = false;

const notices = {
    '#seat-moved': 'Your game is now open in another tab.',
    '#seat-removed': 'You lost your seat after three timeouts.',
};
if (notices[location.hash]) {
    $('notice-text').textContent = notices[location.hash];
    $('seat-notice').hidden = false;
    history.replaceState(null, '', location.pathname + location.search);
}
$('dismiss-notice').addEventListener('click', () => {
    $('seat-notice').hidden = true;
    nameField.focus();
});

function setError(message = '') {
    $('entry-error').textContent = message;
    $('entry-error').hidden = !message;
}

function setJoining(value) {
    joining = value;
    $('code-field').hidden = !value;
    $('main-actions').hidden = value;
    $('join-actions').hidden = !value;
    codeField.required = value;
    setError();
    if (value) codeField.focus();
    else $('join-room').focus();
}

$('join-room').addEventListener('click', () => setJoining(true));
$('cancel-join').addEventListener('click', () => setJoining(false));
document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && joining && !pending && !document.querySelector('dialog[open]')) setJoining(false);
});
form.addEventListener('input', () => setError());
codeField.addEventListener('input', () => {
    const cursor = codeField.selectionStart;
    codeField.value = codeField.value.toUpperCase().replace(/[^A-Z0-9]/g, '');
    codeField.setSelectionRange(cursor, cursor);
});
codeField.addEventListener('paste', event => {
    const pasted = event.clipboardData?.getData('text')?.trim() ?? '';
    const match = pasted.match(/(?:^|\/room\/)([a-z0-9]{6})\/?(?:[?#].*)?$/i);
    if (!match) return;
    event.preventDefault();
    codeField.value = match[1].toUpperCase();
    setError();
});

function busy(value) {
    pending = value;
    form.setAttribute('aria-busy', String(value));
    $('busy').hidden = !value;
    for (const element of form.elements) element.disabled = value;
}

form.addEventListener('submit', async event => {
    event.preventDefault();
    if (pending) return;
    const mode = joining ? 'join' : event.submitter?.dataset.mode ?? 'solo';
    const name = nameField.value.trim() || randomName();
    const code = codeField.value.trim().toUpperCase();
    const error = nameError(name);
    if (error) {
        setError(error);
        nameField.focus();
        return;
    }
    if (joining && !/^[A-Z0-9]{6}$/.test(code)) {
        setError('Enter the six letters or numbers in your room code.');
        codeField.focus();
        return;
    }
    setError();
    $('seat-notice').hidden = true;
    nameField.value = name;
    localStorage.setItem('playerName', name);
    $('busy-label').textContent = joining ? 'Joining room…' : mode === 'solo' ? 'Dealing cards…' : 'Creating room…';
    busy(true);
    try {
        const url = await openTable({ name, code: joining ? code : null, solo: mode === 'solo' });
        location.assign(url);
    } catch (error) {
        busy(false);
        setError(error.message);
    }
});

window.addEventListener('pageshow', event => {
    if (event.persisted) busy(false);
});

const homeTitle = document.title;
function showStory() {
    const active = location.hash === '#ai';
    document.title = active ? 'How this AI was created · Pesten' : homeTitle;
    if (!active) {
        if (location.hash === '#menu') {
            $('story-link').focus({ preventScroll: true });
            window.scrollTo(0, 0);
        }
        return;
    }
    for (const card of document.querySelectorAll('[data-example]:empty')) {
        paintCard(card, Number(card.dataset.example));
    }
    $('story-title').focus({ preventScroll: true });
    window.scrollTo(0, 0);
}
window.addEventListener('hashchange', showStory);
showStory();

// Recorded opening moves from the 3 Dec 2026 web model, replayed against the
// example hand in tests/test_web_story.py. No player's live hand is accessed.
for (const button of document.querySelectorAll('[data-players]')) {
    button.addEventListener('click', () => {
        const example = button.closest('.example');
        const size = button.dataset.players;
        example.dataset.size = size;
        for (const toggle of example.querySelectorAll('[data-players]')) {
            toggle.setAttribute('aria-pressed', String(toggle === button));
        }
        $('duel-choice').hidden = size !== '2';
        $('group-choice').hidden = size !== '4';
    });
}
