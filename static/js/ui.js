import { paintCard } from './cards.js?v=4';
import './audio.js?v=4';

const adjectives = ['Clever', 'Lucky', 'Sneaky', 'Flying', 'Brave', 'Witty', 'Wild', 'Happy', 'Jolly', 'Quick', 'Cozy', 'Daring'];
const nouns = ['Ace', 'Tulip', 'Fox', 'Clover', 'Panda', 'Robin', 'King', 'Lynx', 'Tiger', 'Otter', 'Goose', 'Jack'];

export function randomName() {
    const pick = words => words[Math.floor(Math.random() * words.length)];
    return `${pick(adjectives)} ${pick(nouns)}`;
}

export function nameError(name) {
    if (name.length < 2) return 'Use at least two characters for your name.';
    if (!/^[a-zA-Z0-9 \-_.!@#$%^&*()]+$/.test(name)) return 'Use letters A–Z, numbers, spaces or simple punctuation.';
    if (/^ai /i.test(name) || name.startsWith('You!')) return 'That name is reserved. Try a different one.';
    return '';
}

for (const el of document.querySelectorAll('[data-face]')) paintCard(el, Number(el.dataset.face));

for (const field of document.querySelectorAll('.nickname')) {
    const input = field.querySelector('input');
    const roll = field.querySelector('.roll-name');
    input.value = localStorage.getItem('playerName') ?? '';
    roll.addEventListener('click', () => {
        let name = randomName();
        while (name === input.value) name = randomName();
        input.value = name;
        input.dispatchEvent(new Event('input', { bubbles: true }));
        if (!matchMedia('(prefers-reduced-motion: reduce)').matches) {
            roll.firstElementChild.animate([{ transform: 'rotate(-180deg)' }, { transform: 'none' }], { duration: 250 });
        }
    });
}

for (const button of document.querySelectorAll('[data-open]')) {
    button.addEventListener('click', () => {
        const dialog = document.getElementById(button.dataset.open);
        dialog.showModal();
        dialog.scrollTop = 0;
    });
}
for (const button of document.querySelectorAll('[data-close]')) {
    button.addEventListener('click', () => button.closest('dialog').close());
}
for (const dialog of document.querySelectorAll('dialog:has([data-close])')) {
    dialog.addEventListener('click', event => {
        if (event.target !== dialog) return;
        const rect = dialog.getBoundingClientRect();
        if (event.clientX < rect.left || event.clientX > rect.right ||
            event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
    });
}

const rules = document.getElementById('rules');
function linkedRules() {
    if (location.hash === '#rules' && !rules.open) rules.showModal();
}
linkedRules();
window.addEventListener('hashchange', linkedRules);
rules.addEventListener('close', () => {
    if (location.hash === '#rules') history.replaceState(null, '', location.pathname + location.search);
});
