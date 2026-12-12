export const suits = {
    harten: { name: 'Hearts', symbol: '♥', icon: 'heart', red: true },
    ruiten: { name: 'Diamonds', symbol: '♦', icon: 'diamond', red: true },
    schoppen: { name: 'Spades', symbol: '♠', icon: 'spade' },
    klaveren: { name: 'Clubs', symbol: '♣', icon: 'club' },
    special: { name: '', symbol: '★', icon: 'diamond' },
};

const ordinarySuits = Object.keys(suits).slice(0, 4);
const ranks = ['A', '2', '3', '4', '5', '6', '7', '8', '9', '10', 'K', 'Q'];
const rankNames = { A: 'Ace', K: 'King', Q: 'Queen', J: 'Jack' };
const effects = {
    A: 'Reverse direction', 2: 'Draw two', 7: 'Play again', 8: 'Skip a player',
    J: 'Choose a suit', '★': 'Draw five and choose a suit',
};

export function cardData(number) {
    if (!Number.isInteger(number) || number < 0 || number > 53) return null;
    const key = number < 48 ? ordinarySuits[Math.floor(number / 12)] :
        number >= 50 ? ordinarySuits[number - 50] : 'special';
    const value = number < 48 ? ranks[number % 12] : number === 49 ? '★' : 'J';
    const suit = suits[key];
    const rank = rankNames[value] ?? value;
    const label = number === 49 ? 'Joker' : suit.name ? `${rank} of ${suit.name}` : rank;
    return { ...suit, key, value, label, joker: number === 49, effect: effects[value] };
}

// One source for hand cards, printed examples, and the textures on the Three.js table.
const artwork = new Map();
const illustrations = new Map();
const portraits = { J: 'jack', Q: 'queen', K: 'king', '★': 'jester' };
const typeReady = document.fonts.load('60px "Pesten Display"').catch(() => {});

function illustration(name) {
    if (!illustrations.has(name)) {
        const image = new Image();
        image.src = new URL(`../art/${name}.svg`, import.meta.url);
        illustrations.set(name, image.decode().then(() => image).catch(() => null));
    }
    return illustrations.get(name);
}

function pip(ctx, icon, x, y, size, flip = false) {
    const path = document.querySelector(`#i-${icon} path`);
    ctx.save();
    ctx.translate(x, y);
    const scale = size / 24;
    ctx.scale(scale, flip ? -scale : scale);
    ctx.translate(-12, -12);
    ctx.fill(new Path2D(path.getAttribute('d')));
    ctx.restore();
}

function paintCorners(ctx, card) {
    for (let side = 0; side < 2; side++) {
        ctx.save();
        if (side) {
            ctx.translate(300, 420);
            ctx.rotate(Math.PI);
        }
        ctx.textAlign = 'center';
        ctx.font = '74px "Pesten Display", sans-serif';
        if (card.joker) {
            ctx.fillStyle = '#bf322b';
            ctx.font = '37px "Pesten Display", sans-serif';
            [...'JOKER'].forEach((letter, i) => ctx.fillText(letter, 31, 45 + 32 * i));
        } else {
            ctx.fillText(card.value, 40, 67, 63);
            pip(ctx, card.icon, 40, 99, 46);
        }
        ctx.restore();
    }
}

function paintPips(ctx, card) {
    const count = Number(card.value);
    const place = (x, y, size) => pip(ctx, card.icon, x, y, size, y > 210);
    if (card.value === 'A') {
        place(150, 210, 149);
        ctx.fillStyle = '#ffefc9';
        place(150, 218, 38);
        return;
    }
    if (count < 4) {
        place(150, 105, 78);
        place(150, 315, 78);
        if (count === 3) place(150, 210, 78);
        return;
    }
    const rows = count < 6 ? [93, 327] : count < 9 ? [84, 210, 336] : [75, 165, 255, 345];
    const size = count < 6 ? 61 : 55;
    for (const y of rows) {
        place(103, y, size);
        place(197, y, size);
    }
    if (count === 5 || count === 9) place(150, 210, size);
    if (count === 7 || count === 8) place(150, 147, size);
    if (count === 8) place(150, 273, size);
    if (count === 10) {
        place(150, 120, size);
        place(150, 300, size);
    }
}

async function makeArtwork(number) {
    const canvas = document.createElement('canvas');
    canvas.width = 300;
    canvas.height = 420;
    const ctx = canvas.getContext('2d');
    ctx.beginPath();
    ctx.roundRect(1, 1, 298, 418, 20);
    const card = cardData(number);
    const picture = card ? portraits[card.value] : 'back';
    const [image] = await Promise.all([picture && illustration(picture), typeReady]);
    if (!card && image) {
        ctx.drawImage(image, 0, 0, 300, 420);
        return canvas;
    }
    const paper = ctx.createLinearGradient(0, 0, 260, 420);
    paper.addColorStop(0, '#fffef5');
    paper.addColorStop(1, '#fff2d6');
    ctx.fillStyle = card ? paper : '#c93732';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#d6c6ab';
    ctx.stroke();
    if (!card) return canvas;
    ctx.fillStyle = card.red ? '#d03133' : '#152829';
    paintCorners(ctx, card);
    if (image) {
        if (card.joker) {
            ctx.drawImage(image, 39, 101, 222, 216);
        } else {
            ctx.drawImage(image, 51, 96, 198, 227);
            pip(ctx, card.icon, 150, 60, 53);
            pip(ctx, card.icon, 150, 360, 53, true);
        }
    } else if (picture) {
        pip(ctx, card.icon, 150, 210, 138);
    } else {
        paintPips(ctx, card);
    }
    return canvas;
}

export function cardArtwork(number) {
    if (!artwork.has(number)) artwork.set(number, makeArtwork(number));
    return artwork.get(number);
}

export function paintCard(element, number) {
    const card = cardData(number);
    element.replaceChildren();
    element.classList.toggle('red', Boolean(card?.red));
    element.classList.toggle('joker', Boolean(card?.joker));
    element.setAttribute('aria-label', card?.label ?? 'No discard yet');
    if (!card) return;
    const face = document.createElement('canvas');
    face.setAttribute('aria-hidden', 'true');
    face.width = 300;
    face.height = 420;
    element.append(face);
    cardArtwork(number).then(source => face.getContext('2d').drawImage(source, 0, 0));
    if (card.effect) element.title = `${card.label} · ${card.effect}`;
    else element.removeAttribute('title');
}
