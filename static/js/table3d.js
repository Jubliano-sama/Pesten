import {
    AmbientLight, CanvasTexture, CylinderGeometry, DirectionalLight, Group,
    Mesh, MeshBasicMaterial, MeshStandardMaterial, OrthographicCamera,
    PlaneGeometry, Scene, SRGBColorSpace, Vector3, WebGLRenderer,
} from '../vendor/three-r187.js';
import { cardArtwork, cardData } from './cards.js?v=4';

const viewHeight = 6.4;
const surfaceDepth = -.19;
const cardDepth = -.28;
const tilt = Math.PI / 2;

function texture(canvas) {
    const map = new CanvasTexture(canvas);
    map.colorSpace = SRGBColorSpace;
    map.anisotropy = 4;
    return map;
}

function paintedTexture(width, height, paint) {
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    paint(canvas.getContext('2d'), width, height);
    return texture(canvas);
}

function grain(ctx, strength) {
    const { width, height } = ctx.canvas;
    const pixels = ctx.getImageData(0, 0, width, height);
    let seed = 1153;
    for (let i = 0; i < pixels.data.length; i += 4) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        const amount = ((seed >>> 24) / 255 - .5) * strength;
        pixels.data[i] += amount;
        pixels.data[i + 1] += amount;
        pixels.data[i + 2] += amount;
    }
    ctx.putImageData(pixels, 0, 0);
}

function feltTexture(ctx, w, h) {
    ctx.save();
    ctx.scale(w / 2, h / 2);
    ctx.translate(1, 1);
    const pool = ctx.createRadialGradient(0, 0, .1, 0, 0, 1);
    pool.addColorStop(0, '#22915f');
    pool.addColorStop(.63, '#137954');
    pool.addColorStop(.94, '#0f6445');
    pool.addColorStop(1, '#0a4637');
    ctx.fillStyle = pool;
    ctx.fillRect(-1, -1, 2, 2);
    ctx.restore();
    grain(ctx, 32);
    ctx.translate(w / 2, h / 2);
    ctx.strokeStyle = '#fbe5a189';
    ctx.lineWidth = 2;
    for (const inset of [18, 24]) {
        ctx.beginPath();
        ctx.ellipse(0, 0, w / 2 - inset, h / 2 - inset, 0, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([6, 6]);
        ctx.strokeStyle = '#fff3bf69';
    }
    ctx.fillStyle = '#ffeec452';
    for (const dy of [-1, 1]) {
        for (const dx of [-1, 0, 1]) {
            const x = 25 * dx;
            const y = dy * (h / 2 - 43);
            const r = dx === 0 ? 9 : 5;
            ctx.beginPath();
            ctx.moveTo(x, y - r);
            ctx.lineTo(x + r * .8, y);
            ctx.lineTo(x, y + r);
            ctx.lineTo(x - r * .8, y);
            ctx.fill();
        }
    }
}

function woodTexture(ctx, w, h) {
    const tint = ctx.createLinearGradient(0, 0, w * .27, h);
    tint.addColorStop(0, '#b97848');
    tint.addColorStop(.5, '#92522f');
    tint.addColorStop(1, '#da8a4c');
    ctx.fillStyle = tint;
    ctx.fillRect(0, 0, w, h);
    for (let i = 0; i < 215; i++) {
        ctx.strokeStyle = ['#fcbd7352', '#49210e47', '#8242216b'][i % 3];
        ctx.lineWidth = 1 + .68 * Math.sin(i * 1.6);
        ctx.beginPath();
        const y = (i / 210) * h;
        for (let x = 0; x <= w; x += 8) {
            const wiggle = 2 * Math.sin(x * .042 + i * .29) + 7 * Math.sin(x * .009 + i * .05);
            ctx.lineTo(x, y + wiggle);
        }
        ctx.stroke();
    }
    grain(ctx, 13);
}

function ovalShadow(ctx) {
    const glow = ctx.createRadialGradient(128, 128, 72, 128, 128, 127);
    glow.addColorStop(0, '#001916d6');
    glow.addColorStop(.76, '#001916a4');
    glow.addColorStop(1, '#00191600');
    ctx.fillStyle = glow;
    ctx.fillRect(0, 0, 256, 256);
}

function cardShadow(ctx) {
    ctx.fillStyle = '#001912aa';
    ctx.shadowColor = '#001810';
    ctx.shadowBlur = 13;
    ctx.beginPath();
    ctx.roundRect(24, 24, 152, 224, 13);
    ctx.fill();
}

export function mountTable(host, { onLost, onPiles }) {
    const canvas = document.createElement('canvas');
    const settings = { alpha: true, antialias: true, powerPreference: 'low-power' };
    const context = canvas.getContext('webgl2', settings);
    if (!context) throw new Error('WebGL 2 is unavailable');
    const renderer = new WebGLRenderer({ canvas, context, ...settings });
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.domElement.tabIndex = -1;
    host.append(renderer.domElement);
    const scene = new Scene();
    const camera = new OrthographicCamera(-6, 6, viewHeight / 2, -viewHeight / 2, .1, 50);
    camera.position.set(0, 14, 9.2);
    camera.lookAt(0, 0, 0);
    scene.add(new AmbientLight(0xfff8ee, 1.5));
    const key = new DirectionalLight(0xffeed9, 2.45);
    key.position.set(-5, 9, 3.5);
    scene.add(key);

    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    let visible = true;
    let disposed = false;
    let frame = 0;
    let lastCard;
    let startedAt = 0;
    let pileX = 0;
    let width = 0;
    let height = 0;

    function requestRender() {
        if (!frame && visible && !disposed) frame = requestAnimationFrame(render);
    }

    const rail = [];
    function oval(fraction, depth, y, color, map) {
        const mat = map ? new MeshBasicMaterial({ map }) : new MeshStandardMaterial({ color, roughness: .74 });
        const mesh = new Mesh(new CylinderGeometry(1, 1, depth, 160), mat);
        mesh.position.set(0, y, surfaceDepth);
        scene.add(mesh);
        rail.push({ mesh, fraction });
    }
    // A lower lip, walnut rail, brass edging and a recessed green surface.
    oval(.966, .32, -.45, 0x321f19);
    oval(.99, .1, -.29, 0x562b1f);
    oval(.995, .042, -.232, 0xb2773e);
    oval(1, .18, -.125, 0x74412f);
    oval(.996, .038, -.03, 0xdaa059);
    oval(.984, .026, 0, null, paintedTexture(768, 384, woodTexture));
    oval(.92, .025, .02, 0xf3bd6a);
    oval(.909, .02, .04, 0x50371d);
    oval(.901, .012, .055, null, paintedTexture(1024, 640, feltTexture));

    const plane = new PlaneGeometry(1, 1);
    const surface = (material, parent = scene) => {
        const mesh = new Mesh(plane, material);
        mesh.rotation.x = -tilt;
        parent.add(mesh);
        return mesh;
    };
    const shadow = map => new MeshBasicMaterial({ map, transparent: true, depthWrite: false });
    const underTable = surface(shadow(paintedTexture(256, 256, ovalShadow)));
    underTable.position.set(.03, -.7, -.1);
    const soft = shadow(paintedTexture(200, 272, cardShadow));
    const underDeck = surface(soft);
    const underDiscard = surface(soft);
    const deck = new Group();
    const discard = new Group();
    scene.add(deck, discard);
    const back = new MeshBasicMaterial({ color: 0xb62b30, alphaTest: .5 });
    const face = new MeshBasicMaterial({ color: 0xfff6dc, alphaTest: .5 });
    const faces = new Map();
    function loadCard(number, material) {
        if (faces.has(number)) {
            material.map = faces.get(number);
            return;
        }
        cardArtwork(number).then(canvas => {
            if (disposed || (number !== null && lastCard !== number)) return;
            if (!faces.has(number)) faces.set(number, texture(canvas));
            material.map = faces.get(number);
            material.color.set(0xffffff);
            material.needsUpdate = true;
            requestRender();
        });
    }
    loadCard(null, back);
    const layers = Array.from({ length: 10 }, (_, index) => {
        const layer = surface(back, deck);
        layer.position.y = .022 * index;
        return layer;
    });
    surface(face, discard);
    deck.rotation.y = .072;

    function render(now) {
        frame = 0;
        if (!visible || disposed || !width || !height) return;
        const amount = startedAt && !motion.matches ? Math.max(0, 1 - (now - startedAt) / 250) ** 3 : 0;
        discard.position.set(pileX + amount * .51, .101 + amount * .81, cardDepth - amount * .44);
        discard.rotation.y = -.105 - amount * .33;
        if (amount > 0) requestRender();
        else startedAt = 0;
        renderer.render(scene, camera);
    }

    function project(x, y, z) {
        const p = new Vector3(x, y, z).project(camera);
        return { x: (1 + p.x) * width / 2, y: (1 - p.y) * height / 2 };
    }

    function positionTargets() {
        if (!width || !height) return;
        const last = layers.filter(layer => layer.visible).length - 1;
        const elevation = layers[Math.max(0, last)].position.y;
        const draw = project(-pileX, deck.position.y + elevation, cardDepth);
        const top = project(pileX, .101, cardDepth);
        const cardWidth = project(1, 0, 0).x - width / 2;
        const cardHeight = project(0, 0, .5).y - project(0, 0, -.5).y;
        onPiles(draw, top, cardWidth * deck.scale.x + 4, cardHeight * deck.scale.z + 4);
    }

    function resize() {
        if (disposed || !visible) return;
        width = host.clientWidth;
        height = host.clientHeight;
        if (!width || !height) return;
        const viewWidth = width / height * viewHeight;
        camera.left = -viewWidth / 2;
        camera.right = viewWidth / 2;
        camera.updateProjectionMatrix();
        camera.updateMatrixWorld();
        renderer.setSize(width, height);

        const narrow = width < 720;
        const radiusX = viewWidth * .478;
        const radiusZ = 3.31;
        for (const { mesh, fraction } of rail) {
            mesh.scale.set(radiusX * fraction, 1, radiusZ * fraction);
        }
        underTable.scale.set(radiusX * 2.17, radiusZ * 2.26, 1);
        // Space piles in screen units so touch targets stay separated on portrait phones.
        const cardWidth = Math.min(1.97, viewWidth * (narrow ? .18 : .144), 140 * viewHeight / height);
        const cardLength = cardWidth * 1.4;
        pileX = viewWidth * (narrow ? .125 : .101);
        deck.position.set(-pileX, .084, cardDepth);
        deck.scale.set(cardWidth, 1, cardLength);
        discard.scale.set(cardWidth, 1, cardLength);
        for (const [mesh, x, angle] of [[underDeck, -pileX, .072], [underDiscard, pileX, -.105]]) {
            mesh.scale.set(cardWidth * 1.36, cardLength * 1.25, 1);
            mesh.position.set(x + .04, .075, cardDepth + .06);
            mesh.rotation.z = angle;
        }
        positionTargets();
        requestRender();
    }

    const resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(host);
    resize();
    renderer.domElement.addEventListener('webglcontextlost', event => {
        event.preventDefault();
        disposed = true;
        resizeObserver.disconnect();
        cancelAnimationFrame(frame);
        const resources = new Set(faces.values());
        scene.traverse(item => {
            if (!item.isMesh) return;
            resources.add(item.geometry);
            resources.add(item.material);
            if (item.material.map) resources.add(item.material.map);
        });
        resources.forEach(item => item.dispose());
        renderer.dispose();
        renderer.domElement.remove();
        onLost();
    }, { once: true });

    return {
        show(active) {
            visible = active;
            if (active) resize();
        },
        update({ topCard, deckSize }) {
            layers.forEach((card, i) => { card.visible = i < Math.max(1, Math.ceil(deckSize / 4)); });
            discard.visible = underDiscard.visible = cardData(topCard) !== null;
            if (discard.visible && lastCard !== topCard) {
                if (lastCard != null && visible && !motion.matches) startedAt = performance.now();
                lastCard = topCard;
                loadCard(topCard, face);
            }
            positionTargets();
            requestRender();
        },
    };
}
