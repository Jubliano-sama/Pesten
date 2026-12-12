const soundToggle = document.getElementById('sound-toggle');
const musicToggle = document.getElementById('music-toggle');
let musicTimer = null;
let audioContext = null;
let masterGain = null;
let musicGain = null;
let phrase = 0;
let soundEffectsEnabled = localStorage.getItem('pestenSoundEffects') !== 'off';
let musicEnabled = localStorage.getItem('pestenMusic') === 'on';

function updateAudioControls() {
    if (soundToggle) {
        soundToggle.setAttribute('aria-pressed', String(soundEffectsEnabled));
        soundToggle.title = soundEffectsEnabled ? 'Mute sound effects' : 'Enable sound effects';
    }
    if (musicToggle) {
        musicToggle.setAttribute('aria-pressed', String(musicEnabled));
        musicToggle.title = musicEnabled ? 'Turn background music off' : 'Turn background music on';
    }
}

function ensureAudioContext() {
    if (audioContext) {
        if (audioContext.state === 'suspended') audioContext.resume().catch(() => {});
        return audioContext;
    }

    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) return null;

    try {
        audioContext = new AudioContextClass();
        masterGain = audioContext.createGain();
        masterGain.gain.value = 0.055;
        masterGain.connect(audioContext.destination);
        musicGain = audioContext.createGain();
        musicGain.connect(masterGain);
        audioContext.resume().catch(() => {});
    } catch (error) {
        console.warn('Audio unavailable:', error);
        audioContext = null;
        masterGain = null;
    }
    return audioContext;
}

function scheduleTone(frequency, duration, startTime, volume = 0.16, wave = 'sine', output = masterGain) {
    if (!audioContext || !masterGain) return;
    const oscillator = audioContext.createOscillator();
    const gain = audioContext.createGain();
    oscillator.type = wave;
    oscillator.frequency.setValueAtTime(frequency, startTime);
    gain.gain.setValueAtTime(0.0001, startTime);
    gain.gain.exponentialRampToValueAtTime(Math.max(volume, 0.0002), startTime + 0.015);
    gain.gain.exponentialRampToValueAtTime(0.0001, startTime + duration);
    oscillator.connect(gain);
    gain.connect(output);
    oscillator.start(startTime);
    oscillator.stop(startTime + duration + 0.025);
}

export function playSoundEffect(effect) {
    if (!soundEffectsEnabled || !audioContext || !masterGain) return;
    const now = audioContext.currentTime + 0.005;
    switch (effect) {
        case 'card':
            scheduleTone(420, 0.09, now, 0.11, 'triangle');
            scheduleTone(620, 0.12, now + 0.045, 0.08, 'sine');
            break;
        case 'turn':
            scheduleTone(330, 0.11, now, 0.08, 'sine');
            scheduleTone(494, 0.18, now + 0.08, 0.07, 'sine');
            break;
        case 'reverse':
            scheduleTone(520, 0.12, now, 0.08, 'triangle');
            scheduleTone(390, 0.12, now + 0.08, 0.08, 'triangle');
            scheduleTone(520, 0.17, now + 0.16, 0.07, 'triangle');
            break;
        case 'penalty':
            scheduleTone(180, 0.18, now, 0.1, 'sawtooth');
            scheduleTone(130, 0.23, now + 0.12, 0.08, 'sawtooth');
            break;
        case 'skip':
            scheduleTone(260, 0.08, now, 0.06, 'square');
            scheduleTone(190, 0.13, now + 0.06, 0.05, 'square');
            break;
        case 'win':
            [523, 659, 784, 1047].forEach((frequency, index) => {
                scheduleTone(frequency, 0.26, now + index * 0.13, 0.09, 'sine');
            });
            break;
        default:
            scheduleTone(440, 0.08, now, 0.06, 'sine');
    }
}

// Quiet four-beat phrases. One timer schedules each bar against the audio clock.
const chords = [
    [146.83, 293.66, 349.23, 440.00, 523.25], [130.81, 261.63, 329.63, 392.00, 493.88],
    [116.54, 233.08, 293.66, 349.23, 440.00], [110.00, 220.00, 277.18, 329.63, 392.00],
    [146.83, 293.66, 349.23, 440.00, 523.25], [174.61, 261.63, 349.23, 440.00, 523.25],
    [98.00, 246.94, 293.66, 349.23, 392.00], [110.00, 220.00, 277.18, 329.63, 440.00],
];

function scheduleMusicPhrase() {
    if (!musicEnabled || !audioContext || document.hidden) return;
    const now = audioContext.currentTime + .025;
    const chord = chords[phrase];
    const notes = phrase % 2 ? [0, 3, 1, 4, 2] : [0, 1, 2, 3, 4];
    const beats = [0, .45, .9, 1.2, 1.95];
    notes.forEach((note, i) => {
        scheduleTone(chord[note], i ? 1.08 : 2.2, now + beats[i], i ? .021 : .035, 'sine', musicGain);
    });
    phrase = (phrase + 1) % chords.length;
}

function startMusicLoop() {
    if (!musicEnabled || musicTimer || document.hidden) return;
    if (!ensureAudioContext()) return;
    musicGain.gain.setTargetAtTime(1, audioContext.currentTime, .02);
    scheduleMusicPhrase();
    musicTimer = window.setInterval(scheduleMusicPhrase, 2400);
}

function stopMusicLoop() {
    if (musicTimer) {
        musicGain.gain.setTargetAtTime(0, audioContext.currentTime, .015);
        window.clearInterval(musicTimer);
        musicTimer = null;
    }
}

function initializeAudioFromGesture() {
    if (soundEffectsEnabled || musicEnabled) ensureAudioContext();
    if (musicEnabled) startMusicLoop();
}

updateAudioControls();
document.addEventListener('pointerdown', initializeAudioFromGesture, { passive: true });
document.addEventListener('keydown', initializeAudioFromGesture, { passive: true });

soundToggle?.addEventListener('click', () => {
    soundEffectsEnabled = !soundEffectsEnabled;
    localStorage.setItem('pestenSoundEffects', soundEffectsEnabled ? 'on' : 'off');
    updateAudioControls();
    if (soundEffectsEnabled) {
        ensureAudioContext();
        playSoundEffect('turn');
    }
});

musicToggle?.addEventListener('click', () => {
    musicEnabled = !musicEnabled;
    localStorage.setItem('pestenMusic', musicEnabled ? 'on' : 'off');
    updateAudioControls();
    if (musicEnabled) {
        ensureAudioContext();
        startMusicLoop();
    } else {
        stopMusicLoop();
    }
});

document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
        stopMusicLoop();
    } else if (musicEnabled && audioContext) {
        startMusicLoop();
    }
});
