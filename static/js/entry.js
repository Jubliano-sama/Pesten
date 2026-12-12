import { forgetSeat, rememberSeat, resumeToken } from './room-session.js';

// Use a short-lived connection for seat allocation. The room page resumes the
// returned seat whether we arrived from the main menu or finished another round.
export function openTable({ name, code, solo = false }) {
    return new Promise((resolve, reject) => {
        // These short requests finish before a WebSocket upgrade normally completes.
        // Leave the persistent, upgradeable connection to the room page.
        const socket = window.io({
            autoConnect: false, reconnection: false, transports: ['polling'], upgrade: false,
        });
        const timer = setTimeout(() => fail('The table didn’t respond. Please try again.'), 15000);
        let seat;

        function cleanup() {
            clearTimeout(timer);
            socket.off();
            socket.disconnect();
        }

        function enter(data) {
            rememberSeat(data);
            cleanup();
            resolve(`/room/${encodeURIComponent(data.room_code)}`);
        }

        function fail(message) {
            // When automatic setup fails after the room was created, keep the
            // seat and let the player finish setting up at the table.
            if (seat) return enter(seat);
            cleanup();
            reject(new Error(message));
        }

        socket.on('connect', () => {
            if (code) {
                socket.emit('join_room', {
                    room_code: code, player_name: name, resume_token: resumeToken(code),
                });
            } else socket.emit('create_room', { player_name: name });
        });
        socket.on('room_created', data => {
            if (!solo) return enter(data);
            seat = data;
            socket.emit('add_ai_player', { room_code: data.room_code, player_id: data.player_id });
        });
        socket.on('ai_player_added', ({ game_state: game }) => {
            if (game.room_code !== seat?.room_code) return;
            socket.emit('start_game', { room_code: game.room_code, player_id: seat.player_id });
        });
        socket.on('game_started', ({ game_state: game }) => {
            if (game.room_code === seat?.room_code) enter(seat);
        });
        socket.on('joined_room', enter);
        socket.on('error', ({ message, code: kind }) => {
            if (code && (kind === 'seat_expired' || message === 'Room not found')) forgetSeat(code);
            fail(message === 'Room not found' ? 'Room not found. Check the code and try again.' : message);
        });
        socket.on('connect_error', () => fail('Could not connect to Pesten. Check your connection and try again.'));
        socket.on('disconnect', () => fail('Connection lost. Please try again.'));
        socket.connect();
    });
}
