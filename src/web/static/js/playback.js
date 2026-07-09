// Playback page: SVG grid episode animation

let episodeSteps = [];
let currentStep = 0;
let isPlaying = false;
let playTimer = null;

const LOCATION_COLORS = {
    0: '#f85149',
    1: '#3fb950',
    2: '#d29922',
    3: '#58a6ff',
    4: 'transparent',
};

const DEST_COORDS = [[0, 0], [0, 4], [4, 0], [4, 3]];
const PASSENGER_COORDS = [[0, 0], [0, 4], [4, 0], [4, 3]];

async function loadModels() {
    const res = await fetch('/api/models');
    const models = await res.json();
    const select = document.getElementById('playback-model');

    if (models.length === 0) {
        select.innerHTML = '<option value="">No saved models</option>';
        return;
    }

    select.innerHTML = models.map(m =>
        `<option value='${JSON.stringify({path: m.path, algorithm: m.algorithm})}'>
            ${m.filename} (${m.algorithm})
        </option>`
    ).join('');
}

async function loadEpisode() {
    const select = document.getElementById('playback-model');
    const selected = select.value;
    if (!selected) {
        alert('Select a model first.');
        return;
    }

    const { path, algorithm } = JSON.parse(selected);

    const res = await fetch('/api/playback', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_path: path, algorithm, max_steps: 200 }),
    });

    const data = await res.json();
    if (data.error) {
        alert('Error: ' + data.error);
        return;
    }

    episodeSteps = data.steps;
    currentStep = 0;
    document.getElementById('playback-section').style.display = 'block';
    renderStep();
}

function renderStep() {
    if (episodeSteps.length === 0) return;
    const step = episodeSteps[currentStep];
    const ds = step.decoded_state;

    const grid = document.getElementById('grid');
    grid.innerHTML = '';

    for (let row = 0; row < 5; row++) {
        for (let col = 0; col < 5; col++) {
            const cell = document.createElement('div');
            cell.className = 'playback-cell';

            if (row === DEST_COORDS[ds.destination][0] &&
                col === DEST_COORDS[ds.destination][1]) {
                cell.classList.add('destination');
            }

            if (ds.passenger_loc < 4) {
                const pLoc = PASSENGER_COORDS[ds.passenger_loc];
                if (row === pLoc[0] && col === pLoc[1]) {
                    const passenger = document.createElement('span');
                    passenger.className = 'passenger-icon';
                    passenger.textContent = '🧑';
                    passenger.style.color = LOCATION_COLORS[ds.passenger_loc];
                    cell.appendChild(passenger);
                }
            }

            if (row === ds.taxi_row && col === ds.taxi_col) {
                const taxi = document.createElement('span');
                taxi.className = 'taxi-icon';
                taxi.textContent = ds.passenger_loc === 4 ? '🚕' : '🚖';
                cell.appendChild(taxi);
            }

            grid.appendChild(cell);
        }
    }

    document.getElementById('step-num').textContent = step.step;
    document.getElementById('step-action').textContent = step.action_name;
    document.getElementById('step-reward').textContent = step.reward;
    document.getElementById('step-total').textContent = step.total_reward;
}

function togglePlay() {
    if (isPlaying) {
        stopPlay();
    } else {
        startPlay();
    }
}

function startPlay() {
    isPlaying = true;
    document.getElementById('play-btn').textContent = 'Pause';
    const speed = parseInt(document.getElementById('speed-slider').value);
    playTimer = setInterval(() => {
        if (currentStep < episodeSteps.length - 1) {
            currentStep++;
            renderStep();
        } else {
            stopPlay();
        }
    }, speed);
}

function stopPlay() {
    isPlaying = false;
    document.getElementById('play-btn').textContent = 'Play';
    if (playTimer) {
        clearInterval(playTimer);
        playTimer = null;
    }
}

function stepForward() {
    if (currentStep < episodeSteps.length - 1) {
        currentStep++;
        renderStep();
    }
}

function stepBack() {
    if (currentStep > 0) {
        currentStep--;
        renderStep();
    }
}

document.getElementById('speed-slider').addEventListener('input', (e) => {
    document.getElementById('speed-val').textContent = e.target.value + 'ms';
    if (isPlaying) {
        stopPlay();
        startPlay();
    }
});

document.addEventListener('DOMContentLoaded', loadModels);
