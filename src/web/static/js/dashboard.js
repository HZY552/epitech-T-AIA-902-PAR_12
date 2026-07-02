// Dashboard: SSE training + Chart.js live updates

let rewardChart = null;
let epsilonChart = null;
let eventSource = null;
let currentRunId = null;
let algorithmSchemas = {};

// Chart-update throttling: coalesce rapid SSE events into ~1 redraw per frame
let pendingRedraw = false;
let latestProgress = null;

// Chart.js dark theme defaults
Chart.defaults.color = '#8b949e';
Chart.defaults.borderColor = '#30363d';

// --- Initialize charts ---
function initCharts() {
    const rewardCtx = document.getElementById('reward-chart').getContext('2d');
    rewardChart = new Chart(rewardCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Reward per Episode',
                    data: [],
                    borderColor: '#58a6ff',
                    backgroundColor: 'rgba(88, 166, 255, 0.1)',
                    borderWidth: 1,
                    pointRadius: 0,
                    tension: 0.1,
                },
                {
                    label: 'Rolling Mean (w=50)',
                    data: [],
                    borderColor: '#3fb950',
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.3,
                },
            ],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Episode' } },
                y: { title: { display: true, text: 'Reward' } },
            },
            animation: false,
        },
    });

    const epsCtx = document.getElementById('epsilon-chart').getContext('2d');
    epsilonChart = new Chart(epsCtx, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Epsilon',
                data: [],
                borderColor: '#d29922',
                borderWidth: 2,
                pointRadius: 0,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Episode' } },
                y: { title: { display: true, text: 'Epsilon' }, min: 0, max: 1 },
            },
            animation: false,
        },
    });
}

// --- Load algorithm schemas from API ---
async function loadSchemas() {
    const res = await fetch('/api/algorithms');
    algorithmSchemas = await res.json();
    onAlgorithmChange();
}

// --- Algorithm dropdown changed ---
function onAlgorithmChange() {
    const algo = document.getElementById('algorithm').value;
    const schema = algorithmSchemas[algo];
    const container = document.getElementById('hyperparams-container');

    if (!schema || schema.params.length === 0) {
        container.innerHTML = '<p style="color: var(--text-secondary); font-size: 13px;">No hyperparameters for this algorithm.</p>';
        return;
    }

    let html = '';
    for (const p of schema.params) {
        if (p.type === 'select') {
            const opts = p.options.map(o =>
                `<option value="${o.value}"${o.value === p.default ? ' selected' : ''}>${o.label}</option>`
            ).join('');
            html += `
        <div style="margin-bottom: 12px;">
            <label for="param-${p.key}">${p.label}</label>
            <select id="param-${p.key}" class="select-input" style="width: 100%;">${opts}</select>
        </div>`;
        } else {
            html += `
        <div style="margin-bottom: 12px;">
            <label for="param-${p.key}">${p.label}</label>
            <div class="slider-row">
                <input type="range" id="param-${p.key}"
                       min="${p.min}" max="${p.max}" step="${p.step}" value="${p.default}">
                <span class="slider-value" id="param-${p.key}-val">${p.default}</span>
            </div>
        </div>`;
        }
    }
    container.innerHTML = html;

    // Attach value display listeners (range sliders only)
    for (const p of schema.params) {
        if (p.type === 'select') continue;
        const slider = document.getElementById(`param-${p.key}`);
        const valSpan = document.getElementById(`param-${p.key}-val`);
        slider.addEventListener('input', () => {
            valSpan.textContent = slider.value;
        });
    }
}

// --- Slider value displays ---
function initSliderDisplays() {
    const sliders = [
        { id: 'n-episodes', valId: 'n-episodes-val' },
        { id: 'max-steps', valId: 'max-steps-val' },
    ];
    for (const s of sliders) {
        const slider = document.getElementById(s.id);
        const val = document.getElementById(s.valId);
        slider.addEventListener('input', () => { val.textContent = slider.value; });
    }
}

// --- Build config from UI ---
function buildConfig() {
    const algo = document.getElementById('algorithm').value;
    const schema = algorithmSchemas[algo];

    const config = {
        algorithm: algo,
        n_episodes: parseInt(document.getElementById('n-episodes').value),
        max_steps: parseInt(document.getElementById('max-steps').value),
        reward_mode: document.getElementById('reward-mode').checked ? 'shaped' : 'default',
    };

    if (schema) {
        for (const p of schema.params) {
            const el = document.getElementById(`param-${p.key}`);
            config[p.key] = p.type === 'select' ? el.value : parseFloat(el.value);
        }
    }

    return config;
}

// --- Start training ---
async function startTraining() {
    const config = buildConfig();

    // Reset charts
    rewardChart.data.labels = [];
    rewardChart.data.datasets[0].data = [];
    rewardChart.data.datasets[1].data = [];
    rewardChart.update('none');
    epsilonChart.data.labels = [];
    epsilonChart.data.datasets[0].data = [];
    epsilonChart.update('none');

    // Hide summary
    document.getElementById('summary-section').style.display = 'none';

    // Update buttons
    document.getElementById('train-btn').disabled = true;
    document.getElementById('stop-btn').style.display = 'inline-block';
    document.getElementById('progress-text').textContent = 'Starting...';

    const res = await fetch('/api/train', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(config),
    });

    if (res.status === 409) {
        alert('A training run is already active. Stop it first.');
        document.getElementById('train-btn').disabled = false;
        document.getElementById('stop-btn').style.display = 'none';
        return;
    }

    const data = await res.json();
    currentRunId = data.run_id;

    // Connect SSE
    eventSource = new EventSource(`/api/progress/${currentRunId}`);
    eventSource.onmessage = (e) => {
        const evt = JSON.parse(e.data);
        if (evt.type === 'start') {
            const el = document.getElementById('device-label');
            if (el) { el.textContent = evt.device; el.style.display = 'inline-block'; }
        } else if (evt.type === 'episode') {
            appendEpisode(evt, config.n_episodes);
        } else if (evt.type === 'done' || evt.type === 'stopped') {
            showSummary(evt.summary, evt.type === 'stopped');
            finishTraining();
        }
    };
    eventSource.onerror = () => {
        // Auto-reconnect is handled by EventSource
    };
}

// --- Append episode data to charts ---
function appendEpisode(evt, totalEpisodes) {
    const ep = evt.episode;
    const reward = evt.reward;
    const eps = evt.epsilon;

    // Reward chart
    rewardChart.data.labels.push(ep);
    rewardChart.data.datasets[0].data.push(reward);

    // Rolling mean (window 50)
    const rewards = rewardChart.data.datasets[0].data;
    const window = 50;
    let rollingMean = reward;
    if (rewards.length >= window) {
        let sum = 0;
        for (let i = rewards.length - window; i < rewards.length; i++) sum += rewards[i];
        rollingMean = sum / window;
    } else {
        let sum = 0;
        for (const r of rewards) sum += r;
        rollingMean = sum / rewards.length;
    }
    rewardChart.data.datasets[1].data.push(rollingMean);

    // Epsilon chart data
    epsilonChart.data.labels.push(ep);
    epsilonChart.data.datasets[0].data.push(eps);

    // Coalesce redraws: SSE events can arrive hundreds/sec for fast algorithms,
    // and repainting on every one saturates the main thread (UI freeze, and the
    // stutter near the end as point count grows). Accumulate data here and repaint
    // at most once per animation frame (~60fps).
    latestProgress = { ep, total: totalEpisodes };
    scheduleRedraw();
}

// --- Throttled chart repaint via requestAnimationFrame ---
function scheduleRedraw() {
    if (pendingRedraw) return;
    pendingRedraw = true;
    requestAnimationFrame(flushCharts);
}

function flushCharts() {
    pendingRedraw = false;
    rewardChart.update('none');
    epsilonChart.update('none');
    if (latestProgress) {
        const pct = ((latestProgress.ep + 1) / latestProgress.total) * 100;
        document.getElementById('progress-fill').style.width = `${pct}%`;
        document.getElementById('progress-text').textContent =
            `Episode ${latestProgress.ep + 1} / ${latestProgress.total}`;
    }
}

// --- Show summary card ---
function showSummary(summary, wasStopped) {
    const grid = document.getElementById('metrics-grid');
    const successClass = summary.success_rate >= 0.8 ? 'success' :
                         summary.success_rate >= 0.5 ? 'warning' : 'danger';

    grid.innerHTML = `
        <div class="metric-card">
            <div class="value">${summary.mean_reward.toFixed(2)}</div>
            <div class="label">Mean Reward</div>
        </div>
        <div class="metric-card">
            <div class="value">${summary.mean_steps.toFixed(1)}</div>
            <div class="label">Mean Steps</div>
        </div>
        <div class="metric-card ${successClass}">
            <div class="value">${(summary.success_rate * 100).toFixed(0)}%</div>
            <div class="label">Success Rate</div>
        </div>
        <div class="metric-card">
            <div class="value">${summary.total_time_s.toFixed(1)}s</div>
            <div class="label">Total Time</div>
        </div>
        <div class="metric-card">
            <div class="value">${summary.episodes_completed}</div>
            <div class="label">Episodes Done</div>
        </div>
    `;

    if (wasStopped) {
        grid.innerHTML += `<div class="metric-card warning">
            <div class="value">STOPPED</div>
            <div class="label">Training Halted</div>
        </div>`;
    }

    document.getElementById('summary-section').style.display = 'block';
}

// --- Finish training (UI state) ---
function finishTraining() {
    if (eventSource) {
        eventSource.close();
        eventSource = null;
    }
    // Paint any data still buffered from the last frame so the final chart is complete.
    flushCharts();
    document.getElementById('train-btn').disabled = false;
    document.getElementById('stop-btn').style.display = 'none';
    document.getElementById('progress-text').textContent = 'Training complete';
}

// --- Stop training ---
async function stopTraining() {
    await fetch('/api/stop', { method: 'POST' });
}

// --- Save model ---
async function saveModel() {
    const res = await fetch('/api/save-model', { method: 'POST' });
    const data = await res.json();

    if (data.error) {
        alert('Error: ' + data.error);
        return;
    }

    alert(`Model saved: ${data.path}`);
}

// --- Watch playback ---
function watchPlayback() {
    window.location.href = '/playback';
}

// --- Init ---
document.addEventListener('DOMContentLoaded', () => {
    initCharts();
    initSliderDisplays();
    loadSchemas();
});
