// Compare page: multi-algorithm comparison charts

let convChart = null, compChart = null, distChart = null;

Chart.defaults.color = '#8b949e';
Chart.defaults.borderColor = '#30363d';

const COLORS = {
    'random': '#f85149',
    'q-learning': '#58a6ff',
    'sarsa': '#3fb950',
    'monte-carlo': '#d29922',
    'dqn': '#bc8cff',
};

const LABELS = {
    'random': 'Random',
    'q-learning': 'Q-Learning',
    'sarsa': 'SARSA',
    'monte-carlo': 'Monte Carlo',
    'dqn': 'DQN',
};

document.getElementById('compare-episodes').addEventListener('input', (e) => {
    document.getElementById('compare-episodes-val').textContent = e.target.value;
});

async function runComparison() {
    const algos = Array.from(document.querySelectorAll('.algo-check:checked'))
        .map(c => c.value);

    if (algos.length < 2) {
        alert('Select at least 2 algorithms to compare.');
        return;
    }

    const nEpisodes = parseInt(document.getElementById('compare-episodes').value);
    const btn = document.getElementById('compare-btn');
    btn.disabled = true;
    document.getElementById('compare-status').textContent =
        `Training ${algos.length} algorithms x ${nEpisodes} episodes each...`;

    const res = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            algorithms: algos,
            n_episodes: nEpisodes,
            max_steps: 500,
        }),
    });

    const data = await res.json();
    btn.disabled = false;
    document.getElementById('compare-status').textContent = 'Done.';
    document.getElementById('results-section').style.display = 'block';

    drawConvergence(data, algos);
    drawComparison(data, algos);
    drawDistribution(data, algos);
}

function drawConvergence(data, algos) {
    if (convChart) convChart.destroy();

    const datasets = algos.map(algo => {
        const rewards = data[algo].train_rewards;
        const smoothed = [];
        const w = 50;
        for (let i = 0; i < rewards.length; i++) {
            let sum = 0, count = 0;
            for (let j = Math.max(0, i - w + 1); j <= i; j++) {
                sum += rewards[j];
                count++;
            }
            smoothed.push(sum / count);
        }
        return {
            label: LABELS[algo],
            data: smoothed,
            borderColor: COLORS[algo],
            borderWidth: 2,
            pointRadius: 0,
            tension: 0.3,
        };
    });

    const ctx = document.getElementById('convergence-chart').getContext('2d');
    convChart = new Chart(ctx, {
        type: 'line',
        data: { labels: [...Array(data[algos[0]].train_rewards.length).keys()], datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                x: { title: { display: true, text: 'Episode' } },
                y: { title: { display: true, text: 'Smoothed Reward' } },
            },
            animation: false,
        },
    });
}

function drawComparison(data, algos) {
    if (compChart) compChart.destroy();

    const metrics = ['Mean Reward', 'Mean Steps', 'Success Rate (%)'];
    const datasets = metrics.map((label, i) => {
        const values = algos.map(algo => {
            const s = data[algo].summary;
            if (i === 0) return s.mean_reward;
            if (i === 1) return s.mean_steps;
            return s.success_rate * 100;
        });
        return {
            label: label,
            data: values,
            backgroundColor: algos.map(a => COLORS[a] + '80'),
            borderColor: algos.map(a => COLORS[a]),
            borderWidth: 1,
        };
    });

    const ctx = document.getElementById('comparison-chart').getContext('2d');
    compChart = new Chart(ctx, {
        type: 'bar',
        data: { labels: algos.map(a => LABELS[a]), datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { beginAtZero: false } },
            animation: false,
        },
    });
}

function drawDistribution(data, algos) {
    if (distChart) distChart.destroy();

    const datasets = algos.map(algo => {
        const rewards = data[algo].eval_rewards;
        const min = Math.min(...rewards);
        const max = Math.max(...rewards);
        const mean = rewards.reduce((a, b) => a + b, 0) / rewards.length;
        return {
            label: LABELS[algo],
            data: [min, mean, max],
            backgroundColor: COLORS[algo] + '60',
            borderColor: COLORS[algo],
            borderWidth: 1,
        };
    });

    const ctx = document.getElementById('distribution-chart').getContext('2d');
    distChart = new Chart(ctx, {
        type: 'bar',
        data: { labels: ['Min', 'Mean', 'Max'], datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: { y: { title: { display: true, text: 'Reward' } } },
            animation: false,
        },
    });
}
