// Models page: list, evaluate, heatmap

let evalChart = null;

Chart.defaults.color = '#8b949e';
Chart.defaults.borderColor = '#30363d';

async function loadModels() {
    const res = await fetch('/api/models');
    const models = await res.json();
    const tbody = document.getElementById('models-table-body');

    if (models.length === 0) {
        tbody.innerHTML = `<tr><td colspan="5" style="text-align: center; color: var(--text-secondary);">
            No saved models. Train an agent and save it from the Dashboard.</td></tr>`;
        return;
    }

    tbody.innerHTML = models.map(m => `
        <tr>
            <td style="font-family: monospace;">${m.filename}</td>
            <td><span class="badge ${m.algorithm === 'unknown' ? 'badge-warning' : 'badge-success'}">
                ${m.algorithm}</span></td>
            <td>${m.size_kb} KB</td>
            <td>${m.modified}</td>
            <td>
                <button class="btn btn-secondary" style="padding: 4px 12px; font-size: 12px;"
                        onclick="evaluateModel('${m.path}', '${m.algorithm}')">
                    Evaluate
                </button>
            </td>
        </tr>
    `).join('');
}

async function evaluateModel(path, algorithm) {
    const evalSection = document.getElementById('eval-section');
    evalSection.style.display = 'block';
    document.getElementById('eval-metrics').innerHTML =
        '<p style="color: var(--text-secondary);">Evaluating...</p>';

    const res = await fetch('/api/evaluate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
            model_path: path,
            algorithm: algorithm,
            n_episodes: 50,
        }),
    });

    const data = await res.json();

    if (data.error) {
        document.getElementById('eval-metrics').innerHTML =
            `<p style="color: var(--red);">Error: ${data.error}</p>`;
        return;
    }

    const s = data.summary;
    const successClass = s.success_rate >= 0.8 ? 'success' :
                         s.success_rate >= 0.5 ? 'warning' : 'danger';
    document.getElementById('eval-metrics').innerHTML = `
        <div class="metric-card">
            <div class="value">${s.mean_reward.toFixed(2)}</div>
            <div class="label">Mean Reward</div>
        </div>
        <div class="metric-card">
            <div class="value">${s.mean_steps.toFixed(1)}</div>
            <div class="label">Mean Steps</div>
        </div>
        <div class="metric-card ${successClass}">
            <div class="value">${(s.success_rate * 100).toFixed(0)}%</div>
            <div class="label">Success Rate</div>
        </div>
        <div class="metric-card">
            <div class="value">${s.mean_time_ms.toFixed(1)}ms</div>
            <div class="label">Mean Time/Ep</div>
        </div>
    `;

    if (evalChart) evalChart.destroy();
    const ctx = document.getElementById('eval-reward-chart').getContext('2d');
    evalChart = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: data.rewards.map((_, i) => `Ep ${i + 1}`),
            datasets: [{
                label: 'Reward per Episode',
                data: data.rewards,
                backgroundColor: 'rgba(88, 166, 255, 0.6)',
                borderColor: '#58a6ff',
                borderWidth: 1,
            }],
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            scales: {
                y: { title: { display: true, text: 'Reward' } },
            },
            animation: false,
        },
    });

    if (data.q_table) {
        drawHeatmap(data.q_table);
        document.getElementById('heatmap-section').style.display = 'block';
    } else {
        document.getElementById('heatmap-section').style.display = 'none';
    }
}

function drawHeatmap(qTableData) {
    const canvas = document.getElementById('qtable-canvas');
    const ctx = canvas.getContext('2d');

    const data = qTableData.data;
    const rows = qTableData.shape[0];
    const cols = qTableData.shape[1];
    const cellW = canvas.width / cols;
    const cellH = canvas.height / rows;

    let minVal = Infinity, maxVal = -Infinity;
    for (const row of data) {
        for (const v of row) {
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
        }
    }
    const range = maxVal - minVal || 1;

    for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
            const norm = (data[r][c] - minVal) / range;
            const red = Math.round(255 * norm);
            const blue = Math.round(255 * (1 - norm));
            ctx.fillStyle = `rgb(${red}, 50, ${blue})`;
            ctx.fillRect(c * cellW, r * cellH, cellW, cellH);
        }
    }

    const actions = ['S', 'N', 'E', 'W', 'P', 'D'];
    ctx.fillStyle = '#c9d1d9';
    ctx.font = '12px monospace';
    ctx.textAlign = 'center';
    for (let c = 0; c < cols; c++) {
        ctx.fillText(actions[c], c * cellW + cellW / 2, 14);
    }
}

document.addEventListener('DOMContentLoaded', loadModels);
