// Grid search page: alpha x gamma heatmap

document.getElementById('gs-episodes').addEventListener('input', (e) => {
    document.getElementById('gs-episodes-val').textContent = e.target.value;
});

async function runGridSearch() {
    const btn = document.getElementById('gs-btn');
    btn.disabled = true;
    document.getElementById('gs-status').textContent = 'Running grid search... this may take a while.';

    const body = {
        alpha_min: parseFloat(document.getElementById('alpha-min').value),
        alpha_max: parseFloat(document.getElementById('alpha-max').value),
        alpha_steps: parseInt(document.getElementById('alpha-steps').value),
        gamma_min: parseFloat(document.getElementById('gamma-min').value),
        gamma_max: parseFloat(document.getElementById('gamma-max').value),
        gamma_steps: parseInt(document.getElementById('gamma-steps').value),
        n_episodes: parseInt(document.getElementById('gs-episodes').value),
    };

    const res = await fetch('/api/grid-search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
    });

    const data = await res.json();
    btn.disabled = false;
    document.getElementById('gs-status').textContent = 'Done.';
    document.getElementById('gs-results').style.display = 'block';

    drawHeatmap(data);
    drawTable(data.results);
}

function drawHeatmap(data) {
    const canvas = document.getElementById('gs-canvas');
    const ctx = canvas.getContext('2d');

    const grid = data.reward_grid;
    const alphas = data.alphas;
    const gammas = data.gammas;
    const nAlpha = alphas.length;
    const nGamma = gammas.length;

    const margin = 60;
    const cellW = (canvas.width - margin * 2) / nGamma;
    const cellH = (canvas.height - margin * 2) / nAlpha;

    let minVal = Infinity, maxVal = -Infinity;
    for (const row of grid) {
        for (const v of row) {
            if (v < minVal) minVal = v;
            if (v > maxVal) maxVal = v;
        }
    }
    const range = maxVal - minVal || 1;

    ctx.fillStyle = '#161b22';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    for (let r = 0; r < nAlpha; r++) {
        for (let c = 0; c < nGamma; c++) {
            const norm = (grid[r][c] - minVal) / range;
            const red = Math.round(255 * (1 - norm));
            const green = Math.round(255 * norm);
            ctx.fillStyle = `rgb(${red}, ${green}, 50)`;
            ctx.fillRect(margin + c * cellW, margin + r * cellH, cellW, cellH);

            ctx.fillStyle = norm > 0.5 ? '#0d1117' : '#c9d1d9';
            ctx.font = '12px monospace';
            ctx.textAlign = 'center';
            ctx.fillText(
                grid[r][c].toFixed(1),
                margin + c * cellW + cellW / 2,
                margin + r * cellH + cellH / 2 + 4
            );
        }
    }

    ctx.fillStyle = '#8b949e';
    ctx.font = '11px monospace';
    ctx.textAlign = 'center';
    for (let c = 0; c < nGamma; c++) {
        ctx.fillText(`g=${gammas[c]}`, margin + c * cellW + cellW / 2, margin - 8);
    }
    ctx.fillText('Gamma ->', canvas.width / 2, 15);

    ctx.textAlign = 'right';
    for (let r = 0; r < nAlpha; r++) {
        ctx.fillText(`a=${alphas[r]}`, margin - 8, margin + r * cellH + cellH / 2 + 4);
    }
}

function drawTable(results) {
    const tbody = document.getElementById('gs-table-body');
    tbody.innerHTML = results.map(r => {
        const sr = (r.success_rate * 100).toFixed(0);
        const srClass = r.success_rate >= 0.8 ? 'badge-success' :
                        r.success_rate >= 0.5 ? 'badge-warning' : 'badge-danger';
        return `<tr>
            <td style="font-family: monospace;">${r.alpha}</td>
            <td style="font-family: monospace;">${r.gamma}</td>
            <td>${r.mean_reward}</td>
            <td>${r.mean_steps}</td>
            <td><span class="badge ${srClass}">${sr}%</span></td>
        </tr>`;
    }).join('');
}

document.addEventListener('DOMContentLoaded', () => {
    document.getElementById('gs-episodes-val').textContent =
        document.getElementById('gs-episodes').value;
});
