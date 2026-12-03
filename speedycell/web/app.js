'use strict';
const $ = id => document.getElementById(id),
    copy = o => JSON.parse(JSON.stringify(o));
const state = {
    images: [],
    current: -1,
    selected: null,
    score: 'detection',
    busy: false,
    adding: false,
    job: null
};
let config = null,
    zoom = 1,
    pan = {
        x: 0,
        y: 0
    },
    drag = null,
    csrf = '';

function freezeTree(value) {
    if (value && typeof value === 'object') {
        Object.values(value).forEach(freezeTree);
        Object.freeze(value);
    }
    return value;
}
const active = () => state.images[state.current];
const esc = s => String(s).replace(/[&<>"']/g, c => ({
    '&': '&amp;',
    '<': '&lt;',
    '>': '&gt;',
    '"': '&quot;',
    "'": '&#39;'
} [c]));

function message(s, error = false) {
    $('message').textContent = s;
    $('message').className = error ? 'error' : '';
}
async function api(url, body) {
    const r = await fetch(url, {
        method: body ? 'POST' : 'GET',
        headers: {
            'Content-Type': 'application/json',
            'X-CSRF-Token': csrf,
            'X-Access-Token': $('access').value
        },
        body: body ? JSON.stringify(body) : undefined
    });
    const d = await r.json();
    if (!r.ok) throw Error(d.error || 'Server error');
    return d;
}
async function connect() {
    try {
        config = await api('/api/config');
        csrf = config.csrf;
        $('model').replaceChildren();
        for (const [id, m] of Object.entries(config.models)) {
            const o = document.createElement('option');
            o.value = id;
            o.textContent = `${m.dataset} · ${m.encoder.includes('convnext')?'ConvNeXt-B':'ResNeXt-50'}${m.available?'':' — not available'}`;
            $('model').append(o);
        }
        $('connection').textContent = `Connected · ${config.device.toUpperCase()}`;
        modelChanged();
    } catch (e) {
        $('connection').textContent = 'Not connected';
        message(e.message, true);
    }
}

function modelChanged() {
    const m = config?.models[$('model').value];
    if (!m) return;
    $('threshold').value = m.threshold;
    $('thresholdValue').textContent = Number(m.threshold).toFixed(2);
    $('modelInfo').textContent = `${m.stain} · ${m.classes.length} classes · ${m.size} px native tiles. ${m.available?'Weights configured.':'Model not available. Ask the server operator to configure weights.'}`;
    controls();
}

function controls() {
    $('infer').disabled = state.busy || !active() || !config?.models[$('model').value]?.available;
    $('cancel').hidden = !state.busy;
    $('progress').hidden = !state.busy;
    $('undo').disabled = !active()?.undo.length || state.busy;
    $('redo').disabled = !active()?.redo.length || state.busy;
    for (const id of ['add', 'save', 'open', 'export']) $(id).disabled = state.busy || (!active() && id !== 'open');
    $('model').disabled = state.busy;
}

function snapshot() {
    const r = active();
    r.undo.push(copy({
        cells: r.cells,
        classes: r.classes
    }));
    if (r.undo.length > 100) r.undo.shift();
    r.redo = [];
}

function history(redo = false) {
    const r = active();
    if (!r || state.busy) return;
    const from = redo ? r.redo : r.undo,
        to = redo ? r.undo : r.redo;
    if (!from.length) return;
    to.push(copy({
        cells: r.cells,
        classes: r.classes
    }));
    Object.assign(r, from.pop());
    render();
}
async function imageHash(src) {
    const bytes = Uint8Array.from(atob(src.split(',')[1]), c => c.charCodeAt(0));
    return [...new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))].map(x => x.toString(16).padStart(2, '0')).join('');
}

function loadImage(src) {
    return new Promise((resolve, reject) => {
        const im = new Image();
        im.onload = () => resolve(im);
        im.onerror = () => reject(Error('Could not decode image. Use PNG, JPEG or WebP.'));
        im.src = src;
    });
}
async function addImage(name, src) {
    const im = await loadImage(src);
    if (Math.max(im.width, im.height) > 4096) throw Error('Maximum image side:4096 pixels');
    const m = $('model').value;
    state.images.push({
        name,
        image_sha256: await imageHash(src),
        data: src,
        width: im.width,
        height: im.height,
        im,
        model: m,
        classes: copy(config?.models[m]?.classes || []),
        original: [],
        cells: [],
        result: null,
        undo: [],
        redo: []
    });
    choose(state.images.length - 1);
}
async function files(list) {
    if (state.busy) return;
    for (const f of list) {
        try {
            if (!['image/png', 'image/jpeg', 'image/webp'].includes(f.type) || f.size > 18e6) throw Error('Use PNG, JPEG or WebP under18MB');
            const data = await new Promise((res, rej) => {
                const fr = new FileReader();
                fr.onload = () => res(fr.result);
                fr.onerror = rej;
                fr.readAsDataURL(f);
            });
            await addImage(f.name, data);
        } catch (e) {
            message(e.message, true);
        }
    }
}

function choose(i) {
    if (state.busy) return;
    state.current = i;
    state.selected = null;
    state.adding = false;
    if (config?.models[active().model]) $('model').value = active().model;
    modelChanged();
    fit();
    render();
}

function fit() {
    const r = active();
    if (!r) return;
    const b = $('viewport').getBoundingClientRect();
    zoom = Math.min(b.width / r.width, b.height / r.height) * .94;
    pan = {
        x: (b.width - r.width * zoom) / 2,
        y: (b.height - r.height * zoom) / 2
    };
    draw();
}

function color(p) {
    return active().classes.find(c => c.id === p.category_id)?.color || '#7755aa';
}

function ranked() {
    const r = active();
    if (!r) return [];
    let c = r.cells.filter(c => !c.deleted && !c.reviewed && c.original_id != null).map(c => ({
        cell: c,
        score: r.original.find(o => o.id === c.original_id)?.uncertainty?.[state.score]
    })).filter(x => Number.isFinite(x.score)).sort((a, b) => b.score - a.score || a.cell.id - b.cell.id);
    if ($('top').value === 'threshold') c = c.filter(x => x.score >= Number($('scoreThreshold').value));
    else c = c.slice(0, $('top').value === 'custom' ? Math.max(1, Math.floor(Number($('custom').value) || 1)) : Number($('top').value));
    return c.map(x => x.cell);
}

function draw() {
    const canvas = $('canvas'),
        box = $('viewport').getBoundingClientRect(),
        dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(box.width * dpr);
    canvas.height = Math.round(box.height * dpr);
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    const r = active();
    if (!r) return;
    ctx.save();
    ctx.translate(pan.x, pan.y);
    ctx.scale(zoom, zoom);
    ctx.drawImage(r.im, 0, 0);
    if ($('originalOverlay').checked)
        for (const p of r.original) {
            ctx.strokeStyle = '#fafafa';
            ctx.lineWidth = 1 / zoom;
            ctx.beginPath();
            ctx.moveTo(p.x - 4 / zoom, p.y);
            ctx.lineTo(p.x + 4 / zoom, p.y);
            ctx.moveTo(p.x, p.y - 4 / zoom);
            ctx.lineTo(p.x, p.y + 4 / zoom);
            ctx.stroke();
        }
    if ($('overlay').checked)
        for (const p of r.cells) {
            if (p.deleted) continue;
            ctx.strokeStyle = color(p);
            ctx.lineWidth = (p.id === state.selected ? 2.8 : 1.6) / zoom;
            ctx.beginPath();
            if (p.original_id == null) ctx.rect(p.x - 4 / zoom, p.y - 4 / zoom, 8 / zoom, 8 / zoom);
            else {
                const k = r.classes.findIndex(c => c.id === p.category_id) % 5,
                    rr = 5 / zoom;
                if (k === 0) ctx.arc(p.x, p.y, rr, 0, Math.PI * 2);
                else if (k === 1) ctx.rect(p.x - rr, p.y - rr, 2 * rr, 2 * rr);
                else {
                    const n = k === 2 ? 3 : k === 3 ? 4 : 5;
                    for (let j = 0; j < n; j++) {
                        const a = 2 * Math.PI * j / n - Math.PI / 2;
                        const xx = p.x + rr * Math.cos(a),
                            yy = p.y + rr * Math.sin(a);
                        if (j === 0) ctx.moveTo(xx, yy);
                        else ctx.lineTo(xx, yy);
                    }
                    ctx.closePath();
                }
            }
            ctx.stroke();
            if (p.reviewed) {
                ctx.fillStyle = color(p);
                ctx.fillRect(p.x - 1 / zoom, p.y - 1 / zoom, 2 / zoom, 2 / zoom);
            }
            if (p.id === state.selected) {
                ctx.strokeStyle = '#fff';
                ctx.beginPath();
                ctx.arc(p.x, p.y, 8 / zoom, 0, Math.PI * 2);
                ctx.stroke();
            }
        }
    if ($('ellipses').checked)
        for (const p of r.original) {
            const s = p.covariance_pixel2;
            if (!s) continue;
            const a = s[0][0],
                b = s[0][1],
                d = s[1][1],
                v = Math.hypot(a - d, 2 * b),
                angle = .5 * Math.atan2(2 * b, a - d);
            ctx.strokeStyle = '#f6d66abb';
            ctx.lineWidth = 1 / zoom;
            ctx.beginPath();
            ctx.ellipse(p.x, p.y, Math.sqrt(Math.max(0, (a + d + v) / 2)), Math.sqrt(Math.max(0, (a + d - v) / 2)), angle, 0, Math.PI * 2);
            ctx.stroke();
        }
    ctx.restore();
}

function crop(canvas, p) {
    const r = active();
    canvas.width = 280;
    canvas.height = 180;
    const c = canvas.getContext('2d');
    c.fillStyle = '#e6eceb';
    c.fillRect(0, 0, 280, 180);
    c.drawImage(r.im, p.x - 56, p.y - 36, 112, 72, 0, 0, 280, 180);
    c.strokeStyle = '#fff';
    c.lineWidth = 2;
    c.beginPath();
    c.arc(140, 90, 8, 0, Math.PI * 2);
    c.stroke();
    c.strokeStyle = color(p);
    c.beginPath();
    c.arc(140, 90, 5, 0, Math.PI * 2);
    c.stroke();
}

function render() {
    controls();
    $('imageCount').textContent = state.images.length;
    $('imageList').replaceChildren();
    state.images.forEach((r, i) => {
        const b = document.createElement('button');
        b.className = 'image-item' + (state.current === i ? ' active' : '');
        b.innerHTML = `<img alt="" src="${r.data}"><span>${esc(r.name)}<small>${r.width}×${r.height} · ${r.cells.filter(c=>c.reviewed&&!c.deleted).length} reviewed</small></span>`;
        b.onclick = () => choose(i);
        $('imageList').append(b);
    });
    const r = active();
    $('empty').hidden = !!r;
    if (!r) {
        $('candidate').textContent = 'Select a nucleus to inspect its evidence.';
        $('queue').replaceChildren();
        $('legend').replaceChildren();
        $('count').textContent = '0';
        $('reviewed').textContent = '0';
        $('imageTitle').textContent = 'Workspace';
        $('imageMeta').textContent = '';
        draw();
        return;
    }
    $('imageTitle').textContent = r.name;
    $('imageMeta').textContent = `${r.width}×${r.height} · ${r.result?`${r.model} · ${(r.result.elapsed_ms/1000).toFixed(2)}s`:'Ready for inference or manual annotation'}`;
    $('count').textContent = r.cells.filter(c => !c.deleted).length;
    $('reviewed').textContent = r.cells.filter(c => c.reviewed && !c.deleted).length;
    $('legend').innerHTML = r.classes.map(c => `<span><i style="background:${c.color}"></i>${esc(c.name)}</span>`).join('');
    $('add').classList.toggle('active-mode', state.adding);
    $('add').setAttribute('aria-pressed', String(state.adding));
    const rr = ranked();
    $('queue').replaceChildren();
    for (const p of rr) {
        const b = document.createElement('button');
        b.className = p.id === state.selected ? 'active' : '';
        b.setAttribute('aria-label', `Review nucleus ${p.id}`);
        const cv = document.createElement('canvas');
        crop(cv, p);
        b.append(cv);
        b.append(`#${p.id}`);
        b.onclick = () => {
            state.selected = p.id;
            render();
        };
        $('queue').append(b);
    }
    candidate();
    draw();
}

function candidate() {
    const r = active(),
        p = r.cells.find(c => c.id === state.selected && !c.deleted);
    if (!p) {
        $('candidate').innerHTML = '<div class="candidate-empty">Select a nucleus to inspect its evidence.</div>';
        return;
    }
    const o = r.original.find(o => o.id === p.original_id),
        u = o?.uncertainty;
    const val = x => x == null ? '—' : x.toFixed(3);
    $('candidate').innerHTML = `<canvas id="context" aria-label="Selected nucleus context"></canvas><div class="candidate-title">Nucleus #${p.id}<span class="tag">${p.reviewed?'Reviewed':o?'Model prediction':'Manual addition'}</span></div><div class="metrics"><div><small>Presence</small><b>${val(o?.score)}</b></div><div><small>Entropy</small><b>${val(u?.classification)}</b></div><div><small>Position σmax</small><b>${u?u.localization.toFixed(2)+' px':'—'}</b></div></div><p class="hint">Original model probabilities${o?' · unchanged by edits':' unavailable for manual additions'}</p>${(r.result?.classes||[]).map((c,i)=>`<div class="prob"><span>${esc(c.name)}</span><progress max="1" value="${o?.probabilities[i]??0}"></progress><b>${o?(100*o.probabilities[i]).toFixed(1)+'%':'—'}</b></div>`).join('')}<label>Annotation class<select id="classSelect">${r.classes.map(c=>`<option value="${c.id}" ${p.category_id===c.id?'selected':''}>${esc(c.name)}</option>`).join('')}</select></label><div class="position"><label>X<input id="x" type="number" step="0.1" value="${p.x}"></label><label>Y<input id="y" type="number" step="0.1" value="${p.y}"></label><button id="move">Move</button></div><div class="decisions"><button id="accept" class="primary">Mark reviewed</button><button id="remove" class="danger">Remove</button></div><p class="hint">Covariance describes the original centre, not nuclear shape or calibrated coverage.</p>`;
    crop($('context'), p);
    $('classSelect').onchange = () => edit(c => {
        c.category_id = Number($('classSelect').value);
    });
    $('move').onclick = () => move(Number($('x').value), Number($('y').value));
    $('accept').onclick = () => {
        edit(c => {
            c.reviewed = true;
        });
        state.selected = ranked()[0]?.id ?? null;
        render();
    };
    $('remove').onclick = () => {
        edit(c => {
            c.deleted = true;
            c.reviewed = true;
        });
        state.selected = null;
        render();
    };
}

function edit(fn) {
    if (state.busy) return;
    const p = active()?.cells.find(c => c.id === state.selected);
    if (!p) return;
    snapshot();
    fn(p);
    p.edited_at = new Date().toISOString();
    render();
}

function move(x, y) {
    const r = active();
    if (!Number.isFinite(x) || !Number.isFinite(y)) return;
    edit(p => {
        p.x = Math.max(0, Math.min(r.width - 1, x));
        p.y = Math.max(0, Math.min(r.height - 1, y));
    });
}

function screen(e) {
    const b = $('canvas').getBoundingClientRect();
    return {
        x: e.clientX - b.left,
        y: e.clientY - b.top
    };
}
$('canvas').onpointerdown = e => {
    if (state.busy || !active()) return;
    const q = screen(e),
        r = active(),
        x = (q.x - pan.x) / zoom,
        y = (q.y - pan.y) / zoom;
    if (state.adding) {
        if (!r.classes.length) {
            message('Add an annotation class first.', true);
            return;
        }
        if (x < 0 || y < 0 || x >= r.width || y >= r.height) return;
        snapshot();
        const id = Math.max(0, ...r.cells.map(c => c.id)) + 1;
        r.cells.push({
            id,
            x,
            y,
            category_id: r.classes[0]?.id ?? 1,
            original_id: null,
            reviewed: false,
            deleted: false
        });
        state.selected = id;
        state.adding = false;
        render();
        return;
    }
    const candidates = r.cells.filter(p => !p.deleted).map(p => ({
        p,
        d: Math.hypot(p.x - x, p.y - y) * zoom
    })).filter(z => z.d < 12).sort((a, b) => a.d - b.d);
    if (candidates.length) {
        state.selected = candidates[0].p.id;
        drag = {
            kind: 'cell',
            start: q,
            before: copy(r.cells),
            moved: false
        };
        render();
    } else drag = {
        kind: 'pan',
        start: q,
        pan: {
            ...pan
        }
    };
    $('canvas').setPointerCapture(e.pointerId);
};
$('canvas').onpointermove = e => {
    if (!drag) return;
    const q = screen(e);
    if (drag.kind === 'pan') {
        pan.x = drag.pan.x + q.x - drag.start.x;
        pan.y = drag.pan.y + q.y - drag.start.y;
        draw();
    } else if (Math.hypot(q.x - drag.start.x, q.y - drag.start.y) > 2) {
        if (!drag.moved) {
            snapshot();
            drag.moved = true;
        }
        const r = active(),
            p = r.cells.find(p => p.id === state.selected);
        p.x = Math.max(0, Math.min(r.width - 1, (q.x - pan.x) / zoom));
        p.y = Math.max(0, Math.min(r.height - 1, (q.y - pan.y) / zoom));
        p.edited_at = new Date().toISOString();
        draw();
    }
};
$('canvas').onpointerup = () => {
    drag = null;
    render();
};
$('canvas').onpointercancel = () => {
    drag = null;
    render();
};

function zoomAt(f, q) {
    const old = zoom;
    zoom = Math.max(.05, Math.min(40, zoom * f));
    pan.x = q.x - (q.x - pan.x) * zoom / old;
    pan.y = q.y - (q.y - pan.y) * zoom / old;
    draw();
}
$('canvas').addEventListener('wheel', e => {
    e.preventDefault();
    zoomAt(e.deltaY < 0 ? 1.12 : 1 / 1.12, screen(e));
}, {
    passive: false
});
async function infer() {
    if (state.busy || !active()) return;
    const r = active();
    if (r.cells.length && !confirm('Replace annotations on this image? Save your session first.')) return;
    state.busy = true;
    controls();
    message('Inference queued…');
    try {
        const m = $('model').value,
            job = await api('/api/predict', {
                image: r.data,
                model: m,
                threshold: Number($('threshold').value)
            });
        state.job = job.job;
        for (;;) {
            await new Promise(res => setTimeout(res, 400));
            const j = await api('/api/jobs/' + job.job);
            $('progress').value = j.progress;
            message(j.status === 'running' ? `Inference ${Math.round(j.progress*100)}% · cancellation takes effect after the current tile` : 'Inference queued…');
            if (j.status === 'error') throw Error(j.error);
            if (j.status === 'cancelled') {
                message('Inference cancelled. Existing annotations preserved.');
                break;
            }
            if (j.status === 'complete') {
                r.result = freezeTree(copy(j.result));
                r.model = m;
                r.classes = copy(j.result.classes);
                r.original = freezeTree(copy(j.result.cells));
                r.provenance_status = "Produced by this server session; model hash verified";
                r.cells = r.original.map(o => ({
                    id: o.id,
                    x: o.x,
                    y: o.y,
                    category_id: o.category_id,
                    original_id: o.id,
                    reviewed: false,
                    deleted: false
                }));
                r.undo = [];
                r.redo = [];
                state.selected = ranked()[0]?.id ?? null;
                message(`Ready: ${r.cells.length} nuclei. Review candidates are not confirmed errors.`);
                break;
            }
        }
    } catch (e) {
        message(e.message, true);
    } finally {
        state.busy = false;
        state.job = null;
        render();
    }
}

function download(name, data, type = 'application/json') {
    const a = document.createElement('a'),
        url = URL.createObjectURL(new Blob([typeof data === 'string' ? data : JSON.stringify(data, null, 2)], {
            type
        }));
    a.href = url;
    a.download = name;
    a.textContent = `Download ${name}`;
    a.style.display = 'block';
    a.style.marginTop = '12px';
    const previous = document.getElementById('downloadReady');
    if (previous) {
        URL.revokeObjectURL(previous.href);
        previous.remove();
    }
    a.id = 'downloadReady';
    const dialog = $('exportDialog');
    (dialog.open ? dialog : document.body).appendChild(a);
    a.click();
}

function session() {
    return {
        schema: 'speedycell-session',
        version: 1,
        created_at: new Date().toISOString(),
        images: state.images.map(({
            im,
            undo,
            redo,
            ...r
        }) => copy(r))
    };
}

function pointsExport() {
    return {
        schema: 'speedycell-points',
        version: 1,
        coordinate_system: 'original image pixels, xy',
        images: state.images.map(r => ({
            name: r.name,
            image_sha256: r.image_sha256,
            width: r.width,
            height: r.height,
            classes: r.classes,
            model: r.model,
            model_sha256: r.result?.model_sha256 ?? null,
            provenance_status: r.provenance_status ?? 'Unverified',
            points: r.cells.filter(c => !c.deleted).map(c => ({
                id: c.id,
                x: c.x,
                y: c.y,
                category_id: c.category_id,
                reviewed: c.reviewed,
                original_id: c.original_id,
                edited_at: c.edited_at ?? null,
                source: c.original_id == null ? 'manual' : 'model'
            }))
        }))
    };
}

function csv() {
    const quote = v => '"' + (typeof v === 'string' && /^[=+@\-\t\r\n]/.test(v) ? "'" : '') + String(v ?? '').replace(/"/g, '""') + '"';
    let rows = [
        ['image', 'width', 'height', 'id', 'x', 'y', 'category_id', 'class', 'reviewed', 'source', 'model', 'provenance_status']
    ];
    for (const r of state.images)
        for (const c of r.cells.filter(c => !c.deleted)) rows.push([r.name, r.width, r.height, c.id, c.x, c.y, c.category_id, r.classes.find(k => k.id === c.category_id)?.name, c.reviewed, c.original_id == null ? 'manual' : 'model', r.model, r.provenance_status ?? 'Unverified']);
    return rows.map(r => r.map(quote).join(',')).join('\n');
}

function coco() {
    const out = {
        info: {
            description: 'SpeedyCell point annotations, no nuclear boxes or masks',
            schema_version: 1
        },
        images: [],
        categories: [],
        annotations: []
    };
    let aid = 1;
    state.images.forEach((r, i) => {
        out.images.push({
            id: i + 1,
            file_name: r.name,
            image_sha256: r.image_sha256,
            width: r.width,
            height: r.height,
            provenance_status: r.provenance_status ?? 'Unverified',
            model_sha256: r.result?.model_sha256 ?? null
        });
        const map = {};
        for (const c of r.classes) {
            let cat = out.categories.find(k => k.source_key === JSON.stringify([r.model, r.result?.model_sha256 ?? null, c.id, c.name]));
            if (!cat) {
                cat = {
                    id: out.categories.length + 1,
                    name: r.model + ':' + c.name,
                    source_key: JSON.stringify([r.model, r.result?.model_sha256 ?? null, c.id, c.name]),
                    keypoints: ['centre'],
                    skeleton: []
                };
                out.categories.push(cat);
            }
            map[c.id] = cat.id;
        }
        for (const c of r.cells.filter(c => !c.deleted)) out.annotations.push({
            id: aid++,
            image_id: i + 1,
            category_id: map[c.category_id],
            keypoints: [c.x, c.y, 2],
            num_keypoints: 1,
            iscrowd: 0,
            attributes: {
                reviewed: c.reviewed,
                original_prediction_id: c.original_id,
                source: c.original_id == null ? 'manual' : 'model',
                model: r.model
            }
        });
    });
    return out;
}
async function restore(s) {
    if (s.schema !== 'speedycell-session' || s.version !== 1 || !Array.isArray(s.images) || s.images.length > 100) throw Error('Unsupported or invalid session');
    const restored = [];
    for (const r of s.images) {
        if (!/^data:image\/(png|jpeg|webp);base64,/.test(r.data) || !Array.isArray(r.classes) || !Array.isArray(r.cells) || !Array.isArray(r.original)) throw Error('Invalid image/session data');
        if (new Set(r.classes.map(c => c.id)).size !== r.classes.length) throw Error('Duplicate class ID');
        if (typeof r.model !== 'string' || !r.model) throw Error('Missing model/schema identity');
        if (r.classes.some(c => !Number.isInteger(c.id) || typeof c.name !== 'string' || !/^#[0-9a-f]{6}$/i.test(c.color))) throw Error('Invalid classes');
        if (r.image_sha256 !== await imageHash(r.data)) throw Error('Image checksum mismatch');
        const im = await loadImage(r.data);
        if (im.width !== r.width || im.height !== r.height || Math.max(r.width, r.height) > 4096) throw Error('Image dimensions mismatch');
        const ids = new Set();
        for (const c of r.cells) {
            if (!Number.isInteger(c.id) || ids.has(c.id) || !Number.isFinite(c.x) || !Number.isFinite(c.y) || c.x < 0 || c.y < 0 || c.x >= r.width || c.y >= r.height || !r.classes.some(k => k.id === c.category_id)) throw Error('Invalid annotation');
            ids.add(c.id);
            if (c.original_id != null && !r.original.some(o => o.id === c.original_id)) throw Error('Missing original prediction');
        }
        const originals = new Set();
        const linked = new Set();
        for (const c of r.cells) {
            if (c.original_id != null) {
                if (linked.has(c.original_id)) throw Error('Duplicate original linkage');
                linked.add(c.original_id);
            }
        }
        for (const o of r.original) {
            if (originals.has(o.id)) throw Error('Duplicate prediction ID');
            originals.add(o.id);
            if (!Number.isInteger(o.id) || !Number.isFinite(o.x) || !Number.isFinite(o.y) || !Array.isArray(o.probabilities) || !o.probabilities.every(x => Number.isFinite(x) && x >= 0 && x <= 1) || !o.uncertainty || !Object.values(o.uncertainty).every(Number.isFinite)) throw Error('Invalid original prediction');
            if (o.x < 0 || o.y < 0 || o.x >= r.width || o.y >= r.height || !Number.isFinite(o.score) || o.score < 0 || o.score > 1 || Math.abs(o.probabilities.reduce((a, b) => a + b, 0) - 1) > 1e-5 || o.probabilities.length !== r.result?.classes?.length) throw Error('Invalid model probabilities or coordinates');
            const v = o.covariance_pixel2;
            if (!Array.isArray(v) || v.length !== 2 || v.some(x => !Array.isArray(x) || x.length !== 2 || !x.every(Number.isFinite)) || Math.abs(v[0][1] - v[1][0]) > 1e-5 || v[0][0] < 0 || v[1][1] < 0 || v[0][0] * v[1][1] - v[0][1] * v[1][0] < -1e-5) throw Error('Invalid covariance');
            if (!['detection', 'classification', 'localization'].every(k => Number.isFinite(o.uncertainty[k]) && o.uncertainty[k] >= 0) || o.uncertainty.detection > 1 || o.uncertainty.classification > 1 + 1e-6) throw Error('Invalid uncertainty');
        }
        if (r.original.length) await api('/api/validate-originals', {
            originals: r.original,
            class_ids: r.result.classes.map(c => c.id),
            width: r.width,
            height: r.height
        });
        const cleanCells = r.cells.map(c => ({
            id: c.id,
            x: c.x,
            y: c.y,
            category_id: c.category_id,
            original_id: c.original_id ?? null,
            reviewed: !!c.reviewed,
            deleted: !!c.deleted,
            ...(c.edited_at ? {
                edited_at: String(c.edited_at)
            } : {})
        }));
        restored.push({
            ...copy(r),
            original: freezeTree(copy(r.original)),
            cells: cleanCells,
            result: r.result ? freezeTree({
                ...copy(r.result),
                cells: copy(r.original)
            }) : null,
            provenance_status: 'Imported session — model provenance not independently verified',
            im,
            undo: [],
            redo: []
        });
    }
    state.images = restored;
    state.current = -1;
    if (restored.length) choose(0);
    else render();
    message('Session restored. Original predictions and corrections retained.');
}
$('files').onchange = e => {
    files(e.target.files);
    e.target.value = '';
};
$('drop').ondragover = e => {
    e.preventDefault();
    $('drop').classList.add('over');
};
$('drop').ondragleave = () => $('drop').classList.remove('over');
$('drop').ondrop = e => {
    e.preventDefault();
    $('drop').classList.remove('over');
    files(e.dataTransfer.files);
};
$('model').onchange = modelChanged;
$('threshold').oninput = () => $('thresholdValue').textContent = Number($('threshold').value).toFixed(2);
$('infer').onclick = infer;
$('cancel').onclick = async () => {
    if (state.job) {
        await api('/api/cancel/' + state.job, {});
        message('Cancellation requested…');
    }
};
$('connect').onclick = connect;
$('fit').onclick = fit;
$('zoomIn').onclick = () => zoomAt(1.25, {
    x: $('viewport').clientWidth / 2,
    y: $('viewport').clientHeight / 2
});
$('zoomOut').onclick = () => zoomAt(.8, {
    x: $('viewport').clientWidth / 2,
    y: $('viewport').clientHeight / 2
});
$('add').onclick = () => {
    state.adding = !state.adding;
    render();
};
$('undo').onclick = () => history();
$('redo').onclick = () => history(true);
for (const id of ['overlay', 'originalOverlay', 'ellipses']) $(id).onchange = draw;
for (const b of document.querySelectorAll('[data-score]')) b.onclick = () => {
    state.score = b.dataset.score;
    document.querySelectorAll('[data-score]').forEach(x => x.classList.toggle('active', x === b));
    $('scoreInfo').textContent = {
        detection: '1 − presence probability · higher first',
        classification: 'Normalized foreground entropy · higher first',
        localization: 'Maximum directional standard deviation · pixels'
    } [state.score];
    state.selected = ranked()[0]?.id ?? null;
    render();
};
$('top').onchange = () => {
    $('custom').hidden = $('top').value !== 'custom';
    $('scoreThreshold').hidden = $('top').value !== 'threshold';
    render();
};
$('custom').onchange = render;
$('scoreThreshold').onchange = render;
$('newClass').onclick = () => {
    const r = active(),
        name = $('className').value.trim();
    if (state.busy || !r || !name || r.classes.some(c => c.name === name)) return;
    snapshot();
    r.classes.push({
        id: Math.max(...r.classes.map(c => c.id), 0) + 1,
        name,
        color: '#7755aa'
    });
    $('className').value = '';
    render();
};
$('save').onclick = () => download('speedycell-session.json', session());
$('open').onclick = () => $('session').click();
$('session').onchange = async e => {
    try {
        if (e.target.files[0].size > 150e6) throw Error('Session limit150MB');
        await restore(JSON.parse(await e.target.files[0].text()));
    } catch (e) {
        message(e.message, true);
    }
    e.target.value = '';
};
$('export').onclick = () => $('exportDialog').showModal();
$('closeExport').onclick = () => $('exportDialog').close();
$('exportJSON').onclick = () => download('speedycell-points.json', pointsExport());
$('copyJSON').onclick = async () => {
    try {
        await navigator.clipboard.writeText(JSON.stringify(pointsExport(), null, 2));
        $('copyJSON').textContent = 'Copied';
    } catch {
        $('copyJSON').textContent = 'Copy unavailable — use Point JSON';
    }
};
$('exportCSV').onclick = () => download('speedycell-points.csv', csv(), 'text/csv');
$('exportCOCO').onclick = () => download('speedycell-coco-points.json', coco());
window.addEventListener('keydown', e => {
    if (/INPUT|SELECT|TEXTAREA/.test(e.target.tagName) || state.busy) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        history(e.shiftKey);
        return;
    }
    if (e.key === 'a') $('add').click();
    if (e.key === 'r') $('accept')?.click();
    if (e.key === 'Delete') $('remove')?.click();
});
window.addEventListener('resize', () => active() ? fit() : draw());
window.addEventListener('beforeunload', e => {
    if (state.images.length) {
        e.preventDefault();
        e.returnValue = '';
    }
});
window.studio = {
    state,
    session,
    restore,
    ranked,
    pointsExport,
    csv,
    coco,
    addImage,
    choose,
    move,
    history
};
connect();