/* Chitra AI front end: generate a picture, paint a mask over part of it, repaint that part. */
(() => {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const MAX_UPLOAD_SIDE = 1536;
  const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
  const REQUEST_TIMEOUT_MS = 150000;
  const HISTORY_LIMIT = 24;
  const MASK_COLOR = '#ff3b1f';
  const FALLBACK_STYLES = [
    { id: 'none', label: 'No style' }, { id: 'photo', label: 'Photo' },
    { id: 'illustration', label: 'Illustration' }, { id: 'watercolor', label: 'Watercolour' },
  ];
  const SAMPLES = [
    'A lighthouse on a rocky cliff at golden hour, waves crashing below',
    'A busy tea stall on a rainy street at night, warm lamps reflecting on wet stones',
    'A red fox curled up asleep in fresh snow',
    'A tiny robot watering potted plants on a sunny balcony',
  ];

  const el = {
    stage: $('stage'), frame: $('frame'), view: $('view'), mask: $('mask'), brush: $('brush'),
    empty: $('empty'), emptyText: $('empty-text'), busy: $('busy'), busyText: $('busy-text'),
    busyTime: $('busy-time'), drop: $('drop'), actions: $('actions'), download: $('download'),
    toEdit: $('to-edit'), revert: $('revert'), compare: $('compare'), meta: $('meta'),
    banner: $('banner'), alert: $('alert'), tabCreate: $('tab-create'), tabEdit: $('tab-edit'),
    panelCreate: $('panel-create'), panelEdit: $('panel-edit'), prompt: $('prompt'), count: $('count'),
    samples: $('samples'), styles: $('styles'), seed: $('seed'), seedLock: $('seed-lock'),
    editPrompt: $('edit-prompt'), file: $('file'), size: $('size'), sizeOut: $('size-out'),
    strength: $('strength'), strengthOut: $('strength-out'), undo: $('undo'), clear: $('clear'),
    goGenerate: $('go-generate'), goEdit: $('go-edit'), history: $('history'), strip: $('strip'),
    clearHistory: $('clear-history'),
  };
  const viewCtx = el.view.getContext('2d');
  const maskCtx = el.mask.getContext('2d');

  const state = {
    mode: 'create', ready: true, busy: false, timer: 0,
    current: null, currentImg: null, previous: null, previousImg: null,
    strokes: [], stroke: null, history: [],
  };

  /* ---------- small helpers ---------- */

  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
  };

  function loadImage(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => reject(new Error('Could not load the image.'));
      img.src = src;
    });
  }

  function radioValue(name) {
    const r = document.querySelector(`input[name="${name}"]:checked`);
    return r ? r.value : '';
  }

  function showError(msg) { el.alert.textContent = msg; el.alert.hidden = false; }
  function hideError() { el.alert.hidden = true; el.alert.textContent = ''; }

  function uid() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 8); }

  async function makeEntry(fields) {
    const img = await loadImage(fields.src);
    const t = document.createElement('canvas');
    const s = 224 / Math.max(img.naturalWidth, img.naturalHeight);
    t.width = Math.max(1, Math.round(img.naturalWidth * s));
    t.height = Math.max(1, Math.round(img.naturalHeight * s));
    t.getContext('2d').drawImage(img, 0, 0, t.width, t.height);
    return {
      id: uid(), created: Date.now(), w: img.naturalWidth, h: img.naturalHeight,
      thumb: t.toDataURL('image/jpeg', 0.8), ...fields,
    };
  }

  /* ---------- API ---------- */

  async function api(path, body) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), REQUEST_TIMEOUT_MS);
    try {
      const res = await fetch(path, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body), signal: ctrl.signal,
      });
      let data = null;
      try { data = await res.json(); } catch { data = null; }
      if (!res.ok) {
        if (data && data.error) throw new Error(data.error);
        if (res.status === 502 || res.status === 503) throw new Error('The server is starting up or busy. Please try again in a minute.');
        throw new Error(`Request failed (HTTP ${res.status}).`);
      }
      if (!data || !data.image) throw new Error('The server sent an unexpected reply.');
      return data;
    } catch (err) {
      if (err.name === 'AbortError') throw new Error('This is taking too long. Please try again.');
      if (err instanceof TypeError) throw new Error("Couldn't reach the server. Check your connection and try again.");
      throw err;
    } finally {
      clearTimeout(timer);
    }
  }

  async function loadStatus() {
    try {
      const res = await fetch('/api/status');
      const s = await res.json();
      state.ready = !!s.ready;
      renderStyles(Array.isArray(s.styles) && s.styles.length ? s.styles : FALLBACK_STYLES);
      if (!s.ready) {
        el.banner.textContent = "The AI service isn't connected on this server yet, so Generate and Apply edit are switched off.";
        el.banner.hidden = false;
      }
    } catch {
      renderStyles(FALLBACK_STYLES);
    }
    refreshButtons();
  }

  /* ---------- stage ---------- */

  function fit() {
    if (el.frame.hidden || !el.view.width) return;
    const pad = 24;
    const sw = el.stage.clientWidth - pad;
    const sh = el.stage.clientHeight - pad;
    const s = Math.min(sw / el.view.width, sh / el.view.height);
    el.frame.style.width = Math.max(1, Math.floor(el.view.width * s)) + 'px';
    el.frame.style.height = Math.max(1, Math.floor(el.view.height * s)) + 'px';
  }

  async function show(entry) {
    const img = await loadImage(entry.src);
    state.current = entry;
    state.currentImg = img;
    el.view.width = el.mask.width = img.naturalWidth;
    el.view.height = el.mask.height = img.naturalHeight;
    viewCtx.drawImage(img, 0, 0);
    state.strokes = [];
    state.stroke = null;
    redrawMask();
    el.frame.hidden = false;
    el.empty.hidden = true;
    el.actions.hidden = false;
    fit();
    updateActions();
    markHistory();
  }

  function drawView(img) {
    viewCtx.clearRect(0, 0, el.view.width, el.view.height);
    viewCtx.drawImage(img, 0, 0, el.view.width, el.view.height);
  }

  function updateActions() {
    const c = state.current;
    if (!c) return;
    const ext = (c.src.startsWith('data:image/jpeg') ? 'jpg' : 'png');
    el.download.href = c.src;
    el.download.download = `chitra-${c.kind}-${c.seed != null ? c.seed : c.id}.${ext}`;
    el.toEdit.hidden = state.mode !== 'create';
    el.revert.hidden = el.compare.hidden = !state.previous;
    const parts = [];
    if (c.kind === 'generated') parts.push('Generated');
    if (c.kind === 'edited') parts.push('Edited');
    if (c.kind === 'uploaded') parts.push('Your image');
    parts.push(`${c.w} × ${c.h}`);
    if (c.seed != null) parts.push(`seed ${c.seed}`);
    el.meta.textContent = parts.join(' · ');
    refreshButtons();
  }

  function refreshButtons() {
    el.goGenerate.disabled = state.busy || !state.ready;
    el.goEdit.disabled = state.busy || !state.ready || !state.current;
    el.undo.disabled = !state.strokes.length;
    el.clear.disabled = !state.strokes.length;
  }

  function setBusy(on, text) {
    state.busy = on;
    el.busy.hidden = !on;
    el.busyText.textContent = text || '';
    clearInterval(state.timer);
    if (on) {
      const t0 = performance.now();
      el.busyTime.textContent = '0 s';
      state.timer = setInterval(() => {
        el.busyTime.textContent = `${Math.round((performance.now() - t0) / 1000)} s`;
      }, 500);
    }
    refreshButtons();
  }

  function setMode(mode) {
    state.mode = mode;
    const editing = mode === 'edit';
    el.tabCreate.setAttribute('aria-selected', String(!editing));
    el.tabEdit.setAttribute('aria-selected', String(editing));
    el.tabCreate.tabIndex = editing ? -1 : 0;
    el.tabEdit.tabIndex = editing ? 0 : -1;
    el.panelCreate.hidden = editing;
    el.panelEdit.hidden = !editing;
    el.stage.classList.toggle('editing', editing);
    el.mask.style.visibility = editing ? 'visible' : 'hidden';
    el.brush.hidden = true;
    el.emptyText.textContent = editing
      ? 'Upload, drop or paste an image, or make one in Create.'
      : 'Describe it in a sentence and press Generate.';
    hideError();
    updateActions();
  }

  /* ---------- mask painting ---------- */

  function sizeValue() { return Number(el.size.value); }

  function paint(ctx, stroke, from) {
    const pts = stroke.points;
    ctx.save();
    ctx.globalCompositeOperation = stroke.tool === 'eraser' ? 'destination-out' : 'source-over';
    ctx.strokeStyle = ctx.fillStyle = MASK_COLOR;
    ctx.lineWidth = stroke.width;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    if (pts.length === 1) {
      ctx.beginPath();
      ctx.arc(pts[0][0], pts[0][1], stroke.width / 2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      const start = Math.max(0, from - 1);
      ctx.beginPath();
      ctx.moveTo(pts[start][0], pts[start][1]);
      for (let i = start + 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.stroke();
    }
    ctx.restore();
  }

  function redrawMask() {
    maskCtx.clearRect(0, 0, el.mask.width, el.mask.height);
    for (const s of state.strokes) paint(maskCtx, s, 0);
    refreshButtons();
  }

  function pointOf(e) {
    const r = el.mask.getBoundingClientRect();
    const scale = el.mask.width / r.width;
    return { x: (e.clientX - r.left) * scale, y: (e.clientY - r.top) * scale, scale };
  }

  function moveBrush(e) {
    if (state.mode !== 'edit' || e.pointerType === 'touch') { el.brush.hidden = true; return; }
    const r = el.frame.getBoundingClientRect();
    const d = sizeValue();
    el.brush.style.width = el.brush.style.height = d + 'px';
    el.brush.style.left = (e.clientX - r.left) + 'px';
    el.brush.style.top = (e.clientY - r.top) + 'px';
    el.brush.hidden = false;
  }

  function onPointerDown(e) {
    if (state.mode !== 'edit' || state.busy || !state.current || e.button > 0) return;
    e.preventDefault();
    try { el.mask.setPointerCapture(e.pointerId); } catch { /* not capturable */ }
    const p = pointOf(e);
    state.stroke = { tool: radioValue('tool') || 'brush', width: sizeValue() * p.scale, points: [[p.x, p.y]] };
    state.strokes.push(state.stroke);
    paint(maskCtx, state.stroke, 0);
    moveBrush(e);
    hideError();
  }

  function onPointerMove(e) {
    moveBrush(e);
    if (!state.stroke) return;
    const p = pointOf(e);
    const pts = state.stroke.points;
    const last = pts[pts.length - 1];
    if (Math.hypot(p.x - last[0], p.y - last[1]) < 1) return;
    pts.push([p.x, p.y]);
    paint(maskCtx, state.stroke, pts.length - 1);
  }

  function onPointerUp() {
    state.stroke = null;
    refreshButtons();
  }

  function maskHasPaint() {
    if (!state.strokes.length) return false;
    const t = document.createElement('canvas');
    t.width = 256;
    t.height = Math.max(1, Math.round(256 * el.mask.height / el.mask.width));
    const c = t.getContext('2d', { willReadFrequently: true });
    c.drawImage(el.mask, 0, 0, t.width, t.height);
    const d = c.getImageData(0, 0, t.width, t.height).data;
    for (let i = 3; i < d.length; i += 4) if (d[i] > 16) return true;
    return false;
  }

  function exportMask() {
    const w = el.mask.width, h = el.mask.height;
    const white = document.createElement('canvas');
    white.width = w; white.height = h;
    const wc = white.getContext('2d');
    wc.drawImage(el.mask, 0, 0);
    wc.globalCompositeOperation = 'source-in';
    wc.fillStyle = '#fff';
    wc.fillRect(0, 0, w, h);
    const out = document.createElement('canvas');
    out.width = w; out.height = h;
    const oc = out.getContext('2d');
    oc.fillStyle = '#000';
    oc.fillRect(0, 0, w, h);
    oc.drawImage(white, 0, 0);
    return out.toDataURL('image/png');
  }

  /* ---------- actions ---------- */

  async function onGenerate(e) {
    e.preventDefault();
    if (state.busy) return;
    const prompt = el.prompt.value.trim();
    if (prompt.length < 3) { showError('Write a few words describing the picture first.'); el.prompt.focus(); return; }
    hideError();
    const body = { prompt, style: radioValue('style') || 'none', quality: radioValue('quality') || 'fast' };
    if (el.seedLock.checked && el.seed.value !== '') body.seed = Number(el.seed.value);
    store.set('chitra.prompt', prompt);
    setBusy(true, 'Painting your picture');
    try {
      const data = await api('/api/generate', body);
      el.seed.value = data.seed;
      const entry = await makeEntry({ src: data.image, kind: 'generated', prompt, seed: data.seed, style: body.style });
      state.previous = state.previousImg = null;
      await show(entry);
      addHistory(entry);
      el.meta.textContent += ` · ${(data.elapsed_ms / 1000).toFixed(1)} s`;
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function onEdit(e) {
    e.preventDefault();
    if (state.busy) return;
    if (!state.current) { showError('Generate or upload a picture first.'); return; }
    if (!maskHasPaint()) { showError('Paint over the part of the picture you want to change.'); return; }
    const prompt = el.editPrompt.value.trim();
    if (prompt.length < 3) { showError('Describe what should appear in the painted area.'); el.editPrompt.focus(); return; }
    hideError();
    setBusy(true, 'Repainting the area');
    try {
      const data = await api('/api/edit', {
        image: state.current.src, mask: exportMask(), prompt, strength: Number(el.strength.value) / 100,
      });
      const before = state.current, beforeImg = state.currentImg;
      const entry = await makeEntry({ src: data.image, kind: 'edited', prompt, seed: data.seed, parent: before.id });
      await show(entry);
      state.previous = before;
      state.previousImg = beforeImg;
      addHistory(entry);
      updateActions();
    } catch (err) {
      showError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function useFile(file) {
    if (!file) return;
    if (!/^image\/(png|jpeg|webp)$/.test(file.type)) { showError('Use a PNG, JPEG or WebP image.'); return; }
    if (file.size > MAX_UPLOAD_BYTES) { showError('That file is over 25 MB. Try a smaller one.'); return; }
    hideError();
    try {
      const url = URL.createObjectURL(file);
      let img;
      try { img = await loadImage(url); } finally { URL.revokeObjectURL(url); }
      const s = Math.min(1, MAX_UPLOAD_SIDE / Math.max(img.naturalWidth, img.naturalHeight));
      const c = document.createElement('canvas');
      c.width = Math.max(1, Math.round(img.naturalWidth * s));
      c.height = Math.max(1, Math.round(img.naturalHeight * s));
      const ctx = c.getContext('2d');
      const png = file.type === 'image/png';
      if (!png) { ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, c.width, c.height); }
      ctx.drawImage(img, 0, 0, c.width, c.height);
      const src = c.toDataURL(png ? 'image/png' : 'image/jpeg', 0.95);
      const entry = await makeEntry({ src, kind: 'uploaded', prompt: file.name });
      state.previous = state.previousImg = null;
      setMode('edit');
      await show(entry);
      addHistory(entry);
    } catch {
      showError("Couldn't open that image.");
    }
  }

  /* ---------- history (kept in this browser with IndexedDB) ---------- */

  const db = {
    handle: null,
    open() {
      return new Promise((resolve) => {
        try {
          const req = indexedDB.open('chitra-ai', 1);
          req.onupgradeneeded = () => req.result.createObjectStore('images', { keyPath: 'id' });
          req.onsuccess = () => { db.handle = req.result; resolve(db.handle); };
          req.onerror = () => resolve(null);
        } catch { resolve(null); }
      });
    },
    run(mode, fn) {
      return new Promise((resolve) => {
        if (!db.handle) { resolve(null); return; }
        try {
          const tx = db.handle.transaction('images', mode);
          const req = fn(tx.objectStore('images'));
          tx.oncomplete = () => resolve(req ? req.result : null);
          tx.onerror = tx.onabort = () => resolve(null);
        } catch { resolve(null); }
      });
    },
    all() { return db.run('readonly', (s) => s.getAll()); },
    put(v) { return db.run('readwrite', (s) => s.put(v)); },
    del(id) { return db.run('readwrite', (s) => s.delete(id)); },
    clear() { return db.run('readwrite', (s) => s.clear()); },
  };

  function addHistory(entry) {
    state.history.unshift(entry);
    for (const old of state.history.splice(HISTORY_LIMIT)) db.del(old.id);
    db.put(entry);
    renderStrip();
  }

  function renderStrip() {
    el.history.hidden = !state.history.length;
    el.strip.replaceChildren(...state.history.map((h) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.dataset.id = h.id;
      const kind = h.kind === 'edited' ? 'Edited' : h.kind === 'uploaded' ? 'Uploaded' : 'Generated';
      b.setAttribute('aria-label', `${kind}: ${h.prompt || 'picture'}`);
      b.title = h.prompt || '';
      const img = document.createElement('img');
      img.src = h.thumb;
      img.alt = '';
      img.loading = 'lazy';
      b.append(img);
      return b;
    }));
    markHistory();
  }

  function markHistory() {
    for (const b of el.strip.children) {
      b.setAttribute('aria-current', String(!!state.current && b.dataset.id === state.current.id));
    }
  }

  /* ---------- wiring ---------- */

  function renderStyles(styles) {
    const saved = store.get('chitra.style') || 'none';
    el.styles.replaceChildren(...styles.flatMap((s) => {
      const input = document.createElement('input');
      input.type = 'radio';
      input.name = 'style';
      input.id = `style-${s.id}`;
      input.value = s.id;
      input.checked = s.id === saved;
      const label = document.createElement('label');
      label.htmlFor = input.id;
      label.textContent = s.label;
      return [input, label];
    }));
    if (!radioValue('style') && el.styles.firstElementChild) el.styles.firstElementChild.checked = true;
  }

  function renderSamples() {
    el.samples.replaceChildren(...SAMPLES.map((text) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = text.length > 38 ? text.slice(0, 36) + '…' : text;
      b.title = text;
      b.addEventListener('click', () => { el.prompt.value = text; updateCount(); el.prompt.focus(); });
      return b;
    }));
  }

  function updateCount() { el.count.textContent = `${el.prompt.value.length} / ${el.prompt.maxLength || 1000}`; }

  function submitOnCtrlEnter(form) {
    return (e) => {
      if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) { e.preventDefault(); form.requestSubmit(); }
    };
  }

  el.panelCreate.addEventListener('submit', onGenerate);
  el.panelEdit.addEventListener('submit', onEdit);
  el.prompt.addEventListener('keydown', submitOnCtrlEnter(el.panelCreate));
  el.editPrompt.addEventListener('keydown', submitOnCtrlEnter(el.panelEdit));
  el.prompt.addEventListener('input', updateCount);
  el.styles.addEventListener('change', () => store.set('chitra.style', radioValue('style')));

  el.tabCreate.addEventListener('click', () => setMode('create'));
  el.tabEdit.addEventListener('click', () => setMode('edit'));
  for (const tab of [el.tabCreate, el.tabEdit]) {
    tab.addEventListener('keydown', (e) => {
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
        const next = state.mode === 'create' ? 'edit' : 'create';
        setMode(next);
        (next === 'edit' ? el.tabEdit : el.tabCreate).focus();
      }
    });
  }

  el.toEdit.addEventListener('click', () => { setMode('edit'); el.editPrompt.focus(); });
  el.revert.addEventListener('click', async () => {
    if (!state.previous) return;
    const back = state.previous;
    state.previous = state.previousImg = null;
    await show(back);
  });
  const peek = (on) => {
    if (!state.previousImg || !state.currentImg) return;
    drawView(on ? state.previousImg : state.currentImg);
    el.compare.textContent = on ? 'Showing original' : 'Hold to compare';
  };
  el.compare.addEventListener('pointerdown', (e) => { e.preventDefault(); peek(true); });
  for (const ev of ['pointerup', 'pointerleave', 'pointercancel', 'blur']) el.compare.addEventListener(ev, () => peek(false));
  el.compare.addEventListener('keydown', (e) => { if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); peek(true); } });
  el.compare.addEventListener('keyup', () => peek(false));

  el.mask.addEventListener('pointerdown', onPointerDown);
  el.mask.addEventListener('pointermove', onPointerMove);
  el.mask.addEventListener('pointerup', onPointerUp);
  el.mask.addEventListener('pointercancel', onPointerUp);
  el.mask.addEventListener('pointerleave', () => { if (!state.stroke) el.brush.hidden = true; });

  el.size.addEventListener('input', () => { el.sizeOut.textContent = el.size.value; });
  el.strength.addEventListener('input', () => { el.strengthOut.textContent = `${el.strength.value}%`; });
  el.undo.addEventListener('click', () => { state.strokes.pop(); redrawMask(); });
  el.clear.addEventListener('click', () => { state.strokes = []; redrawMask(); });
  el.file.addEventListener('change', () => { useFile(el.file.files[0]); el.file.value = ''; });

  let clearArmed = 0;
  el.clearHistory.addEventListener('click', () => {
    if (Date.now() - clearArmed < 4000) {
      state.history = [];
      db.clear();
      renderStrip();
      el.clearHistory.textContent = 'Clear';
      clearArmed = 0;
      return;
    }
    clearArmed = Date.now();
    el.clearHistory.textContent = 'Tap again to clear all';
    setTimeout(() => { if (clearArmed && Date.now() - clearArmed >= 4000) el.clearHistory.textContent = 'Clear'; }, 4100);
  });
  el.strip.addEventListener('click', async (e) => {
    const b = e.target.closest('button[data-id]');
    if (!b || state.busy) return;
    const entry = state.history.find((h) => h.id === b.dataset.id);
    if (!entry) return;
    state.previous = state.previousImg = null;
    await show(entry);
  });

  document.addEventListener('keydown', (e) => {
    if (state.mode !== 'edit') return;
    const typing = e.target instanceof HTMLTextAreaElement || (e.target instanceof HTMLInputElement && e.target.type !== 'range' && e.target.type !== 'radio');
    if (typing) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); state.strokes.pop(); redrawMask(); }
    if (e.key === '[' || e.key === ']') {
      el.size.value = String(sizeValue() + (e.key === ']' ? 8 : -8));
      el.sizeOut.textContent = el.size.value;
    }
  });

  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
  document.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; dragDepth++; el.drop.hidden = false; });
  document.addEventListener('dragleave', (e) => { if (!hasFiles(e)) return; dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) el.drop.hidden = true; });
  document.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
  document.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    el.drop.hidden = true;
    useFile(e.dataTransfer.files[0]);
  });
  document.addEventListener('paste', (e) => {
    const item = Array.from((e.clipboardData && e.clipboardData.items) || []).find((i) => i.type.startsWith('image/'));
    if (item) { e.preventDefault(); useFile(item.getAsFile()); }
  });

  const ro = new ResizeObserver(fit);
  ro.observe(el.stage);

  /* ---------- start ---------- */

  renderSamples();
  renderStyles(FALLBACK_STYLES);
  const draft = store.get('chitra.prompt');
  if (draft) el.prompt.value = draft;
  updateCount();
  setMode('create');
  loadStatus();
  db.open().then(async () => {
    const items = await db.all();
    if (Array.isArray(items) && items.length) {
      state.history = items.sort((a, b) => b.created - a.created).slice(0, HISTORY_LIMIT);
      renderStrip();
    }
  });
})();
