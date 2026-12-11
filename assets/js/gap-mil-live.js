/* Live training figures of the MIL post: one label per picture, trained in the browser (no precomputed data).
   Toy SynMIL: pictures of 5 x 5 cells holding 3 to 5 different shapes out of ten; each picture is labelled with ONE of its
   shapes, picked at random. The model is the post's classifier in miniature: an encoder applied to every cell
   (12 x 12 pixels -> 32 features, ReLU), GAP over the 25 cells, a linear head to 10 scores (11 with background),
   cross-entropy on the one label, Adam. The data are drawn and the model trained in the page.
   The include (_includes/posts/gap-mil-live.html) writes every element of the figure; this script trains the model,
   draws the pictures and the chart and fills the scores. It finds elements by their data-part attribute.
   data-live-mil="background" on the figure adds the background class and the buttons for how pictures are labelled. */
(() => {
  'use strict';

  const K = 10, G = 5, N = G * G, P = 12, D = P * P, H = 32;
  const NAMES = ['circle', 'ring', 'square', 'triangle', 'plus', 'star', 'diamond', 'cross', 'bar', 'T', 'background'];
  const BG = K;
  const EPOCHS = 20, BATCH = 16, NTRAIN = 3200, NTEST = 400, LR = 0.004, NOISE = 0.3;
  const RIGHT = '#14857a', WRONG = '#d1495b';

  // mulberry32: a small seeded random generator, so every reader trains on the same pictures
  function seededRandom(seed) {
    return () => {
      seed = (seed + 0x6d2b79f5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function shuffle(a, rnd) {
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }

  function argmax(a) {
    let best = 0;
    for (let k = 1; k < a.length; k++) if (a[k] > a[best]) best = k;
    return best;
  }

  function softmax(a) {
    const mx = Math.max(...a), e = Array.from(a, (x) => Math.exp(x - mx)), sum = e.reduce((p, q) => p + q, 0);
    return e.map((x) => x / sum);
  }

  // The outline of shape cls in a unit box around the origin, as the canvas's current path.
  function traceShape(ctx, cls) {
    ctx.beginPath();
    const poly = (pts) => pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
    if (cls === 0) ctx.arc(0, 0, 1, 0, 2 * Math.PI);
    else if (cls === 1) { ctx.arc(0, 0, 1, 0, 2 * Math.PI); ctx.moveTo(0.52, 0); ctx.arc(0, 0, 0.52, 0, 2 * Math.PI, true); }
    else if (cls === 2) ctx.rect(-0.8, -0.8, 1.6, 1.6);
    else if (cls === 3) poly([0, 1, 2].map((i) => [1.08 * Math.cos(-Math.PI / 2 + 2 * Math.PI * i / 3), 1.08 * Math.sin(-Math.PI / 2 + 2 * Math.PI * i / 3) + 0.15]));
    else if (cls === 4) poly([[-0.28, -1], [0.28, -1], [0.28, -0.28], [1, -0.28], [1, 0.28], [0.28, 0.28], [0.28, 1], [-0.28, 1], [-0.28, 0.28], [-1, 0.28], [-1, -0.28], [-0.28, -0.28]]);
    else if (cls === 5) poly(Array.from({ length: 10 }, (_, i) => { const r = i % 2 ? 0.45 : 1.08, a = -Math.PI / 2 + Math.PI * i / 5; return [r * Math.cos(a), r * Math.sin(a)]; }));
    else if (cls === 6) poly([[0, -1.05], [1.05, 0], [0, 1.05], [-1.05, 0]]);
    else if (cls === 7) poly([[-0.26, -1.05], [0.26, -1.05], [0.26, -0.26], [1.05, -0.26], [1.05, 0.26], [0.26, 0.26], [0.26, 1.05], [-0.26, 1.05], [-0.26, 0.26], [-1.05, 0.26], [-1.05, -0.26], [-0.26, -0.26]]
      .map(([x, y]) => [(x - y) / Math.SQRT2, (x + y) / Math.SQRT2]));
    else if (cls === 8) ctx.rect(-1, -0.34, 2, 0.68);
    else poly([[-1, -1], [1, -1], [1, -0.45], [0.27, -0.45], [0.27, 1], [-0.27, 1], [-0.27, -0.45], [-1, -0.45]]);
    ctx.closePath();
  }

  // The outline of a shape instance (class, rotation, size, offset) centred at (cx, cy), unit pixels per box half-width.
  function traceInstance(ctx, inst, cx, cy, unit) {
    ctx.save();
    ctx.translate(cx + inst.dx * unit, cy + inst.dy * unit);
    ctx.rotate(inst.rot);
    ctx.scale(inst.size * unit, inst.size * unit);
    traceShape(ctx, inst.cls);
    ctx.restore();
  }

  // A cell's pixels: the instance drawn into a P x P canvas, as coverage values in [0, 1].
  const cellCanvas = document.createElement('canvas');
  cellCanvas.width = cellCanvas.height = P;
  const cellContext = cellCanvas.getContext('2d', { willReadFrequently: true });
  function rasterize(inst) {
    cellContext.clearRect(0, 0, P, P);
    cellContext.fillStyle = '#000';
    traceInstance(cellContext, inst, P / 2, P / 2, P / 2);
    cellContext.fill('evenodd');
    const px = cellContext.getImageData(0, 0, P, P).data, x = new Float32Array(D);
    for (let i = 0; i < D; i++) x[i] = px[4 * i + 3] / 255;
    return x;
  }

  // A picture ("bag"): 3 to 5 shapes in random cells and its one label. mode empty: one picture in ten is empty and
  // labelled background; label: background is one more thing in every picture and sometimes the label.
  function makeBag(rnd, mode = 'plain') {
    const empty = mode === 'empty' && rnd() < 0.1;
    const n = empty ? 0 : 3 + Math.floor(rnd() * 3);
    const classes = shuffle([...Array(K).keys()], rnd).slice(0, n);
    const cells = shuffle([...Array(N).keys()], rnd).slice(0, n);
    const items = Array(N).fill(null);
    classes.forEach((cls, j) => { items[cells[j]] = { cls, rot: (rnd() - 0.5) * 0.52, size: 0.62 + rnd() * 0.3, dx: (rnd() - 0.5) * 0.25, dy: (rnd() - 0.5) * 0.25 }; });
    let label = empty ? BG : classes[Math.floor(rnd() * n)];
    if (mode === 'label' && rnd() < 1 / (n + 1)) label = BG;
    return { items, classes, label, clean: items.map((it) => (it ? rasterize(it) : null)) };
  }

  function addNoise(bag, rnd) {
    return bag.clean.map((c) => {
      const x = new Float32Array(D);
      for (let i = 0; i < D; i++) x[i] = (c ? c[i] : 0) + (rnd() - 0.5) * NOISE;
      return x;
    });
  }

  // The classifier: encoder (D -> H, ReLU) on every cell, mean over cells, linear head (H -> classes), trained by Adam.
  // readout(bag) gives the cell scores Z and the image score z; step(bags) trains on one batch and returns its loss.
  function makeModel(rnd, classes) {
    const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
    const W1 = Float32Array.from({ length: H * D }, () => gauss() * Math.sqrt(2 / D)), b1 = new Float32Array(H);
    const W2 = Float32Array.from({ length: classes * H }, () => gauss() * Math.sqrt(1 / H)), b2 = new Float32Array(classes);
    const params = [W1, b1, W2, b2];
    const m = params.map((p) => new Float32Array(p.length)), v = params.map((p) => new Float32Array(p.length));
    let t = 0;
    const encode = (x, pre, hid) => {
      for (let j = 0; j < H; j++) {
        let s = b1[j];
        const o = j * D;
        for (let i = 0; i < D; i++) s += W1[o + i] * x[i];
        pre[j] = s; hid[j] = s > 0 ? s : 0;
      }
    };
    const head = (hid, out) => { for (let k = 0; k < classes; k++) { let s = b2[k]; for (let j = 0; j < H; j++) s += W2[k * H + j] * hid[j]; out[k] = s; } };
    const readout = (bag) => {
      const pre = new Float32Array(H), hid = new Float32Array(H);
      const Z = bag.x.map((x) => { encode(x, pre, hid); const z = new Float32Array(classes); head(hid, z); return z; });
      const z = new Float32Array(classes);
      for (const zi of Z) for (let k = 0; k < classes; k++) z[k] += zi[k] / N;
      return { Z, z };
    };
    const step = (bags, rnd) => {
      bags = bags.map((b) => ({ ...b, x: addNoise(b, rnd) }));
      const g = params.map((p) => new Float32Array(p.length)), [gW1, gb1, gW2, gb2] = g;
      const pres = Array.from({ length: N }, () => new Float32Array(H)), hids = Array.from({ length: N }, () => new Float32Array(H));
      const hbar = new Float32Array(H), z = new Float32Array(classes), dh = new Float32Array(H);
      let loss = 0;
      for (const bag of bags) {
        hbar.fill(0);
        for (let i = 0; i < N; i++) { encode(bag.x[i], pres[i], hids[i]); for (let j = 0; j < H; j++) hbar[j] += hids[i][j] / N; }
        head(hbar, z);
        const mx = Math.max(...z);
        let se = 0;
        for (let k = 0; k < classes; k++) { z[k] = Math.exp(z[k] - mx); se += z[k]; }
        for (let k = 0; k < classes; k++) z[k] /= se;
        loss -= Math.log(z[bag.label] + 1e-12);
        z[bag.label] -= 1;
        dh.fill(0);
        for (let k = 0; k < classes; k++) { gb2[k] += z[k]; for (let j = 0; j < H; j++) { gW2[k * H + j] += z[k] * hbar[j]; dh[j] += W2[k * H + j] * z[k]; } }
        for (let i = 0; i < N; i++) {
          const x = bag.x[i], pre = pres[i];
          for (let j = 0; j < H; j++) {
            if (pre[j] <= 0) continue;
            const d = dh[j] / N, o = j * D;
            gb1[j] += d;
            for (let q = 0; q < D; q++) gW1[o + q] += d * x[q];
          }
        }
      }
      t++;
      const b1c = 1 - 0.9 ** t, b2c = 1 - 0.999 ** t;
      params.forEach((p, a) => {
        const ga = g[a], ma = m[a], va = v[a];
        for (let i = 0; i < p.length; i++) {
          const gi = ga[i] / bags.length;
          ma[i] = 0.9 * ma[i] + 0.1 * gi; va[i] = 0.999 * va[i] + 0.001 * gi * gi;
          p[i] -= LR * (ma[i] / b1c) / (Math.sqrt(va[i] / b2c) + 1e-8);
        }
      });
      return loss / bags.length;
    };
    return { readout, step };
  }

  // Shares of test pictures named right (img), of shape cells named right (cells), of empty cells saying background (bg).
  function evaluate(net, bags) {
    let img = 0, cells = 0, fg = 0, bg = 0, nbg = 0;
    for (const bag of bags) {
      const { Z, z } = net.readout(bag);
      img += argmax(z) === bag.label;
      bag.items.forEach((it, i) => { if (it) { fg++; cells += argmax(Z[i]) === it.cls; } else { nbg++; bg += argmax(Z[i]) === BG; } });
    }
    return { img: img / bags.length, cells: cells / fg, bg: bg / nbg };
  }

  // Sizes a square canvas to its CSS width at the screen's pixel ratio and clears it; returns the context and the width.
  function prepareCanvas(canvas) {
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth;
    if (canvas.width !== Math.round(W * dpr)) canvas.width = canvas.height = Math.round(W * dpr);
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, W);
    return [ctx, W];
  }

  function mountLive(root) {
    const withBackground = root.dataset.liveMil === 'background';
    const play = root.querySelector('[data-part=play]');
    const progress = root.querySelector('[data-part=progress]');
    const epoch = root.querySelector('[data-part=epoch]');
    const modeButtons = [...root.querySelectorAll('[data-part=mode] button')];
    const modeHelps = [...root.querySelectorAll('[data-mode-help]')];
    const thumbs = [...root.querySelectorAll('[data-part=thumb]')];
    const tags = [...root.querySelectorAll('[data-part=tag]')];
    const shapesRight = root.querySelector('[data-part=shapes-right]');
    const secondRight = root.querySelector('[data-part=second-right]');
    const ceilingText = root.querySelector('[data-part=ceiling]');
    const chartBox = root.querySelector('[data-part=chart-box]');
    const chart = root.querySelector('[data-part=chart]');
    const test = root.querySelector('[data-part=test]');
    const imageList = root.querySelector('[data-part=image-list]');
    const cellTitle = root.querySelector('[data-part=cell-title]');
    const cellHint = root.querySelector('[data-part=cell-hint]');
    const cellList = root.querySelector('[data-part=cell-list]');
    const rowTemplate = root.querySelector('[data-part=score-row]');

    // mode: how pictures are labelled (plain without a background class); steps: training steps done; train, test:
    // the pictures; net: the model; history: test results four times per epoch; ceiling: the best image accuracy one
    // label allows; batch: the training batch the gallery shows; shown: the test picture shown; hover: its hovered cell.
    const perEpoch = NTRAIN / BATCH, total = EPOCHS * perEpoch;
    const state = { mode: withBackground ? 'empty' : 'plain', steps: 0, running: false, train: [], test: [], net: null, history: [], ceiling: 0, batch: [], shown: 0, hover: null };
    let rnd, raf = 0;

    function init() {
      rnd = seededRandom(20261126);
      state.train = Array.from({ length: NTRAIN }, () => makeBag(rnd, state.mode));
      const testRnd = seededRandom(4242);
      state.test = Array.from({ length: NTEST }, () => makeBag(testRnd)).map((b) => ({ ...b, x: addNoise(b, testRnd) }));
      state.net = makeModel(seededRandom(7), withBackground ? K + 1 : K);
      state.steps = 0;
      state.batch = state.train.slice(0, BATCH);
      state.history = [{ e: 0, ...evaluate(state.net, state.test) }];
      state.ceiling = state.test.reduce((s, b) => s + 1 / b.classes.length, 0) / state.test.length;
      render();
    }

    // trains for about 12 ms per frame, testing four times per epoch
    function tick() {
      if (!state.running) return;
      const t0 = performance.now();
      while (performance.now() - t0 < 12 && state.steps < total) {
        const offset = (state.steps % perEpoch) * BATCH;
        if (offset === 0) shuffle(state.train, rnd);
        state.net.step(state.train.slice(offset, offset + BATCH), rnd);
        state.steps++;
        if (state.steps % (perEpoch / 4) === 0) {
          state.history.push({ e: state.steps / perEpoch, ...evaluate(state.net, state.test) });
          state.batch = state.train.slice(offset, offset + BATCH);
          render();
        }
      }
      if (state.steps >= total) {
        state.running = false;
        render();
        return;
      }
      raf = requestAnimationFrame(tick);
    }

    function stop() {
      state.running = false;
      cancelAnimationFrame(raf);
    }

    function render() {
      renderTraining();
      renderPrediction();
    }

    function renderTraining() {
      play.textContent = state.running ? 'Pause' : state.steps >= total ? 'Train again' : state.steps ? 'Resume' : 'Train';
      play.classList.toggle('is-running', state.running);
      progress.style.width = `${100 * state.steps / total}%`;
      epoch.textContent = `epoch ${Math.floor(state.steps / perEpoch)}/${EPOCHS}`;
      modeButtons.forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.value === state.mode)));
      modeHelps.forEach((p) => { p.hidden = p.dataset.modeHelp !== state.mode; });

      // the gallery: pictures of the latest training batch with their one label
      thumbs.forEach((canvas, j) => {
        const bag = state.batch[j % state.batch.length];
        tags[j].textContent = NAMES[bag.label];
        canvas.setAttribute('aria-label', `A training picture labelled ${NAMES[bag.label]}`);
        const [ctx, W] = prepareCanvas(canvas), c = W / G, style = getComputedStyle(canvas);
        ctx.fillStyle = style.getPropertyValue('--lm-img-bg');
        ctx.fillRect(0, 0, W, W);
        ctx.fillStyle = style.getPropertyValue('--lm-img-ink');
        bag.items.forEach((it, i) => {
          if (!it) return;
          traceInstance(ctx, it, (i % G + 0.5) * c, (Math.floor(i / G) + 0.5) * c, c * 0.36);
          ctx.fill('evenodd');
        });
      });

      // the results, smoothed over the last few tests
      const smooth = [];
      for (const p of state.history) {
        const q = smooth.at(-1);
        smooth.push(q ? { e: p.e, cells: 0.6 * q.cells + 0.4 * p.cells, img: 0.6 * q.img + 0.4 * p.img, bg: 0.6 * q.bg + 0.4 * p.bg } : { ...p });
      }
      const last = smooth.at(-1), second = withBackground ? 'bg' : 'img';
      shapesRight.textContent = `${Math.round(100 * last.cells)}%`;
      secondRight.textContent = `${Math.round(100 * last[second])}%`;
      if (ceilingText) ceilingText.textContent = `${Math.round(100 * state.ceiling)}%`;

      // the chart: shape cells named right (filled line) and images or empty cells right, over the epochs
      const r = chartBox.getBoundingClientRect(), W = Math.max(200, Math.round(r.width)), Ht = Math.max(120, Math.round(r.height));
      const L = 34, R = 10, top = 10, bottom = 24;
      const x = (e) => (L + (W - L - R) * e / EPOCHS).toFixed(1), y = (v) => (top + (Ht - top - bottom) * (1 - v)).toFixed(1);
      const path = (key) => smooth.map((p, i) => `${i ? 'L' : 'M'}${x(p.e)},${y(p[key])}`).join('');
      const lineClass = withBackground ? 'lm-l-bg' : 'lm-l-img';
      chart.setAttribute('viewBox', `0 0 ${W} ${Ht}`);
      chart.innerHTML = `
        ${[0, 0.5, 1].map((v) => `<line class="lm-gridline" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>
          <text class="lm-axis" x="${L - 6}" y="${+y(v) + 3.5}" text-anchor="end">${100 * v}%</text>`).join('')}
        ${[0, 5, 10, 15, 20].map((e) => `<text class="lm-axis" x="${x(e)}" y="${Ht - 6}" text-anchor="middle">${e || 'epoch 0'}</text>`).join('')}
        ${withBackground ? '' : `<line class="lm-ceiling" x1="${L}" x2="${W - R}" y1="${y(state.ceiling)}" y2="${y(state.ceiling)}"/>
          <text class="lm-axis" x="${L + 6}" y="${y(state.ceiling) - 6}">best possible from one label</text>`}
        <path class="lm-area" d="${path('cells')}L${x(last.e)},${y(0)}L${x(0)},${y(0)}Z"/>
        <path class="lm-line ${lineClass}" d="${path(second)}"/>
        <path class="lm-line lm-l-cells" d="${path('cells')}"/>
        <circle class="lm-dot ${lineClass}" cx="${x(last.e)}" cy="${y(last[second])}" r="3"/>
        <circle class="lm-dot lm-l-cells" cx="${x(last.e)}" cy="${y(last.cells)}" r="3"/>`;
    }

    // The test picture as a readout: every cell names the class its own scores rank first. A shape cell is teal when
    // that is its shape and red when not, stronger when surer; an empty cell is grey, or, with a background class,
    // teal when it says background.
    function renderPrediction() {
      const bag = state.test[state.shown], ro = state.net.readout(bag), hover = state.hover;
      const [ctx, W] = prepareCanvas(test), c = W / G, gap = Math.max(2, W / 160), style = getComputedStyle(test);
      const ink = style.getPropertyValue('--lm-img-ink'), muted = style.getPropertyValue('--lm-img-muted'), bg = style.getPropertyValue('--lm-img-bg');
      ctx.textAlign = 'center';
      for (let i = 0; i < N; i++) {
        const x = (i % G) * c, y = Math.floor(i / G) * c, it = bag.items[i];
        const p = softmax(ro.Z[i]), k = argmax(p), sure = Math.max(0, (p[k] - 1 / p.length) / (1 - 1 / p.length));
        ctx.beginPath();
        ctx.rect(x + gap / 2, y + gap / 2, c - gap, c - gap);
        ctx.fillStyle = bg;
        ctx.fill();
        if (it || withBackground) {
          ctx.fillStyle = k === (it ? it.cls : BG) ? RIGHT : WRONG;
          ctx.globalAlpha = it ? 0.18 + 0.55 * sure : 0.12 + 0.45 * sure;
          ctx.fill();
        }
        ctx.globalAlpha = 1;
        ctx.fillStyle = ink;
        if (it) {
          traceInstance(ctx, it, x + c / 2, y + c * 0.43, c * 0.27);
          ctx.fill('evenodd');
          ctx.font = `600 ${Math.round(c * 0.15)}px ${style.fontFamily}`;
          ctx.fillText(NAMES[k], x + c / 2, y + c * 0.88);
        } else if (withBackground) {
          ctx.font = `500 ${Math.round(c * 0.13)}px ${style.fontFamily}`;
          ctx.fillText(NAMES[k], x + c / 2, y + c * 0.56);
        } else {
          ctx.fillStyle = muted;
          ctx.globalAlpha = 0.7;
          ctx.font = `500 ${Math.round(c * 0.14)}px ${style.fontFamily}`;
          ctx.fillText(NAMES[k], x + c / 2, y + c * 0.56);
          ctx.globalAlpha = 1;
        }
      }
      if (hover != null) {
        const x = (hover % G) * c, y = Math.floor(hover / G) * c, lw = 2.5;
        ctx.strokeStyle = ink;
        ctx.lineWidth = lw;
        ctx.strokeRect(x + gap / 2 + lw / 2, y + gap / 2 + lw / 2, c - gap - lw, c - gap - lw);
      }

      const present = (k) => bag.classes.includes(k) || (withBackground && k === BG);
      fillList(imageList, ro.z, present);
      cellHint.hidden = hover != null;
      cellList.hidden = hover == null;
      if (hover == null) {
        cellTitle.textContent = 'A cell';
      } else {
        const it = bag.items[hover], truth = it ? it.cls : withBackground ? BG : null;
        cellTitle.textContent = `Cell at (${hover % G + 1}, ${Math.floor(hover / G) + 1})`;
        fillList(cellList, ro.Z[hover], (k) => k === truth);
      }
    }

    // Fills a score list with the six highest scores; the bars of right classes are teal, the rest grey and dimmed.
    function fillList(list, scores, right) {
      const top6 = Array.from(scores, (v, k) => [k, v]).sort((a, b) => b[1] - a[1]).slice(0, 6);
      const max = Math.max(1e-9, ...top6.map(([, v]) => v));
      list.replaceChildren(...top6.map(([k, v]) => {
        const li = rowTemplate.content.firstElementChild.cloneNode(true), fill = li.querySelector('[data-part=fill]');
        li.firstElementChild.classList.toggle('is-dim', !right(k));
        li.querySelector('[data-part=name]').textContent = NAMES[k];
        li.querySelector('[data-part=value]').textContent = v.toFixed(2).replace('-', '−');
        fill.style.width = `${Math.max(0, v / max * 100)}%`;
        fill.style.background = right(k) ? RIGHT : 'var(--lm-grey)';
        return li;
      }));
    }

    function cellAt(e) {
      const r = test.getBoundingClientRect(), c = r.width / G;
      const col = Math.floor((e.clientX - r.left) / c), row = Math.floor((e.clientY - r.top) / c);
      return col >= 0 && col < G && row >= 0 && row < G ? row * G + col : null;
    }

    play.addEventListener('click', () => {
      if (state.running) stop();
      else {
        if (state.steps >= total) init();
        state.running = true;
        tick();
      }
      render();
    });
    root.querySelector('[data-part=reset]').addEventListener('click', () => {
      stop();
      init();
    });
    root.querySelector('[data-part=another]').addEventListener('click', () => {
      state.shown = (state.shown + 1) % state.test.length;
      state.hover = null;
      renderPrediction();
    });
    modeButtons.forEach((b) => b.addEventListener('click', () => {
      stop();
      state.mode = b.dataset.value;
      init();
    }));
    test.addEventListener('pointermove', (e) => {
      if (e.pointerType !== 'mouse') return;
      const i = cellAt(e);
      if (i === state.hover) return;
      state.hover = i;
      renderPrediction();
    });
    test.addEventListener('pointerleave', (e) => {
      if (e.pointerType !== 'mouse' || state.hover == null) return;
      state.hover = null;
      renderPrediction();
    });
    test.addEventListener('pointerdown', (e) => {
      if (e.pointerType === 'mouse') return;
      const i = cellAt(e);
      state.hover = i === state.hover ? null : i;
      renderPrediction();
    });
    new ResizeObserver(renderTraining).observe(chartBox);
    new ResizeObserver(renderPrediction).observe(test);
    // the canvases take their colours from the theme
    new MutationObserver(render).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    init();
  }

  document.querySelectorAll('figure[data-live-mil]').forEach(mountLive);
})();
