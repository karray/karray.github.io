/* Dense-readout and pipeline figures of the MIL post. The includes (_includes/posts/gap-mil-readout.html and
   gap-mil-pipeline.html) write every element of a figure; this script loads the precomputed readouts, colours the cells,
   fills the score lists and reacts to the controls. It finds elements by their data-part attribute. No model runs in
   the browser.

   A readout file (assets/data/gap-mil/<model>/<item>.json, written by gap_mil_revision/scripts/blog_readouts.py) holds
   the grid size, the class names and one or more steps: one per attack step or per network block. A step has the
   class ids it keeps (ids), their scores in every cell (Z, one row per class), each cell's top five as [class, score]
   pairs (top) and the image scores (logit; when left out, the mean of Z). Attack and block files also name the class
   the edit aims at (target); attack files name the class the image starts as (start). Cell i sits in column
   i % grid and row floor(i / grid). */
(() => {
  'use strict';

  const PALETTE = ['#4e79a7', '#f28e2b', '#59a14f', '#b07aa1', '#edc948', '#76b7b2', '#ff9da7', '#9c755f', '#bab0ac'];
  const OTHER_COLOUR = '#8c8c8c', TARGET_COLOUR = '#e15759';
  const SEISMIC = [[0, 0, 77], [0, 0, 255], [255, 255, 255], [255, 0, 0], [128, 0, 0]];
  const calm = window.matchMedia('(prefers-reduced-motion: reduce)');

  // The colour of x in [-1, 1] on a diverging map: dark blue, blue, white, red, dark red.
  function seismic(x) {
    const t = (Math.max(-1, Math.min(1, x)) + 1) / 2 * (SEISMIC.length - 1);
    const i = Math.min(SEISMIC.length - 2, Math.floor(t)), f = t - i;
    const rgb = SEISMIC[i].map((a, k) => Math.round(a + (SEISMIC[i + 1][k] - a) * f));
    return `rgb(${rgb.join(',')})`;
  }

  // Fetches a readout file once. Every step gets three lookups: k (class id to its row in Z and logit), top1 (each
  // cell's first class) and order (the class ids by image score, highest first).
  const files = new Map();
  function loadReadout(url) {
    if (!files.has(url)) {
      files.set(url, fetch(url).then((r) => {
        if (!r.ok) throw new Error(`${r.status} ${url}`);
        return r.json();
      }).then((d) => {
        for (const s of d.steps) {
          s.logit ??= s.Z.map((row) => row.reduce((a, b) => a + b, 0) / row.length);
          s.k = new Map(s.ids.map((c, k) => [c, k]));
          s.top1 = s.top.map((cell) => cell[0][0]);
          s.order = [...s.ids].sort((a, b) => s.logit[s.k.get(b)] - s.logit[s.k.get(a)]);
        }
        return d;
      }));
    }
    return files.get(url);
  }

  // One colour per class across the given files: the target red, then the palette in order of how many cells a class
  // wins, then grey.
  function classColours(ds) {
    const wins = new Map();
    for (const d of ds) for (const s of d.steps) for (const c of s.top1) wins.set(c, (wins.get(c) || 0) + 1);
    const colours = new Map();
    if (ds[0].target != null) colours.set(ds[0].target, TARGET_COLOUR);
    let p = 0;
    for (const [c] of [...wins].sort((a, b) => b[1] - a[1])) {
      if (!colours.has(c)) colours.set(c, PALETTE[p++] ?? OTHER_COLOUR);
    }
    return colours;
  }

  // Readout, pair and attack figures: one image (or a before and an after image) as a grid of cells, each showing the
  // class it ranks first, with an image card and a cells card beside it. Picking a class in a list shows its score
  // in every cell. Pair and attack files with several steps get a strip of small grids to move through them.
  function mountReadout(root) {
    const kind = root.dataset.gm;
    const app = root.querySelector('[data-part=app]');
    const stages = [...root.querySelectorAll('[data-part=stage]')];
    const imageTitles = [...root.querySelectorAll('[data-part=image-title]')];
    const imageLists = [...root.querySelectorAll('[data-part=image-list]')];
    const cellsTitles = [...root.querySelectorAll('[data-part=cells-title]')];
    const cellsLists = [...root.querySelectorAll('[data-part=cells-list]')];
    const clear = root.querySelector('[data-part=clear]');
    const strip = root.querySelector('[data-part=strip]');
    const film = root.querySelector('[data-part=film]');
    const gel = root.querySelector('[data-part=gel]');
    const filmNote = root.querySelector('[data-part=film-note]');
    const opacity = root.querySelector('[data-part=opacity]');
    const opacityValue = root.querySelector('[data-part=opacity-value]');
    const model = root.querySelector('[data-part=model]');
    const tabs = [...root.querySelectorAll('[role=tablist] [role=tab]')];
    const rowTemplate = root.querySelector('[data-part=score-row]');
    const cellTemplate = root.querySelector('[data-part=cell]');

    // data: the loaded files (two for a pair); colours: class colours shared by them; key: the class every image card
    // lists; cells: the cell elements of each stage; minis: the small grids of the strip; t: the step shown; cls: the
    // class whose scores the cells show (null: each cell's top class); hover: the hovered cell (-1: none); picked: the
    // cells picked in a readout figure.
    const state = { item: null, data: [], colours: new Map(), key: null, cells: [], minis: [], t: 0, cls: null, hover: -1, picked: new Set() };

    function render() {
      const { data, t, cls } = state;
      const T = data[0].steps.length - 1;
      const look = state.hover >= 0 ? [state.hover] : [...state.picked];
      // the scores of a picked class share one colour scale over all files and steps, so they compare
      let max = 1e-9;
      if (cls != null) {
        for (const d of data) for (const s of d.steps) if (s.k.has(cls)) for (const v of s.Z[s.k.get(cls)]) max = Math.max(max, Math.abs(v));
      }
      data.forEach((d, j) => {
        const s = d.steps[t];
        const scores = cls != null && s.k.has(cls) ? s.Z[s.k.get(cls)] : null;
        state.cells[j].forEach((cell, i) => {
          const c = s.top1[i];
          if (scores) {
            cell.style.setProperty('--c', seismic(scores[i] / max));
            cell.firstElementChild.textContent = scores[i].toFixed(1).replace('-', '−');
            cell.title = scores[i].toFixed(2).replace('-', '−');
          } else {
            cell.style.setProperty('--c', state.colours.get(c) ?? OTHER_COLOUR);
            cell.firstElementChild.textContent = d.names[c];
            cell.title = `${d.names[c]} ${s.top[i][0][1].toFixed(1)}`;
          }
          cell.classList.toggle('is-hover', i === state.hover);
          cell.classList.toggle('is-picked', state.picked.has(i));
        });

        if (imageLists[j]) {
          const classes = s.order.slice(0, kind === 'pair' ? 3 : 9);
          for (const c of [d.start, state.key]) if (c != null && !classes.includes(c) && s.k.has(c)) classes.push(c);
          imageTitles[j].textContent = kind === 'attack' ? `Image, step ${t}` : 'Image';
          fillList(imageLists[j], classes.map((c) => ({ c, v: s.logit[s.k.get(c)] })), d, s, 2);
        }

        // the cells card: the classes of the hovered or picked cells, each at its best score, or else how many cells
        // each class wins
        let title, rows;
        if (look.length) {
          const best = new Map();
          for (const i of look) for (const [c, v] of s.top[i]) best.set(c, Math.max(best.get(c) ?? -Infinity, v));
          rows = [...best].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([c, v]) => ({ c, v }));
          title = look.length > 1 ? `${look.length} cells` : `Cell at (${look[0] % d.grid + 1}, ${Math.floor(look[0] / d.grid) + 1})`;
        } else {
          const wins = new Map();
          for (const c of s.top1) wins.set(c, (wins.get(c) || 0) + 1);
          rows = [...wins].sort((a, b) => b[1] - a[1]).map(([c, n]) => ({ c, v: n, n }));
          title = 'Cells';
        }
        if (kind === 'pair' && T > 0) title += `, ${data[0].labels[t]}`;
        cellsTitles[j].textContent = title;
        fillList(cellsLists[j], rows, d, s, 1);
      });

      if (clear) clear.hidden = state.picked.size === 0;
      if (T > 0) {
        state.minis.forEach((mini, k) => mini.classList.toggle('is-on', k === t));
        film.setAttribute('aria-valuenow', t);
        film.setAttribute('aria-valuetext', kind === 'attack' ? `Step ${t} of ${T}` : data[0].labels[t]);
        requestAnimationFrame(moveGel);
      }
    }

    // Fills a score list, one row per {c, v, n}: the class name, its score v with the given digits (or ×n, a number
    // of cells) and a bar as long as |v| over the longest. A row picks its class; classes the step lacks are disabled.
    function fillList(list, rows, d, s, digits) {
      const max = Math.max(1e-9, ...rows.map((r) => Math.abs(r.v)));
      list.replaceChildren(...rows.map((r) => {
        const li = rowTemplate.content.firstElementChild.cloneNode(true);
        const row = li.firstElementChild, fill = li.querySelector('[data-part=fill]');
        li.querySelector('[data-part=name]').textContent = d.names[r.c] ?? r.c;
        li.querySelector('[data-part=value]').textContent = r.n != null ? `×${r.n}` : r.v.toFixed(digits).replace('-', '−');
        fill.style.width = `${Math.abs(r.v) / max * 100}%`;
        fill.style.background = state.colours.get(r.c) ?? OTHER_COLOUR;
        fill.classList.toggle('is-neg', r.v < 0);
        row.classList.toggle('is-on', r.c === state.cls);
        row.setAttribute('aria-pressed', String(r.c === state.cls));
        row.disabled = !s.k.has(r.c);
        row.addEventListener('click', () => pick(r.c));
        return li;
      }));
    }

    function pick(c) {
      state.cls = state.cls === c ? null : c;
      if (kind === 'readout') {
        state.picked.clear();
        state.hover = -1;
      }
      render();
    }

    // A readout keeps showing a picked class while the pointer moves over the cells; the other figures follow it.
    function hoverCell(i) {
      if (kind === 'readout' && state.cls != null) return;
      if (state.hover === i) return;
      state.hover = i;
      render();
    }

    function toggleCell(i) {
      state.hover = -1;
      state.cls = null;
      if (state.picked.has(i)) state.picked.delete(i);
      else state.picked.add(i);
      render();
    }

    async function show() {
      app.hidden = false;
      root.querySelector('[data-part=error]').hidden = true;
      app.classList.add('is-loading');
      try {
        const names = state.item.split('|');
        const modelKey = model ? model.value : root.dataset.model;
        const data = await Promise.all(names.map((name) => loadReadout(`${root.dataset.base}${modelKey}/${name}.json`)));
        const first = data[0], T = first.steps.length - 1;
        const flipAt = first.steps.findIndex((s) => s.order[0] === first.target);
        Object.assign(state, {
          data,
          colours: classColours(data),
          key: first.target ?? first.steps[T].order[0],
          t: kind === 'attack' && flipAt >= 0 ? flipAt : T,
          cls: null,
          hover: -1,
        });
        state.picked.clear();

        state.cells = data.map((d, j) => {
          stages[j].querySelector('[data-part=image]').src = d.image;
          stages[j].classList.toggle('is-fine', d.grid > 10);
          const grid = stages[j].querySelector('[data-part=grid]');
          grid.style.setProperty('--gm-n', d.grid);
          const cells = Array.from({ length: d.grid * d.grid }, (_, i) => {
            const cell = cellTemplate.content.firstElementChild.cloneNode(true);
            cell.addEventListener('pointerenter', (e) => { if (e.pointerType === 'mouse') hoverCell(i); });
            if (kind === 'readout') {
              cell.setAttribute('aria-label', `cell (${i % d.grid + 1}, ${Math.floor(i / d.grid) + 1})`);
              cell.addEventListener('click', () => toggleCell(i));
            } else {
              cell.addEventListener('pointerdown', (e) => { if (e.pointerType !== 'mouse') hoverCell(i); });
            }
            return cell;
          });
          grid.replaceChildren(...cells);
          return cells;
        });

        // the strip: one small grid per step (two side by side for a pair), red where a cell votes the target
        state.minis = [];
        if (strip) {
          strip.hidden = T === 0;
          app.classList.toggle('has-film', T > 0);
        }
        if (T > 0) {
          state.minis = first.steps.map((_, t) => {
            const grids = data.map((d) => {
              const grid = document.createElement('span');
              grid.className = 'gm-mini-grid';
              grid.style.setProperty('--gm-n', d.grid);
              for (const c of d.steps[t].top1) {
                const dot = document.createElement('i');
                if (c === d.target) dot.style.background = TARGET_COLOUR;
                else if (c === d.start) dot.style.background = state.colours.get(c);
                grid.append(dot);
              }
              return grid;
            });
            const label = document.createElement('small');
            if (kind === 'attack') label.textContent = t === 0 || t === T || t === flipAt ? t : '';
            else label.textContent = first.labels[t].replace(/stage (\d+), block (\d+)/, '$1.$2').replace(/^block /, '');
            const mini = document.createElement('span');
            mini.className = 'gm-mini';
            mini.append(...(grids.length === 2 ? [grids[0], label, grids[1]] : [grids[0], label]));
            return mini;
          });
          film.replaceChildren(gel, ...state.minis);
          film.setAttribute('aria-valuemax', T);
          filmNote.textContent = `Red cells vote ${first.names[first.target]}.`;
          placed = false;
        }
        render();
      } catch (err) {
        app.hidden = true;
        root.querySelector('[data-part=error]').hidden = false;
        console.error(err);
      } finally {
        app.classList.remove('is-loading');
      }
    }

    // The gel: a frame around the current step's grid in the strip. It follows the step like a spring, and while the
    // strip is dragged it reaches two grids wide towards the pointer. edge.L and edge.R are its sides, each with a
    // position x and a speed v.
    const edge = { L: { x: 0, v: 0 }, R: { x: 0, v: 0 } };
    let frame = 0, placed = false, dragging = false, pointer = null;

    // where the two sides should go, and which side the pointer holds (null when not dragging)
    function gelTargets() {
      const minis = state.minis, w = minis[0].offsetWidth;
      const l = minis[state.t].offsetLeft, r = l + w;
      if (pointer == null) return [l, r, null];
      const p = Math.max(minis[0].offsetLeft + w / 2, Math.min(minis.at(-1).offsetLeft + w / 2, pointer));
      if (p >= (l + r) / 2) return [Math.max(l, p + w / 2 - 2 * w), p + w / 2, 'R'];
      return [p - w / 2, Math.min(r, p - w / 2 + 2 * w), 'L'];
    }

    function drawGel() {
      const w = state.minis[0].offsetWidth, length = edge.R.x - edge.L.x;
      const stretch = Math.max(0, Math.min(1, (length - w) / w));
      gel.style.transform = `translateX(${edge.L.x}px) scaleY(${1 - 0.12 * stretch})`;
      gel.style.width = `${length}px`;
    }

    function stepGel() {
      const [targetL, targetR, held] = gelTargets();
      const moving = (edge.R.x + edge.L.x) / 2 < (targetL + targetR) / 2 ? 'R' : 'L';
      const minX = state.minis[0].offsetLeft, maxX = state.minis.at(-1).offsetLeft + state.minis[0].offsetWidth;
      let busy = false;
      for (const [side, target] of [['L', targetL], ['R', targetR]]) {
        const e = edge[side];
        if (side === held) {
          e.x = target;
          e.v = 0;
          continue;
        }
        e.v = (e.v + (target - e.x) * (side === moving ? 0.3 : 0.17)) * 0.62;
        e.x = Math.max(minX, Math.min(maxX, e.x + e.v));
        if (Math.abs(target - e.x) > 0.3 || Math.abs(e.v) > 0.3) busy = true;
        else {
          e.x = target;
          e.v = 0;
        }
      }
      drawGel();
      frame = busy || dragging ? requestAnimationFrame(stepGel) : 0;
    }

    function moveGel() {
      if (!state.minis.length) return;
      if (!placed || calm.matches) {
        [edge.L.x, edge.R.x] = gelTargets();
        edge.L.v = edge.R.v = 0;
        placed = true;
        drawGel();
      } else if (!frame) {
        frame = requestAnimationFrame(stepGel);
      }
    }

    function followPointer(e) {
      pointer = e.clientX - film.getBoundingClientRect().left;
      let nearest = 0;
      state.minis.forEach((mini, t) => {
        const near = state.minis[nearest];
        if (Math.abs(mini.offsetLeft + mini.offsetWidth / 2 - pointer) < Math.abs(near.offsetLeft + near.offsetWidth / 2 - pointer)) nearest = t;
      });
      if (nearest !== state.t) {
        state.t = nearest;
        render();
      }
      moveGel();
    }

    if (film) {
      film.addEventListener('pointerdown', (e) => {
        dragging = true;
        film.setPointerCapture(e.pointerId);
        followPointer(e);
      });
      film.addEventListener('pointermove', (e) => { if (dragging) followPointer(e); });
      for (const type of ['pointerup', 'pointercancel']) {
        film.addEventListener(type, () => {
          if (!dragging) return;
          dragging = false;
          pointer = null;
          moveGel();
        });
      }
      film.addEventListener('keydown', (e) => {
        const T = state.minis.length - 1;
        const next = { ArrowLeft: state.t - 1, ArrowDown: state.t - 1, ArrowRight: state.t + 1, ArrowUp: state.t + 1, Home: 0, End: T }[e.key];
        if (next == null) return;
        e.preventDefault();
        const t = Math.max(0, Math.min(T, next));
        if (t === state.t) return;
        state.t = t;
        render();
      });
      new ResizeObserver(() => {
        placed = false;
        moveGel();
      }).observe(film);
    }

    stages.forEach((stage) => stage.addEventListener('pointerleave', (e) => { if (e.pointerType === 'mouse') hoverCell(-1); }));
    if (clear) clear.addEventListener('click', () => {
      state.picked.clear();
      render();
    });
    opacity.addEventListener('input', () => {
      opacityValue.value = `${opacity.value}%`;
      root.style.setProperty('--gm-alpha', opacity.value / 100);
    });
    if (model) model.addEventListener('change', show);
    // the image dock (figure-gallery.js) marks the chosen image with aria-selected
    if (tabs.length) {
      new MutationObserver(() => {
        const tab = tabs.find((t) => t.getAttribute('aria-selected') === 'true');
        if (!tab || tab.dataset.item === state.item) return;
        state.item = tab.dataset.item;
        show();
      }).observe(root.querySelector('[role=tablist]'), { attributes: true, subtree: true, attributeFilter: ['aria-selected'] });
    }
    state.item = root.dataset.item;
    show();
  }

  // The pipeline figure: colours the feature maps, the pooled vector and the output layers from the data, and animates
  // the switch that bypasses GAP. Elements marked data-flip glide from their old place to their new one (FLIP).
  function mountPipeline(root) {
    const pipe = root.querySelector('[data-part=pipe]');
    const toggle = root.querySelector('[data-part=bypass]');
    const flips = [...pipe.querySelectorAll('[data-flip]')];
    const file = `${root.dataset.base}${root.dataset.model}/${root.dataset.item}`;

    Promise.all([
      loadReadout(`${file}.json`),
      fetch(`${file}_channels.json`).then((r) => {
        if (!r.ok) throw new Error(`${r.status} ${file}_channels.json`);
        return r.json();
      }),
    ]).then(([d, channels]) => {
      const s = d.steps[0];
      // the image's top class takes the first palette colour, swapping with the class that had it
      const front = s.order[0];
      const colours = classColours([d]);
      const old = colours.get(front);
      for (const [c, colour] of colours) if (colour === PALETTE[0]) colours.set(c, old);
      colours.set(front, PALETTE[0]);

      // six feature maps and their means; --v is a value over its map's maximum, which the stylesheet turns into a colour
      const pooled = root.querySelectorAll('[data-part=pooled]');
      root.querySelectorAll('[data-part=slice]').forEach((slice, j) => {
        const map = channels.maps[j], max = Math.max(1e-9, ...map);
        [...slice.children].forEach((cell, i) => cell.style.setProperty('--v', map[i] / max));
        pooled[j].style.setProperty('--v', map.reduce((a, b) => a + b, 0) / map.length / max);
      });

      // the output: in front each cell's top class, growing out from the centre cell; behind it the score maps of the
      // image's top four classes
      root.querySelectorAll('[data-part=layer]').forEach((layer, l) => {
        const cells = [...layer.querySelector('[data-part=layer-cells]').children];
        const tile = layer.querySelector('[data-part=layer-tile]');
        if (l === 0) {
          cells.forEach((cell, i) => {
            const distance = Math.hypot(i % 7 - 3, Math.floor(i / 7) - 3);
            cell.style.setProperty('--c', colours.get(s.top1[i]) ?? OTHER_COLOUR);
            cell.style.setProperty('--din', `${i === 24 ? 0 : 330 + distance * 55}ms`);
            cell.style.setProperty('--dout', `${i === 24 ? 330 : (4.3 - distance) * 55}ms`);
          });
          tile.style.setProperty('--c', PALETTE[0]);
        } else {
          const c = s.order[l - 1], z = s.Z[s.k.get(c)], max = Math.max(1e-9, ...z);
          cells.forEach((cell, i) => cell.style.setProperty('--v', z[i] / max));
          tile.style.setProperty('--v', s.logit[s.k.get(c)] / max);
        }
      });
      root.querySelectorAll('[data-part=name]').forEach((name, i) => { name.textContent = d.names[s.top1[i]]; });
      root.querySelector('[data-part=answer]').textContent = d.names[front];
      root.querySelector('[data-part=answer-value]').textContent = s.logit[s.k.get(front)].toFixed(2).replace('-', '−');
    }).catch((err) => {
      root.querySelector('[data-part=error]').hidden = false;
      console.error(err);
    });

    let bypass = false, animations = [];
    toggle.addEventListener('click', () => {
      animations.forEach((a) => a.finish());
      const before = flips.map((el) => el.getBoundingClientRect());
      bypass = !bypass;
      // what disappears keeps its width while it shrinks, so it does not squeeze its content
      flips.forEach((el, k) => { if (el.hasAttribute('data-skip')) el.style.width = bypass ? `${before[k].width}px` : ''; });
      toggle.setAttribute('aria-checked', String(bypass));
      pipe.classList.toggle('is-bypass', bypass);
      if (calm.matches) return;
      animations = [];
      flips.forEach((el, k) => {
        const f = before[k], l = el.getBoundingClientRect();
        if (!l.width || !l.height) return;
        const dx = f.left + f.width / 2 - l.left - l.width / 2, dy = f.top + f.height / 2 - l.top - l.height / 2;
        const how = el.dataset.flip;
        const scale = how === 'stretch' ? `${f.width / l.width}, 1` : how === 'move' ? '1' : `${f.height / l.height}`;
        const from = { transform: `translate(${dx}px, ${dy}px) scale(${scale})` }, to = { transform: 'none' };
        if (el.hasAttribute('data-skip')) {
          const small = how === 'stretch' ? '.3, 1' : '.3';
          if (bypass) {
            from.opacity = 1;
            to.transform = `scale(${small})`;
            to.opacity = 0;
          } else {
            from.transform = `translate(${dx}px, ${dy}px) scale(${small})`;
            from.opacity = 0;
            to.opacity = 1;
          }
        }
        animations.push(el.animate([from, to], { duration: 600, easing: 'cubic-bezier(.4, 0, .2, 1)' }));
      });
    });
  }

  document.querySelectorAll('figure[data-gm]').forEach((root) => {
    if (root.dataset.gm === 'pipeline') mountPipeline(root);
    else mountReadout(root);
  });
})();
