/*
 * Ilustrasi interaktif Belajar LLM.
 *
 * Satu ilustrasi = satu elemen <div class="viz" data-viz="NAMA"></div> di halaman Markdown.
 * Teks ilustrasi diambil dari bahasa halaman (<html lang="id|en">), jadi halaman ID dan EN
 * memakai elemen yang sama. Angka yang bukan hasil lab ditandai "contoh" di keterangannya.
 * Kalau pembaca memilih "kurangi gerakan" di sistemnya, ilustrasi tidak berjalan sendiri.
 */
(() => {
  "use strict";

  const SVGNS = "http://www.w3.org/2000/svg";
  const lang = () => ((document.documentElement.lang || "id").toLowerCase().startsWith("en") ? "en" : "id");
  const reduceMotion = () => window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- helpers ----------
  function node(tag, attrs = {}, kids = [], svg = false) {
    const n = svg ? document.createElementNS(SVGNS, tag) : document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (v === undefined || v === null || v === false) continue;
      n.setAttribute(k, v === true ? "" : String(v));
    }
    for (const kid of [].concat(kids)) {
      if (kid === undefined || kid === null || kid === false) continue;
      n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
    }
    return n;
  }
  const h = (tag, attrs, kids) => node(tag, attrs, kids, false);
  const s = (tag, attrs, kids) => node(tag, attrs, kids, true);

  function fmt(x, digits = 2) {
    return Number(x).toLocaleString(lang() === "en" ? "en-US" : "id-ID",
      { minimumFractionDigits: digits, maximumFractionDigits: digits });
  }
  const pct = (x, digits = 0) => fmt(100 * x, digits) + "%";
  function softmax(a) {
    const m = Math.max(...a);
    const e = a.map((v) => Math.exp(v - m));
    const z = e.reduce((p, c) => p + c, 0);
    return e.map((v) => v / z);
  }
  const clear = (n) => { while (n.firstChild) n.removeChild(n.firstChild); };

  // Narrow cards (phones) get their own, taller layout so labels stay readable instead of
  // shrinking a 760-wide drawing to 40%. boot() re-renders a card when it crosses this width.
  const NARROW = 560;
  const isNarrow = (root) => root.clientWidth > 0 && root.clientWidth < NARROW;
  // Timers and observers of a card, stopped before the card is rendered again.
  const onCleanup = (root, fn) => { (root._vizCleanup = root._vizCleanup || []).push(fn); };

  const COMMON = {
    id: { play: "Putar", pause: "Jeda", step: "Langkah", reset: "Ulang" },
    en: { play: "Play", pause: "Pause", step: "Step", reset: "Reset" },
  };

  // Card skeleton: title, stage (svg goes here), controls, live info line, caption.
  function frame(root, title, caption) {
    clear(root);
    root.setAttribute("role", "figure");
    root.setAttribute("aria-label", title);
    const stage = h("div", { class: "viz__stage" });
    const controls = h("div", { class: "viz__controls" });
    const info = h("div", { class: "viz__info", "aria-live": "polite" });
    root.append(h("div", { class: "viz__title" }, title), stage, controls, info,
      h("div", { class: "viz__caption" }, caption));
    return { stage, controls, info };
  }

  function button(label, onClick, cls = "") {
    const b = h("button", { type: "button", class: "viz__btn " + cls }, label);
    b.addEventListener("click", onClick);
    return b;
  }

  // A row of mutually exclusive buttons. options: [[value, label], ...]
  function choice(options, value, onChange) {
    const wrap = h("div", { class: "viz__group", role: "group" });
    const btns = options.map(([v, label]) => {
      const b = button(label, () => { set(v); onChange(v); });
      b.dataset.value = v;
      return b;
    });
    function set(v) { btns.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === String(v)))); }
    wrap.append(...btns);
    set(value);
    return wrap;
  }

  function slider(label, min, max, step, value, onInput, show = (v) => v) {
    const out = h("output", {}, show(value));
    const input = h("input", { type: "range", min, max, step, value, "aria-label": label });
    input.addEventListener("input", () => { out.textContent = show(Number(input.value)); onInput(Number(input.value)); });
    return { el: h("label", { class: "viz__slider" }, [h("span", {}, label), input, out]), input, out };
  }

  // Play / pause / step / reset around a step() that returns false when finished.
  function player(root, controls, { step, reset, interval = 900, loop = true }) {
    const t = COMMON[lang()];
    let timer = null;
    let userPaused = false;
    const playBtn = button(t.play, () => { userPaused = !!timer; timer ? stop() : start(); }, "viz__btn--primary");
    function tick() {
      if (step() === false) {
        if (loop) { reset(); } else { stop(); }
      }
    }
    function start() {
      if (timer) return;
      timer = window.setInterval(tick, interval);
      playBtn.textContent = t.pause;
    }
    function stop() {
      if (timer) window.clearInterval(timer);
      timer = null;
      playBtn.textContent = t.play;
    }
    controls.append(playBtn,
      button(t.step, () => { stop(); userPaused = true; if (step() === false) reset(); }),
      button(t.reset, () => { stop(); userPaused = true; reset(); }));
    if (!reduceMotion() && "IntersectionObserver" in window) {
      const io = new IntersectionObserver((entries) => {
        for (const e of entries) {
          if (e.isIntersecting && !userPaused) start();
          if (!e.isIntersecting) stop();
        }
      }, { threshold: 0.35 });
      io.observe(root);
      onCleanup(root, () => io.disconnect());
    }
    onCleanup(root, stop);
    return { start, stop };
  }

  function svgBox(w, hgt, label, narrow = false) {
    return s("svg", { viewBox: `0 0 ${w} ${hgt}`, class: "viz__svg" + (narrow ? " is-narrow" : ""), role: "img", "aria-label": label });
  }

  const VIZ = {};
  let uid = 0;

  // ---------- 1. attention: bobot self-attention + skala skor ----------
  VIZ.attention = (root) => {
    const T = {
      id: {
        title: "Self-attention: token mana yang dilihat?",
        caption: "Klik sebuah token, atau biarkan berjalan. Garis menunjukkan bobot attention dari token itu (query) ke token lain (key): makin tebal, makin besar. Geser skala skor: skor besar membuat softmax tajam sampai hampir hanya satu token yang dilihat. Skor di sini contoh buatan, bukan dari model.",
        tokens: ["Budi", "membeli", "buku", "baru", "karena", "ia", "suka", "membaca"],
        links: [[1, 0, 1.6], [2, 1, 1.8], [3, 2, 2.6], [4, 1, 1.2], [5, 0, 3.2], [5, 4, 1.0], [6, 5, 2.0], [6, 2, 1.0], [7, 2, 2.5], [7, 6, 1.5]],
        scale: "skala skor", causal: "causal (hanya ke kiri)", both: "dua arah",
        info: (q, w, k) => `query "${q}": bobot terbesar ${pct(w)} ke "${k}"`,
      },
      en: {
        title: "Self-attention: which tokens does a token look at?",
        caption: "Click a token, or let it run. Lines show the attention weight from that token (query) to other tokens (keys): thicker means larger. Move the score scale: large scores make softmax sharp until almost only one token is seen. The scores here are made up for illustration, not taken from a model.",
        tokens: ["Budi", "bought", "a", "new", "book", "because", "he", "likes"],
        links: [[1, 0, 1.6], [3, 2, 1.4], [4, 3, 2.6], [4, 1, 1.8], [5, 1, 1.2], [6, 0, 3.2], [6, 5, 1.0], [7, 6, 2.0], [7, 4, 1.0], [2, 1, 1.0]],
        scale: "score scale", causal: "causal (left only)", both: "both directions",
        info: (q, w, k) => `query "${q}": largest weight ${pct(w)} to "${k}"`,
      },
    }[lang()];
    const n = T.tokens.length;
    const score = Array.from({ length: n }, (_, q) => Array.from({ length: n }, (_, k) => (q === k ? 1.0 : 0.3)));
    for (const [q, k, v] of T.links) score[q][k] += v;
    let query = n - 3, scale = 1, causal = true;

    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    // Wide: tokens in one row, arcs above, bars below. Narrow: tokens in one column,
    // arcs on the left, bars to the right.
    const W = narrow ? 380 : 760, H = narrow ? 24 + 36 * n : 250;
    const x0 = 55, dx = (W - 2 * x0) / (n - 1), y = 150;
    const cx = 190, tw = narrow ? 96 : 80, Y = (i) => 22 + i * 36;
    const svg = svgBox(W, H, T.title, narrow);
    const arcs = s("g"), toks = s("g"), bars = s("g");
    svg.append(arcs, bars, toks);
    stage.append(svg);
    const X = (i) => x0 + i * dx;
    const TX = (i) => (narrow ? cx : X(i)), TY = (i) => (narrow ? Y(i) : y);

    T.tokens.forEach((t, i) => {
      const g = s("g", { class: "viz__token", tabindex: 0, role: "button", "aria-label": t });
      g.append(s("rect", { x: TX(i) - tw / 2, y: TY(i) - 16, width: tw, height: 32, rx: 8 }),
        s("text", { x: TX(i), y: TY(i) + 5, "text-anchor": "middle" }, t));
      g.addEventListener("click", () => { query = i; draw(); });
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); query = i; draw(); } });
      toks.append(g);
    });

    function weights() {
      const keys = [...Array(n).keys()].filter((k) => !causal || k <= query);
      const w = softmax(keys.map((k) => scale * score[query][k]));
      const out = new Array(n).fill(0);
      keys.forEach((k, i) => { out[k] = w[i]; });
      return out;
    }

    function draw() {
      clear(arcs); clear(bars);
      const w = weights();
      w.forEach((wk, k) => {
        if (wk < 0.004) return;
        let d;
        if (narrow) {
          const xl = cx - tw / 2, y1 = Y(query), y2 = Y(k);
          const lift = 18 + Math.abs(y1 - y2) * 0.4;
          d = k === query
            ? `M ${xl} ${y1 - 8} C ${xl - 34} ${y1 - 22}, ${xl - 34} ${y1 + 22}, ${xl} ${y1 + 8}`
            : `M ${xl} ${y1} C ${xl - lift} ${y1}, ${xl - lift} ${y2}, ${xl} ${y2}`;
          bars.append(s("rect", { x: cx + tw / 2 + 10, y: Y(k) - 9, width: Math.max(2, 80 * wk), height: 18, rx: 3, class: "viz__bar" }),
            s("text", { x: cx + tw / 2 + 16 + Math.max(2, 80 * wk), y: Y(k) + 5, class: "viz__small" }, pct(wk)));
        } else {
          // Peak of the curve sits at 3/4 of the lift, so lift stays under (y - 16) / 0.75.
          const x1 = X(query), x2 = X(k);
          const lift = 24 + Math.abs(x1 - x2) * 0.2;
          d = k === query
            ? `M ${x1 - 12} ${y - 16} C ${x1 - 30} ${y - 60}, ${x1 + 30} ${y - 60}, ${x1 + 12} ${y - 16}`
            : `M ${x1} ${y - 16} C ${x1} ${y - 16 - lift}, ${x2} ${y - 16 - lift}, ${x2} ${y - 16}`;
          bars.append(s("rect", { x: X(k) - 20, y: y + 24, width: 40, height: Math.max(2, 50 * wk), class: "viz__bar" }),
            s("text", { x: X(k), y: y + 92, "text-anchor": "middle", class: "viz__small" }, pct(wk)));
        }
        arcs.append(s("path", { d, class: "viz__arc", "stroke-width": (1 + 14 * wk).toFixed(2), opacity: (0.25 + 0.75 * wk).toFixed(2) }));
      });
      [...toks.children].forEach((g, i) => {
        g.classList.toggle("is-query", i === query);
        g.classList.toggle("is-masked", causal && i > query);
      });
      let best = 0;
      w.forEach((v, i) => { if (v > w[best]) best = i; });
      info.textContent = T.info(T.tokens[query], w[best], T.tokens[best]);
    }

    controls.append(
      choice([["causal", T.causal], ["both", T.both]], "causal", (v) => { causal = v === "causal"; draw(); }),
      slider(T.scale, 0.25, 6, 0.25, 1, (v) => { scale = v; draw(); }, (v) => "× " + fmt(v, 2)).el,
    );
    player(root, controls, { step: () => { query = (query + 1) % n; draw(); }, reset: () => { query = 0; draw(); }, interval: 1600 });
    draw();
  };

  // ---------- 2. mask: causal, sliding window, hybrid ----------
  VIZ.mask = (root) => {
    const T = {
      id: {
        title: "Mask attention: causal, sliding window, hybrid",
        caption: "Baris = token query, kolom = token key. Kotak terisi = boleh dilihat. Sliding window membatasi tiap token ke W token terakhir, jadi KV cache layer itu berhenti tumbuh di W. Hybrid menyelipkan satu layer penuh (global) di antara layer window. Di lab Modul 3, hybrid 5 lokal + 1 global memberi val loss 2,9016, setara attention penuh (2,9034).",
        causal: "causal", window: "window", hybrid: "hybrid", local: "layer lokal", global: "layer global",
        info: (c, t) => `kotak yang dihitung: ${c} dari ${t}`,
      },
      en: {
        title: "Attention masks: causal, sliding window, hybrid",
        caption: "Rows are query tokens, columns are key tokens. A filled square may be seen. A sliding window limits each token to the last W tokens, so that layer's KV cache stops growing at W. Hybrid puts one full (global) layer between window layers. In the Module 3 lab, hybrid 5 local + 1 global reached val loss 2.9016, on par with full attention (2.9034).",
        causal: "causal", window: "window", hybrid: "hybrid", local: "local layer", global: "global layer",
        info: (c, t) => `squares computed: ${c} of ${t}`,
      },
    }[lang()];
    const N = 10;
    let mode = root.dataset.mode || "causal", Wn = 3;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const svg = svgBox(760, 300, T.title, narrow);
    stage.append(svg);

    function grid(gx, gy, label, allowed) {
      const g = s("g");
      const c = 24;
      let count = 0;
      for (let i = 0; i < N; i++) {
        for (let j = 0; j < N; j++) {
          const ok = allowed(i, j);
          if (ok) count++;
          g.append(s("rect", {
            x: gx + j * c, y: gy + 30 + i * c, width: c - 3, height: c - 3, rx: 3,
            class: ok ? "viz__cell is-on viz__pop" : "viz__cell", style: `animation-delay:${reduceMotion() ? 0 : i * 45}ms`,
          }));
        }
      }
      g.append(s("text", { x: gx, y: gy + 20, class: "viz__label" }, label));
      svg.append(g);
      return count;
    }

    function draw() {
      clear(svg);
      const causal = (i, j) => j <= i;
      const win = (i, j) => j <= i && i - j < Wn;
      let c, total = N * N;
      // Narrow: one grid fills a 290-wide box; hybrid stacks its two grids.
      const gx = narrow ? 25 : 260;
      svg.setAttribute("viewBox", narrow ? `0 0 290 ${mode === "hybrid" ? 560 : 280}` : "0 0 760 280");
      if (mode === "causal") c = grid(gx, 0, T.causal, causal);
      else if (mode === "window") c = grid(gx, 0, `${T.window} W = ${Wn}`, win);
      else {
        c = narrow
          ? grid(gx, 0, `${T.local}, W = ${Wn}`, win) + grid(gx, 285, T.global, causal)
          : grid(90, 0, `${T.local}, W = ${Wn}`, win) + grid(430, 0, T.global, causal);
        total *= 2;
      }
      sl.input.disabled = mode === "causal";
      info.textContent = T.info(c, total);
    }
    const sl = slider("W", 1, N, 1, Wn, (v) => { Wn = v; draw(); });
    controls.append(choice([["causal", T.causal], ["window", T.window], ["hybrid", T.hybrid]], mode, (v) => { mode = v; draw(); }), sl.el);
    draw();
  };

  // ---------- 3. flash: tiling + online softmax ----------
  VIZ.flash = (root) => {
    const T = {
      id: {
        title: "FlashAttention: dihitung per blok, tabel penuh tidak pernah disimpan",
        caption: "8 token dibagi menjadi blok 2 × 2. Untuk tiap blok query, blok key diproses satu per satu di SRAM; blok di atas diagonal dilewati karena causal. Panel SRAM mengikuti satu baris query: running max m, faktor koreksi α, penyebut D, dan pembilang N diperbarui tiap blok. Hasil akhirnya sama persis dengan softmax penuh. Skor dan nilai v di sini contoh. Di lab Modul 3, versi mini ini menghitung 136 dari 256 blok (53%).",
        sram: "SRAM", row: "baris query", scores: "skor blok ini", final: "softmax penuh · v",
        same: "sama persis", info: (c, t, sk) => `blok dihitung: ${c} dari ${t} (${sk} dilewati karena causal)`,
      },
      en: {
        title: "FlashAttention: computed block by block, the full table is never stored",
        caption: "8 tokens are split into 2 × 2 blocks. For each query block, key blocks are processed one at a time in SRAM; blocks above the diagonal are skipped because of causality. The SRAM panel follows one query row: the running max m, correction factor α, denominator D and numerator N are updated every block. The final result equals full softmax exactly. Scores and v values here are made up. In the Module 3 lab, the mini version computed 136 of 256 blocks (53%).",
        sram: "SRAM", row: "query row", scores: "scores in this block", final: "full softmax · v",
        same: "exactly equal", info: (c, t, sk) => `blocks computed: ${c} of ${t} (${sk} skipped by causality)`,
      },
    }[lang()];
    const N = 8, B = 2, nb = N / B;
    const S = [
      [2, 0, 0, 0, 0, 0, 0, 0], [1, 3, 0, 0, 0, 0, 0, 0], [2, 5, 1, 0, 0, 0, 0, 0], [0, 2, 4, 1, 0, 0, 0, 0],
      [3, 1, 0, 2, 4, 0, 0, 0], [1, 0, 2, 5, 1, 3, 0, 0], [4, 2, 1, 0, 3, 1, 2, 0], [0, 1, 3, 2, 1, 4, 2, 5],
    ];
    const V = [10, 20, 30, 15, 5, 25, 40, 35];
    const steps = [];
    for (let i = 0; i < nb; i++) for (let j = 0; j <= i; j++) steps.push([i, j]);
    let k = -1;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    // Wide: grid left, SRAM panel right. Narrow: grid on top, panel below it.
    const svg = svgBox(narrow ? 380 : 760, narrow ? 560 : 300, T.title, narrow);
    stage.append(svg);

    function draw() {
      clear(svg);
      const c = 30, gx = narrow ? 70 : 20, gy = 30;
      const [ci, cj] = k >= 0 ? steps[k] : [-1, -1];
      for (let bi = 0; bi < nb; bi++) {
        for (let bj = 0; bj < nb; bj++) {
          const idx = steps.findIndex(([a, b]) => a === bi && b === bj);
          const skipped = bj > bi;
          const done = idx >= 0 && idx < k;
          const now = bi === ci && bj === cj;
          svg.append(s("rect", {
            x: gx + bj * B * c - 2, y: gy + bi * B * c - 2, width: B * c + 1, height: B * c + 1, rx: 4,
            class: "viz__block" + (skipped ? " is-skip" : "") + (done ? " is-done" : "") + (now ? " is-now" : ""),
          }));
          for (let r = 0; r < B; r++) {
            for (let q = 0; q < B; q++) {
              const i = bi * B + r, j = bj * B + q;
              const on = j <= i;
              svg.append(s("rect", {
                x: gx + j * c + 2, y: gy + i * c + 2, width: c - 6, height: c - 6, rx: 3,
                class: "viz__cell" + (on && (done || now) ? " is-on" : "") + (now && on ? " is-now" : ""),
              }));
              if (now && on) svg.append(s("text", { x: gx + j * c + c / 2 - 1, y: gy + i * c + c / 2 + 4, "text-anchor": "middle", class: "viz__small viz__onaccent" }, S[i][j]));
            }
          }
        }
      }
      svg.append(s("text", { x: gx, y: 20, class: "viz__label" }, "Q × K"));
      // right panel: online softmax for the first row of the current query block
      const px = narrow ? 10 : 300, py = narrow ? 290 : 30;
      svg.append(s("rect", { x: px, y: py, width: narrow ? 360 : 440, height: narrow ? 260 : 240, rx: 10, class: "viz__panel" }),
        s("text", { x: px + 16, y: py + 26, class: "viz__label" }, T.sram));
      if (k >= 0) {
        const row = ci * B;
        let m = -Infinity, D = 0, Nn = 0, alpha = null;
        const lines = [];
        for (let bj = 0; bj <= cj; bj++) {
          const js = [bj * B, bj * B + 1].filter((j) => j <= row);
          const sc = js.map((j) => S[row][j]);
          const mNew = Math.max(m, ...sc);
          alpha = m === -Infinity ? null : Math.exp(m - mNew);
          const a0 = alpha === null ? 0 : alpha;
          D = a0 * D + sc.reduce((p, v) => p + Math.exp(v - mNew), 0);
          Nn = a0 * Nn + js.reduce((p, j) => p + Math.exp(S[row][j] - mNew) * V[j], 0);
          m = mNew;
          if (bj === cj) lines.push(`${T.scores}: [${sc.join(", ")}]`);
        }
        const full = softmax(S[row].slice(0, row + 1));
        const exact = full.reduce((p, w, j) => p + w * V[j], 0);
        lines.unshift(`${T.row} ${row + 1}`);
        lines.push(`m = ${fmt(m, 0)}    α = ${alpha === null ? "–" : fmt(alpha, 4)}`, `D = ${fmt(D, 4)}    N = ${fmt(Nn, 4)}`, `N / D = ${fmt(Nn / D, 4)}`);
        const last = lines.length;
        if (cj === ci) {
          if (narrow) lines.push(`${T.final} = ${fmt(exact, 4)}`, `(${T.same})`);
          else lines.push(`${T.final} = ${fmt(exact, 4)}  (${T.same})`);
        }
        lines.forEach((t, i) => svg.append(s("text", { x: px + 16, y: py + 62 + i * 28, class: i >= last && cj === ci ? "viz__mono is-good" : "viz__mono" }, t)));
      }
      const doneBlocks = Math.max(0, k + 1);
      info.textContent = T.info(doneBlocks, nb * nb, nb * nb - steps.length);
    }
    player(root, controls, { step: () => { if (k >= steps.length - 1) return false; k++; draw(); }, reset: () => { k = -1; draw(); }, interval: 1500 });
    draw();
  };

  // ---------- 4. kvcache: hitung ulang vs pakai cache ----------
  VIZ.kvcache = (root) => {
    const T = {
      id: {
        title: "KV cache: jangan hitung ulang token lama",
        caption: "Tiap langkah menghasilkan satu token baru. Tanpa cache, k dan v semua token dihitung ulang setiap langkah, jadi totalnya tumbuh kuadratik. Dengan cache, hanya token baru yang dihitung; k dan v lama diambil dari memori. Harganya memori: 9 KB per token untuk model lab (6 layer, 6 head k/v, head_dim 64, bf16). Di lab Modul 3, cache membuat generate 3 kali lebih cepat (96 → 293 token/detik) dengan token yang sama persis.",
        no: "tanpa cache", yes: "dengan cache", mem: "memori cache",
        info: (a, b) => `k, v dihitung sejauh ini: tanpa cache ${a}, dengan cache ${b}`,
      },
      en: {
        title: "KV cache: don't recompute old tokens",
        caption: "Each step produces one new token. Without a cache, k and v for every token are recomputed at every step, so the total grows quadratically. With a cache, only the new token is computed; old k and v are read from memory. The price is memory: 9 KB per token for the lab model (6 layers, 6 k/v heads, head_dim 64, bf16). In the Module 3 lab, the cache made generation 3 times faster (96 → 293 tokens/s) with exactly the same tokens.",
        no: "without cache", yes: "with cache", mem: "cache memory",
        info: (a, b) => `k, v computed so far: without cache ${a}, with cache ${b}`,
      },
    }[lang()];
    const MAX = 12;
    let t = 0, a = 0, b = 0;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    // Wide: labels left of each lane. Narrow: labels above each lane, smaller cells.
    const svg = svgBox(narrow ? 380 : 760, narrow ? 225 : 235, T.title, narrow);
    stage.append(svg);
    const L = narrow
      ? { x0: 12, pitch: 30, cw: 26, lx: 12, ly: (y) => y - 8, lanes: [28, 94], my: 152, bar: 356 }
      : { x0: 170, pitch: 46, cw: 38, lx: 20, ly: (y) => y + 20, lanes: [30, 90], my: 168, bar: 552 };
    function lane(y, label, fresh) {
      svg.append(s("text", { x: L.lx, y: L.ly(y), class: "viz__label" }, label));
      for (let i = 0; i < MAX; i++) {
        const on = i < t;
        const hot = on && fresh(i);
        const x = L.x0 + i * L.pitch;
        svg.append(s("rect", { x, y, width: L.cw, height: 30, rx: 6, class: "viz__cell" + (on ? " is-on" : "") + (hot ? " is-hot" : "") }));
        if (on) svg.append(s("text", { x: x + L.cw / 2, y: y + 20, "text-anchor": "middle", class: "viz__small " + (hot ? "viz__onaccent" : "viz__oncell") }, hot ? "k,v" : "✓"));
      }
    }
    function draw() {
      clear(svg);
      lane(L.lanes[0], T.no, () => true);
      lane(L.lanes[1], T.yes, (i) => i === t - 1);
      const kb = 9 * t;
      svg.append(s("text", { x: L.lx, y: narrow ? L.my - 8 : L.my + 17, class: "viz__label" }, T.mem),
        s("rect", { x: L.x0, y: L.my, width: L.bar, height: 24, rx: 6, class: "viz__track" }),
        s("rect", { x: L.x0, y: L.my, width: Math.max(0, L.bar * t / MAX), height: 24, rx: 6, class: "viz__fill" }),
        s("text", { x: L.x0, y: L.my + 50, class: "viz__small" }, `${t} × 9 KB = ${kb} KB`));
      info.textContent = T.info(a, b);
    }
    player(root, controls, {
      step: () => { if (t >= MAX) return false; t++; a += t; b += 1; draw(); },
      reset: () => { t = 0; a = 0; b = 0; draw(); }, interval: 1000,
    });
    draw();
  };

  // ---------- 5. gqa: berbagi k/v antar head ----------
  VIZ.gqa = (root) => {
    const T = {
      id: {
        title: "MHA, GQA, MQA: berapa head query berbagi satu k/v",
        caption: "Model lab punya 6 head query. MHA memberi tiap head k/v sendiri; GQA mengelompokkan beberapa head query ke satu k/v; MQA memakai satu k/v untuk semua. KV cache mengecil sebanding jumlah head k/v. Ukuran cache dihitung dari rumus (Rumus); val loss terukur setelah 3.000 langkah di lab Modul 3. GQA-3 tidak dilatih di lab.",
        q: "head query", kv: "head k/v", cache: "KV cache per token", long: "32.768 token", loss: "val loss",
      },
      en: {
        title: "MHA, GQA, MQA: how many query heads share one k/v",
        caption: "The lab model has 6 query heads. MHA gives every head its own k/v; GQA groups several query heads onto one k/v; MQA uses a single k/v for all. The KV cache shrinks with the number of k/v heads. Cache sizes come from the formula (Formula); val loss was measured after 3,000 steps in the Module 3 lab. GQA-3 was not trained in the lab.",
        q: "query heads", kv: "k/v heads", cache: "KV cache per token", long: "32,768 tokens", loss: "val loss",
      },
    }[lang()];
    const VAR = { MHA: [6, "9,0", "288", "2,9034"], "GQA-3": [3, "4,5", "144", "–"], "GQA-2": [2, "3,0", "96", "2,8961"], MQA: [1, "1,5", "48", "2,8944"] };
    const en = lang() === "en";
    const num = (x) => (en ? x.replace(",", ".") : x);
    let v = "GQA-2";
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    // Wide: row labels on the left. Narrow: q label above the q row, k/v label below the k/v row.
    const svg = svgBox(narrow ? 380 : 760, narrow ? 245 : 230, T.title, narrow);
    stage.append(svg);
    function draw() {
      clear(svg);
      const nkv = VAR[v][0], group = 6 / nkv;
      const qy = narrow ? 30 : 20, ky = narrow ? 170 : 156, qw = narrow ? 48 : 60, kw = narrow ? 56 : 68;
      const qx = (i) => (narrow ? 40 + i * 60 : 130 + i * 100);
      const kvx = (i) => (narrow ? 190 : 380) + (i - (nkv - 1) / 2) * (nkv === 6 ? (narrow ? 60 : 100) : (narrow ? 90 : 140));
      const mid = (qy + 36 + ky) / 2;
      for (let i = 0; i < 6; i++) {
        const j = Math.floor(i / group);
        svg.append(s("path", { d: `M ${qx(i)} ${qy + 36} C ${qx(i)} ${mid}, ${kvx(j)} ${mid}, ${kvx(j)} ${ky}`, class: "viz__arc viz__draw", "stroke-width": 2.5 }));
      }
      for (let i = 0; i < 6; i++) {
        svg.append(s("rect", { x: qx(i) - qw / 2, y: qy, width: qw, height: 36, rx: 8, class: "viz__node" }),
          s("text", { x: qx(i), y: qy + 23, "text-anchor": "middle" }, `q${i + 1}`));
      }
      for (let j = 0; j < nkv; j++) {
        svg.append(s("rect", { x: kvx(j) - kw / 2, y: ky, width: kw, height: 36, rx: 8, class: "viz__node is-accent viz__pop" }),
          s("text", { x: kvx(j), y: ky + 23, "text-anchor": "middle", class: "viz__onaccent" }, `k/v${j + 1}`));
      }
      if (narrow) svg.append(s("text", { x: 16, y: qy - 10, class: "viz__label" }, T.q), s("text", { x: 16, y: ky + 62, class: "viz__label" }, T.kv));
      else svg.append(s("text", { x: 20, y: qy + 23, class: "viz__label" }, T.q), s("text", { x: 20, y: ky + 23, class: "viz__label" }, T.kv));
      const [, kb, mb, loss] = VAR[v];
      info.textContent = `${v}: ${T.cache} ${num(kb)} KB · ${T.long}: ${mb} MB · ${T.loss} ${num(loss)}`;
    }
    controls.append(choice(Object.keys(VAR).map((k) => [k, k]), v, (x) => { v = x; draw(); }));
    draw();
  };

  // ---------- 6. rope: rotasi, yang tersisa hanya jarak ----------
  VIZ.rope = (root) => {
    const T = {
      id: {
        title: "RoPE: q dan k diputar sesuai posisinya",
        caption: "q di posisi m diputar sebesar m·θ, k di posisi n sebesar n·θ. Skor q·k hanya bergantung pada selisih sudutnya, yaitu (n − m)·θ. Tekan Putar: kedua posisi bergeser bersama, vektornya berputar, tetapi skornya tetap. Ini satu pasang dimensi dengan θ = 0,5 radian (contoh); RoPE asli memakai 32 pasang dengan θ berbeda-beda untuk head_dim 64.",
        info: (m, n, sc) => `m = ${m}, n = ${n}, n − m = ${n - m} → skor q·k = ${sc}`,
      },
      en: {
        title: "RoPE: q and k are rotated by their position",
        caption: "q at position m is rotated by m·θ, k at position n by n·θ. The score q·k depends only on the angle between them, (n − m)·θ. Press Play: both positions shift together, the vectors rotate, yet the score stays the same. This is one pair of dimensions with θ = 0.5 radians (made up); real RoPE uses 32 pairs with different θ for head_dim 64.",
        info: (m, n, sc) => `m = ${m}, n = ${n}, n − m = ${n - m} → score q·k = ${sc}`,
      },
    }[lang()];
    const theta = 0.5, qa = 0.3, ka = 1.2, ql = 1.0, kl = 0.8;
    let m = 2, n = 5;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const svg = svgBox(760, 300, T.title, narrow);
    if (narrow) svg.setAttribute("viewBox", "220 0 320 300");   // only the circle, no side margins
    stage.append(svg);
    const cx = 380, cy = 150, R = 115;
    const headId = "viz-head-" + (++uid);
    function arrow(angle, len, cls, label) {
      const x = cx + R * len * Math.cos(angle), y = cy - R * len * Math.sin(angle);
      const g = s("g", { class: cls });
      g.append(s("line", { x1: cx, y1: cy, x2: x, y2: y, "stroke-width": 4, "marker-end": `url(#${headId})` }),
        s("text", { x: cx + (R * len + 22) * Math.cos(angle), y: cy - (R * len + 22) * Math.sin(angle) + 5, "text-anchor": "middle" }, label));
      svg.append(g);
    }
    function draw() {
      clear(svg);
      svg.append(s("defs", {}, s("marker", { id: headId, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 5, markerHeight: 5, orient: "auto-start-reverse" },
        s("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "viz__headfill" }))));
      svg.append(s("circle", { cx, cy, r: R, class: "viz__ring" }), s("line", { x1: cx - R - 20, y1: cy, x2: cx + R + 20, y2: cy, class: "viz__axis" }),
        s("line", { x1: cx, y1: cy - R - 20, x2: cx, y2: cy + R + 20, class: "viz__axis" }));
      const a1 = qa + m * theta, a2 = ka + n * theta;
      arrow(a1, ql, "viz__vec", `q (${m})`);
      arrow(a2, kl, "viz__vec is-accent", `k (${n})`);
      const sc = ql * kl * Math.cos(a2 - a1);
      info.textContent = T.info(m, n, fmt(sc, 3));
    }
    const sm = slider("m", 0, 20, 1, m, (v) => { m = v; draw(); });
    const sn = slider("n", 0, 20, 1, n, (v) => { n = v; draw(); });
    controls.append(sm.el, sn.el);
    player(root, controls, {
      step: () => { if (n >= 20) return false; m++; n++; sm.input.value = m; sm.out.textContent = m; sn.input.value = n; sn.out.textContent = n; draw(); },
      reset: () => { m = 2; n = 5; sm.input.value = m; sm.out.textContent = m; sn.input.value = n; sn.out.textContent = n; draw(); }, interval: 700,
    });
    draw();
  };

  // ---------- 7. bpe: gabungkan pasangan tersering ----------
  VIZ.bpe = (root) => {
    const T = {
      id: {
        title: "BPE: cari pasangan tersering, gabungkan, ulangi",
        caption: "Teks kecil ini dipecah per kata menjadi huruf. Tiap langkah menghitung semua pasangan yang bersebelahan, menyorot yang paling sering, lalu menggabungkannya menjadi token baru. Ini algoritma yang sama dengan Modul 1, dijalankan langsung di halaman pada teks contoh.",
        words: ["makan", "makanan", "dimakan", "makan", "ikan", "makanan"],
        merges: "aturan merge", info: (p, c) => `pasangan tersering: "${p}" muncul ${c} kali`, end: "tidak ada pasangan yang muncul lebih dari sekali",
      },
      en: {
        title: "BPE: find the most frequent pair, merge it, repeat",
        caption: "This small text is split per word into letters. Each step counts all adjacent pairs, highlights the most frequent one, then merges it into a new token. It is the same algorithm as in Module 1, run live on the page on sample text.",
        words: ["lower", "lowest", "low", "slow", "lowest", "newer"],
        merges: "merge rules", info: (p, c) => `most frequent pair: "${p}" appears ${c} times`, end: "no pair appears more than once",
      },
    }[lang()];
    let words, merges, pending;
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const box = h("div", { class: "viz__bpe" });
    const list = h("div", { class: "viz__merges" });
    stage.append(box, list);
    function best() {
      const count = new Map();
      for (const w of words) for (let i = 0; i < w.length - 1; i++) {
        const key = w[i] + "\u0000" + w[i + 1];
        count.set(key, (count.get(key) || 0) + 1);
      }
      let top = null, c = 1;
      for (const [k, v] of count) if (v > c) { top = k; c = v; }
      return top ? [top.split("\u0000"), c] : null;
    }
    function draw() {
      clear(box);
      words.forEach((w) => {
        const wd = h("span", { class: "viz__word" });
        for (let i = 0; i < w.length; i++) {
          const hl = pending && ((w[i] === pending[0] && w[i + 1] === pending[1]) || (i > 0 && w[i - 1] === pending[0] && w[i] === pending[1]));
          wd.append(h("span", { class: "viz__chip" + (hl ? " is-hot" : "") }, w[i]));
        }
        box.append(wd);
      });
      clear(list);
      list.append(h("strong", {}, T.merges + ": "), merges.length ? merges.map((m, i) => `${i + 1}. ${m[0]} + ${m[1]} → ${m[0] + m[1]}`).join("   ") : "–");
    }
    function step() {
      if (pending) {
        const [a, b] = pending;
        words = words.map((w) => {
          const out = [];
          for (let i = 0; i < w.length; i++) {
            if (i < w.length - 1 && w[i] === a && w[i + 1] === b) { out.push(a + b); i++; } else out.push(w[i]);
          }
          return out;
        });
        merges.push([a, b]);
        pending = null;
        draw();
        return true;
      }
      const r = best();
      if (!r) { info.textContent = T.end; return false; }
      pending = r[0];
      info.textContent = T.info(r[0].join(""), r[1]);
      draw();
      return true;
    }
    function reset() { words = T.words.map((w) => w.split("")); merges = []; pending = null; info.textContent = ""; draw(); }
    player(root, controls, { step, reset, interval: 1300 });
    reset();
  };

  // ---------- 8. async: kenapa timer GPU butuh synchronize ----------
  VIZ.async = (root) => {
    const T = {
      id: {
        title: "GPU bekerja asinkron: kapan timer harus berhenti?",
        caption: "CPU hanya mengantre perintah (kernel) ke GPU lalu langsung lanjut. Tanpa torch.cuda.synchronize(), timer berhenti saat CPU selesai mengantre, padahal GPU masih bekerja, sehingga waktunya terlihat jauh lebih cepat. Dengan synchronize, timer menunggu kernel terakhir selesai. Satuan waktu di sini contoh.",
        cpu: "CPU", gpu: "GPU", no: "tanpa synchronize", yes: "dengan synchronize",
        info: (t, real) => `timer membaca ${t} ms, GPU benar-benar selesai di ${real} ms`,
      },
      en: {
        title: "The GPU runs asynchronously: when should the timer stop?",
        caption: "The CPU only queues commands (kernels) for the GPU and moves on. Without torch.cuda.synchronize(), the timer stops when the CPU finishes queueing while the GPU is still working, so the time looks much shorter. With synchronize, the timer waits for the last kernel to finish. The time units here are made up.",
        cpu: "CPU", gpu: "GPU", no: "without synchronize", yes: "with synchronize",
        info: (t, real) => `timer reads ${t} ms, the GPU actually finishes at ${real} ms`,
      },
    }[lang()];
    const K = 5, launch = 3, run = 17;
    const cpuEnd = K * launch + 1, gpuEnd = launch + K * run;
    let sync = false, now = 0;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    // Narrow: a shorter time axis.
    const svg = svgBox(narrow ? 380 : 760, narrow ? 170 : 190, T.title, narrow);
    stage.append(svg);
    const sx = narrow ? 3.6 : 6.6, X = (t) => (narrow ? 50 : 90) + t * sx;
    const cy = narrow ? 26 : 36, gy = narrow ? 86 : 106;
    function draw() {
      clear(svg);
      svg.append(s("text", { x: narrow ? 6 : 20, y: cy + 19, class: "viz__label" }, T.cpu), s("text", { x: narrow ? 6 : 20, y: gy + 19, class: "viz__label" }, T.gpu));
      for (let i = 0; i < K; i++) {
        const c0 = i * launch, g0 = launch + i * run;
        if (now > c0) svg.append(s("rect", { x: X(c0), y: cy, width: Math.max(1, (Math.min(now, c0 + launch) - c0) * sx - 2), height: 28, rx: 4, class: "viz__fill" }));
        if (now > g0) svg.append(s("rect", { x: X(g0), y: gy, width: Math.max(1, (Math.min(now, g0 + run) - g0) * sx - 2), height: 28, rx: 4, class: "viz__fill is-accent" }));
      }
      const stopAt = sync ? gpuEnd : cpuEnd;
      const tShown = Math.min(now, stopAt);
      const nearEnd = X(tShown) > (narrow ? 300 : 680);
      svg.append(s("line", { x1: X(tShown), y1: cy - 12, x2: X(tShown), y2: gy + 44, class: "viz__playhead" }),
        s("text", { x: X(tShown) + (nearEnd ? -6 : 6), y: gy + 62, "text-anchor": nearEnd ? "end" : "start", class: "viz__small" }, `⏱ ${tShown} ms`));
      info.textContent = now >= gpuEnd ? T.info(stopAt, gpuEnd) : "";
    }
    controls.append(choice([["no", T.no], ["yes", T.yes]], "no", (v) => { sync = v === "yes"; draw(); }));
    player(root, controls, { step: () => { if (now >= gpuEnd) return false; now = Math.min(gpuEnd, now + 4); draw(); }, reset: () => { now = 0; draw(); }, interval: 220 });
    draw();
  };

  // ---------- 9. nexttoken: satu urutan = banyak soal tebak token ----------
  VIZ.nexttoken = (root) => {
    const T = {
      id: {
        title: "Tebak token berikutnya: satu urutan berisi banyak soal",
        caption: "GPT membaca token dari kiri ke kanan. Di setiap posisi, tugasnya menebak token sesudahnya hanya dari token di kirinya. Satu urutan 8 token berisi 7 soal latihan sekaligus, dan semuanya dihitung paralel dalam satu forward pass berkat mask causal.",
        tokens: ["Ibu", "kota", "Indonesia", "adalah", "Jakarta", "dan", "kota", "terbesar"],
        info: (ctx, y) => `konteks: "${ctx}" → target: "${y}"`,
      },
      en: {
        title: "Next-token prediction: one sequence holds many exercises",
        caption: "GPT reads tokens from left to right. At every position its task is to guess the following token from the tokens on its left only. One sequence of 8 tokens holds 7 training exercises at once, and all of them are computed in parallel in one forward pass thanks to the causal mask.",
        tokens: ["The", "capital", "of", "Indonesia", "is", "Jakarta", "and", "its"],
        info: (ctx, y) => `context: "${ctx}" → target: "${y}"`,
      },
    }[lang()];
    const n = T.tokens.length;
    let p = 0;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    // Wide: one row of 8 tokens. Narrow: two rows of 4.
    const svg = svgBox(narrow ? 380 : 760, narrow ? 190 : 110, T.title, narrow);
    stage.append(svg);
    const dx = 88, perRow = narrow ? 4 : n;
    const cxOf = (i) => (narrow ? 54 : 62) + (i % perRow) * dx;
    const yOf = (i) => (narrow ? 20 + Math.floor(i / perRow) * 90 : 20);
    function draw() {
      clear(svg);
      T.tokens.forEach((t, i) => {
        const cls = i <= p ? " is-on" : i === p + 1 ? " is-hot" : "";
        svg.append(s("rect", { x: cxOf(i) - 40, y: yOf(i), width: 80, height: 36, rx: 8, class: "viz__cell" + cls }),
          s("text", { x: cxOf(i), y: yOf(i) + 23, "text-anchor": "middle", class: i <= p ? "viz__oncell" : i === p + 1 ? "viz__onaccent" : "" }, t));
      });
      const xa = cxOf(p), xb = cxOf(p + 1), ya = yOf(p) + 42, yb = yOf(p + 1);
      const d = yb > yOf(p)
        ? `M ${xa} ${ya} C ${xa} ${ya + 30}, ${xb} ${yb - 36}, ${xb} ${yb - 6}`   // wraps to the next row
        : `M ${xa} ${ya} C ${xa} ${ya + 36}, ${xb} ${ya + 36}, ${xb} ${ya}`;
      svg.append(s("path", { d, class: "viz__arc viz__draw", "stroke-width": 3 }));
      info.textContent = T.info(T.tokens.slice(0, p + 1).join(" "), T.tokens[p + 1]);
    }
    player(root, controls, { step: () => { if (p >= n - 2) return false; p++; draw(); }, reset: () => { p = 0; draw(); }, interval: 1300 });
    draw();
  };

  // ---------- 10. roofline: decode memory-bound, batching menggeser ke kanan ----------
  VIZ.roofline = (root) => {
    const T = {
      id: {
        title: "Roofline: kenapa decode menunggu memori",
        caption: "Sumbu x = arithmetic intensity (operasi per byte yang dibaca), sumbu y = kecepatan yang bisa dicapai. Di kiri titik belok, kecepatan dibatasi bandwidth memori; di kanan, oleh kemampuan hitung. Decode dengan batch B memakai tiap weight bf16 (2 byte) untuk 2·B operasi, jadi intensitasnya ±B. Prefill 512 token prompt berada jauh di kanan. RTX 4050: 21,2 TFLOPS bf16 terukur di Modul 0, 192 GB/s dari spesifikasi. H100 SXM: 989 TFLOPS bf16 dan 3,35 TB/s dari datasheet NVIDIA (Literatur).",
        batch: "batch decode B", decode: "decode", prefill: "prefill",
        info: (ai, tf, u, ridge) => `decode: ${ai} operasi/byte → ±${tf} TFLOPS (${u} dari puncak); titik belok ±${ridge} operasi/byte`,
      },
      en: {
        title: "Roofline: why decode waits for memory",
        caption: "The x axis is arithmetic intensity (operations per byte read), the y axis the speed that can be reached. Left of the ridge, speed is limited by memory bandwidth; right of it, by compute. Decode with batch B uses every bf16 weight (2 bytes) for 2·B operations, so its intensity is ±B. Prefill of a 512-token prompt sits far to the right. RTX 4050: 21.2 TFLOPS bf16 measured in Module 0, 192 GB/s from the spec. H100 SXM: 989 TFLOPS bf16 and 3.35 TB/s from the NVIDIA datasheet (Literature).",
        batch: "decode batch B", decode: "decode", prefill: "prefill",
        info: (ai, tf, u, ridge) => `decode: ${ai} operations/byte → ±${tf} TFLOPS (${u} of peak); ridge at ±${ridge} operations/byte`,
      },
    }[lang()];
    const GPUS = { "RTX 4050": [21.2, 0.192], "H100 SXM": [989, 3.35] };
    let gpu = "RTX 4050", Bt = 1;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const svg = svgBox(narrow ? 380 : 760, narrow ? 300 : 320, T.title, narrow);
    stage.append(svg);
    const x0 = narrow ? 50 : 70, x1 = narrow ? 352 : 730, y0 = narrow ? 270 : 290, y1 = 36;
    const lx = (ai) => x0 + (Math.log10(ai) + 1) / 5 * (x1 - x0);          // 0,1 … 10.000
    const ly = (tf) => y0 - (Math.log10(tf) + 2) / 5 * (y0 - y1);           // 0,01 … 1.000 TFLOPS
    function draw() {
      clear(svg);
      const [peak, bw] = GPUS[gpu];
      const ridge = peak / bw;
      for (let e = -1; e <= 4; e++) svg.append(s("line", { x1: lx(10 ** e), y1: y0, x2: lx(10 ** e), y2: y1, class: "viz__grid" }), s("text", { x: lx(10 ** e), y: y0 + 18, "text-anchor": "middle", class: "viz__small" }, fmt(10 ** e, Math.max(0, -e))));
      for (let e = -2; e <= 3; e++) svg.append(s("line", { x1: x0, y1: ly(10 ** e), x2: x1, y2: ly(10 ** e), class: "viz__grid" }), s("text", { x: x0 - 8, y: ly(10 ** e) + 4, "text-anchor": "end", class: "viz__small" }, fmt(10 ** e, Math.max(0, -e))));
      const ai0 = 0.1, aiR = ridge, ai1 = 10000;
      svg.append(s("path", { d: `M ${lx(ai0)} ${ly(ai0 * bw)} L ${lx(aiR)} ${ly(peak)} L ${lx(ai1)} ${ly(peak)}`, class: "viz__roof" }));
      const dec = Math.min(peak, Bt * bw), pre = Math.min(peak, 512 * bw);
      svg.append(s("circle", { cx: lx(512), cy: ly(pre), r: 8, class: "viz__dot" }), s("text", { x: lx(512) + 12, y: ly(pre) + 20, class: "viz__small" }, T.prefill),
        s("circle", { cx: lx(Bt), cy: ly(dec), r: 9, class: "viz__dot is-accent viz__move" }), s("text", { x: lx(Bt) - 12, y: ly(dec) - 12, "text-anchor": "end", class: "viz__small" }, `${T.decode} B = ${Bt}`));
      info.textContent = T.info(fmt(Bt, 0), fmt(dec, dec < 1 ? 2 : 1), pct(dec / peak, dec / peak < 0.1 ? 1 : 0), fmt(ridge, 0));
    }
    const sl = slider(T.batch, 0, 9, 1, 0, (v) => { Bt = 2 ** v; draw(); }, (v) => String(2 ** v));
    controls.append(choice(Object.keys(GPUS).map((k) => [k, k]), gpu, (v) => { gpu = v; draw(); }), sl.el);
    player(root, controls, {
      step: () => { const v = Math.round(Math.log2(Bt)); if (v >= 9) return false; Bt = 2 ** (v + 1); sl.input.value = v + 1; sl.out.textContent = String(Bt); draw(); },
      reset: () => { Bt = 1; sl.input.value = 0; sl.out.textContent = "1"; draw(); }, interval: 900,
    });
    draw();
  };

  // ---------- 11. paged: alokasi KV cache kontigu vs PagedAttention ----------
  VIZ.paged = (root) => {
    const T = {
      id: {
        title: "PagedAttention: KV cache dalam blok kecil",
        caption: "48 slot memori, satu slot = k/v satu token. Cara naif memesan slot bersambung sepanjang batas maksimum (16 token) untuk tiap request sejak awal, jadi request ke-4 harus menunggu walau banyak slot kosong. PagedAttention mengambil blok 4 slot hanya saat dibutuhkan, di mana saja, dan mencatatnya di block table. Panjang jawaban di sini contoh.",
        naive: "kontigu (pesan maksimum)", paged: "PagedAttention", wait: "menunggu", table: "block table",
        info: (used, waste, run) => `terisi ${used} slot · dipesan tapi kosong ${waste} slot · request berjalan ${run}`,
      },
      en: {
        title: "PagedAttention: the KV cache in small blocks",
        caption: "48 memory slots, one slot = k/v of one token. The naive way reserves contiguous slots up to the maximum length (16 tokens) for every request from the start, so the 4th request has to wait even though many slots are empty. PagedAttention takes a 4-slot block only when needed, anywhere, and records it in a block table. Answer lengths here are made up.",
        naive: "contiguous (reserve the maximum)", paged: "PagedAttention", wait: "waiting", table: "block table",
        info: (used, waste, run) => `filled ${used} slots · reserved but empty ${waste} slots · requests running ${run}`,
      },
    }[lang()];
    const narrow = isNarrow(root);
    const SLOTS = 48, COLS = narrow ? 8 : 16, BLK = 4;
    const REQ = [["A", 6], ["B", 13], ["C", 4], ["D", 9]];
    let mode = "paged", t = 0;
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const rows = SLOTS / COLS, x0 = narrow ? 14 : 30;
    const svg = svgBox(narrow ? 380 : 760, 30 + rows * 52 + 24, T.title, narrow);
    const tbl = h("div", { class: "viz__merges" });
    stage.append(svg, tbl);
    const FREE_ORDER = [7, 2, 10, 0, 5, 11, 3, 8, 1, 6, 9, 4];   // free blocks, deliberately not in order
    const REGIONS = [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]];  // naive: one 16-slot row per request
    // Replays the first t steps from scratch, so Step, Reset and the mode switch stay consistent.
    function simulate() {
      const st = {};
      REQ.forEach(([r, L]) => { st[r] = { target: L, len: 0, blocks: [], state: "wait", doneAt: -1, region: -1 }; });
      let free = FREE_ORDER.slice();
      const regionFree = REGIONS.map(() => true);
      for (let step = 0; step <= t; step++) {
        for (const [r] of REQ) {                       // a request finished last step gives its memory back
          const q = st[r];
          if (q.state === "done" && q.doneAt === step - 1) {
            if (mode === "paged") free = free.concat(q.blocks); else regionFree[q.region] = true;
            q.blocks = []; q.state = "gone";
          }
        }
        for (const [r] of REQ) {                       // admit waiting requests in arrival order
          const q = st[r];
          if (q.state !== "wait") continue;
          if (mode === "naive") {
            const i = regionFree.indexOf(true);
            if (i < 0) break;
            regionFree[i] = false; q.region = i; q.blocks = REGIONS[i].slice();
          }
          q.state = "run";
        }
        if (step === 0) continue;
        for (const [r] of REQ) {                       // every running request writes one token
          const q = st[r];
          if (q.state !== "run") continue;
          if (mode === "paged" && q.len % BLK === 0) {
            if (!free.length) continue;
            q.blocks.push(free.shift());
          }
          q.len++;
          if (q.len >= q.target) { q.state = "done"; q.doneAt = step; }
        }
      }
      const owner = new Array(SLOTS).fill(null);
      for (const [r] of REQ) {
        st[r].blocks.forEach((b, bi) => {
          for (let d = 0; d < BLK; d++) owner[b * BLK + d] = [r, bi * BLK + d < st[r].len];
        });
      }
      return {
        owner, st,
        running: REQ.map(([r]) => r).filter((r) => st[r].state === "run"),
        waiting: REQ.map(([r]) => r).filter((r) => st[r].state === "wait"),
        finished: REQ.every(([r]) => st[r].state === "gone"),
      };
    }
    function draw() {
      clear(svg); clear(tbl);
      const { owner, st, running, waiting } = simulate();
      let used = 0, waste = 0;
      for (let i = 0; i < SLOTS; i++) {
        const o = owner[i];
        const x = x0 + (i % COLS) * 44, y = 30 + Math.floor(i / COLS) * 52;
        if (o && o[1]) used++; else if (o) waste++;
        svg.append(s("rect", { x, y, width: 38, height: 38, rx: 5, class: "viz__cell" + (o ? ` req-${o[0]}` : "") + (o && !o[1] ? " is-reserved" : "") }));
        if (o) svg.append(s("text", { x: x + 19, y: y + 24, "text-anchor": "middle", class: "viz__small" + (o[1] ? " viz__oncell" : "") }, o[0]));
        if (i % BLK === 0) svg.append(s("rect", { x: x - 3, y: y - 3, width: 44 * BLK - 2, height: 44, rx: 7, class: "viz__blockline" }));
      }
      svg.append(s("text", { x: x0, y: 30 + rows * 52 + 14, class: "viz__small" }, waiting.length ? `${T.wait}: ${waiting.join(", ")}` : ""));
      tbl.append(h("strong", {}, T.table + ": "), REQ.map(([r]) => `${r} → [${st[r].blocks.join(", ")}]`).join("   "));
      info.textContent = T.info(used, waste, running.length);
    }
    controls.append(choice([["naive", T.naive], ["paged", T.paged]], mode, (v) => { mode = v; draw(); }));
    player(root, controls, { step: () => { if (simulate().finished) return false; t++; draw(); }, reset: () => { t = 0; draw(); }, interval: 800 });
    draw();
  };

  // ---------- 12. qknorm: panjang q, k yang membesar membuat softmax one-hot ----------
  VIZ.qknorm = (root) => {
    const T = {
      id: {
        title: "QK-norm: panjang q dan k dikunci",
        caption: "Skor = |q|·|k|·cos(sudut) / √64. Saat training dengan learning rate tinggi, panjang q dan k bisa terus membesar, skor ikut membesar, dan softmax hampir hanya memilih satu token. QK-norm menormalkan q dan k dengan RMSNorm, jadi panjangnya ±8 dikali gamma yang dipelajari. Arah (cos) di sini contoh. Terukur di lab Modul 3, learning rate 0,03: skor maks 44.160,6 tanpa QK-norm dan 19,5 dengan QK-norm.",
        len: "panjang |q| = |k|", on: "dengan QK-norm", off: "tanpa QK-norm",
        info: (mx, w) => `skor maks ${mx} · bobot terbesar ${w}`,
      },
      en: {
        title: "QK-norm: the length of q and k is locked",
        caption: "Score = |q|·|k|·cos(angle) / √64. When training with a high learning rate, the length of q and k can keep growing, the scores grow with it, and softmax almost only picks one token. QK-norm normalizes q and k with RMSNorm, so their length is ±8 times a learned gamma. The directions (cos) here are made up. Measured in the Module 3 lab at learning rate 0.03: max score 44,160.6 without QK-norm and 19.5 with QK-norm.",
        len: "length |q| = |k|", on: "with QK-norm", off: "without QK-norm",
        info: (mx, w) => `max score ${mx} · largest weight ${w}`,
      },
    }[lang()];
    const COS = [0.9, 0.6, 0.3, 0.1, -0.2, -0.5];
    const L0 = 4;
    let L = L0, norm = false;
    const GAMMA_LEN = 12;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const svg = svgBox(narrow ? 380 : 760, 205, T.title, narrow);
    stage.append(svg);
    function draw() {
      clear(svg);
      const len = norm ? GAMMA_LEN : L;
      const sc = COS.map((c) => (len * len * c) / 8);
      const w = softmax(sc);
      w.forEach((v, i) => {
        const bw = narrow ? 46 : 70, x = narrow ? 24 + i * 58 : 90 + i * 105;
        svg.append(s("rect", { x, y: 170 - 140 * v, width: bw, height: Math.max(2, 140 * v), rx: 5, class: "viz__bar" }),
          s("text", { x: x + bw / 2, y: 192, "text-anchor": "middle", class: "viz__small" }, `k${i + 1}`),
          s("text", { x: x + bw / 2, y: 162 - 140 * v, "text-anchor": "middle", class: "viz__small" }, pct(v)));
      });
      info.textContent = T.info(fmt(Math.max(...sc), 1), pct(Math.max(...w)));
      sl.input.disabled = norm;
    }
    const sl = slider(T.len, 2, 40, 1, L, (v) => { L = v; draw(); });
    controls.append(choice([["off", T.off], ["on", T.on]], "off", (v) => { norm = v === "on"; draw(); }), sl.el);
    player(root, controls, {
      step: () => { if (norm || L >= 40) return false; L += 2; sl.input.value = L; sl.out.textContent = L; draw(); },
      reset: () => { L = L0; sl.input.value = L; sl.out.textContent = L; draw(); }, interval: 450,
    });
    draw();
  };

  // ---------- boot ----------
  function mount(el) {
    (el._vizCleanup || []).forEach((fn) => fn());
    el._vizCleanup = [];
    el._vizNarrow = isNarrow(el);
    try { VIZ[el.dataset.viz](el); } catch (err) { el.dataset.error = String(err); console.error("viz", el.dataset.viz, err); }
  }
  function boot() {
    document.querySelectorAll(".viz[data-viz]").forEach((el) => {
      if (el.dataset.ready) return;
      if (!VIZ[el.dataset.viz]) { el.textContent = "?" + el.dataset.viz; return; }
      el.dataset.ready = "1";
      mount(el);
      if ("ResizeObserver" in window) {
        // Re-render outside the observer callback (changing the card's height inside it raises
        // "ResizeObserver loop" errors), debounced while the window is being resized.
        let pending = 0;
        new ResizeObserver(() => {
          window.clearTimeout(pending);
          pending = window.setTimeout(() => {
            if (el.clientWidth > 0 && isNarrow(el) !== el._vizNarrow) mount(el);
          }, 120);
        }).observe(el);
      }
    });
  }
  window.BelajarViz = { names: () => Object.keys(VIZ), boot };
  if (typeof window.document$ !== "undefined" && window.document$.subscribe) window.document$.subscribe(boot);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
})();
