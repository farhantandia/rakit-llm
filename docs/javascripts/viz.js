/*
 * Ilustrasi interaktif Rakit LLM.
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
        raw: "panjang asli", used: "dipakai di skor",
        info: (mx, w) => `skor maks ${mx} · bobot terbesar ${w}`,
      },
      en: {
        title: "QK-norm: the length of q and k is locked",
        caption: "Score = |q|·|k|·cos(angle) / √64. When training with a high learning rate, the length of q and k can keep growing, the scores grow with it, and softmax almost only picks one token. QK-norm normalizes q and k with RMSNorm, so their length is ±8 times a learned gamma. The directions (cos) here are made up. Measured in the Module 3 lab at learning rate 0.03: max score 44,160.6 without QK-norm and 19.5 with QK-norm.",
        len: "length |q| = |k|", on: "with QK-norm", off: "without QK-norm",
        raw: "original length", used: "used in score",
        info: (mx, w) => `max score ${mx} · largest weight ${w}`,
      },
    }[lang()];
    const COS = [0.9, 0.6, 0.3, 0.1, -0.2, -0.5];
    const L0 = 4;
    let L = L0, norm = false;
    const GAMMA_LEN = 8;                           // √64 × gamma, with gamma at its initial value 1
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const LMAX = 40, TOP = 62;                     // TOP: room for the two length bars
    const svg = svgBox(narrow ? 380 : 760, 205 + TOP, T.title, narrow);
    stage.append(svg);
    function draw() {
      clear(svg);
      const len = norm ? GAMMA_LEN : L;
      // The original length keeps moving with QK-norm on; only the length used in the score is locked.
      [[T.raw, L, ""], [T.used, len, " is-accent"]].forEach(([label, v, cls], i) => {
        const y = 8 + i * 24, bx = narrow ? 135 : 210, full = narrow ? 200 : 455;
        svg.append(s("text", { x: narrow ? 24 : 90, y: y + 12, class: "viz__small" }, label),
          s("rect", { x: bx, y, width: full, height: 14, rx: 4, class: "viz__track" }),
          s("rect", { x: bx, y, width: (full * v) / LMAX, height: 14, rx: 4, class: "viz__fill" + cls }),
          s("text", { x: bx + full + 8, y: y + 12, class: "viz__small" }, v));
      });
      const sc = COS.map((c) => (len * len * c) / 8);
      const w = softmax(sc);
      w.forEach((v, i) => {
        const bw = narrow ? 46 : 70, x = narrow ? 24 + i * 58 : 90 + i * 105;
        svg.append(s("rect", { x, y: TOP + 170 - 140 * v, width: bw, height: Math.max(2, 140 * v), rx: 5, class: "viz__bar" }),
          s("text", { x: x + bw / 2, y: TOP + 192, "text-anchor": "middle", class: "viz__small" }, `k${i + 1}`),
          s("text", { x: x + bw / 2, y: TOP + 162 - 140 * v, "text-anchor": "middle", class: "viz__small" }, pct(v)));
      });
      info.textContent = T.info(fmt(Math.max(...sc), 1), pct(Math.max(...w)));
    }
    const sl = slider(T.len, 2, LMAX, 1, L, (v) => { L = v; draw(); });
    controls.append(choice([["off", T.off], ["on", T.on]], "off", (v) => { norm = v === "on"; draw(); }), sl.el);
    player(root, controls, {
      step: () => { if (L >= LMAX) return false; L = Math.min(LMAX, L + 2); sl.input.value = L; sl.out.textContent = L; draw(); },
      reset: () => { L = L0; sl.input.value = L; sl.out.textContent = L; draw(); }, interval: 450,
    });
    draw();
  };

  // ---------- 13. norm: letak norm di Block + LayerNorm vs RMSNorm ----------
  VIZ.norm = (root) => {
    const T = {
      id: {
        title: "Normalisasi: letak norm di Block, dan apa yang dihitungnya",
        caption: "Atas: satu Block dengan residual connection; f = attention atau MLP. Post-LN menormalkan hasil penjumlahan, pre-LN menormalkan input f, reordered (OLMo 2) menormalkan output f sebelum ditambahkan. Bawah: LayerNorm mengurangi mean lalu membagi dengan standar deviasi; RMSNorm hanya membagi dengan RMS. Pilih x + 10 atau x × 2 untuk melihat perubahan apa yang diabaikan masing-masing. Vektornya contoh, dengan gamma = 1, beta = 0, dan eps diabaikan. Terukur di lab Modul 4 (val loss, 3.000 step): pre-LN 2,9034, post-LN 2,8815, pre-RMSNorm 2,9006, reordered 3,2492.",
        post: "post-LN", pre: "pre-LN", reo: "reordered (OLMo 2)", next: "x (Block berikut)",
        notes: {
          post: "Norm setelah penjumlahan (Transformer asli 2017). Residual stream ikut dinormalkan di setiap Block, jadi tidak ada norm akhir sebelum lm_head.",
          pre: "Norm sebelum f (GPT-2, Llama). Residual stream tidak pernah dinormalkan di dalam Block, jadi perlu satu norm akhir sebelum lm_head.",
          reo: "Norm di output f, sebelum ditambahkan (OLMo 2). Input f tidak dinormalkan; norm akhir sebelum lm_head tetap dipakai.",
        },
        vec: "vektor x", mean: "mean", rmsOf: "mean(x²)",
        cmp: { base: "", shift: "x + 10: LayerNorm tetap sama, RMSNorm berubah", scale: "x × 2: LayerNorm dan RMSNorm sama-sama tidak berubah" },
        lab: { post: "post-LN 2,8815", pre: "pre-LN 2,9034 · pre-RMSNorm 2,9006", reo: "reordered 3,2492" },
        info: (r) => `Terukur di lab Modul 4 (val loss, 3.000 step): ${r}`,
      },
      en: {
        title: "Normalization: where the norm sits in a Block, and what it computes",
        caption: "Top: one Block with a residual connection; f = attention or MLP. Post-LN normalizes the sum, pre-LN normalizes the input of f, reordered (OLMo 2) normalizes the output of f before it is added. Bottom: LayerNorm subtracts the mean and divides by the standard deviation; RMSNorm only divides by the RMS. Pick x + 10 or x × 2 to see which change each one ignores. The vector is an example, with gamma = 1, beta = 0 and eps left out. Measured in the Module 4 lab (val loss, 3,000 steps): pre-LN 2.9034, post-LN 2.8815, pre-RMSNorm 2.9006, reordered 3.2492.",
        post: "post-LN", pre: "pre-LN", reo: "reordered (OLMo 2)", next: "x (next Block)",
        notes: {
          post: "Norm after the sum (original 2017 Transformer). The residual stream is normalized in every Block, so there is no final norm before lm_head.",
          pre: "Norm before f (GPT-2, Llama). The residual stream is never normalized inside a Block, so one final norm is needed before lm_head.",
          reo: "Norm on the output of f, before it is added (OLMo 2). The input of f is not normalized; the final norm before lm_head stays.",
        },
        vec: "vector x", mean: "mean", rmsOf: "mean(x²)",
        cmp: { base: "", shift: "x + 10: LayerNorm stays the same, RMSNorm changes", scale: "x × 2: neither LayerNorm nor RMSNorm changes" },
        lab: { post: "post-LN 2.8815", pre: "pre-LN 2.9034 · pre-RMSNorm 2.9006", reo: "reordered 3.2492" },
        info: (r) => `Measured in the Module 4 lab (val loss, 3,000 steps): ${r}`,
      },
    }[lang()];
    const en = lang() === "en";
    const VECS = { base: [1, 2, 3, 4], shift: [11, 12, 13, 14], scale: [2, 4, 6, 8] };
    // Block order per placement; the residual branch leaves after "x" and joins at "+".
    const ORDER = { post: ["x", "f", "+", "norm", "out"], pre: ["x", "norm", "f", "+", "out"], reo: ["x", "f", "norm", "+", "out"] };
    const FORMULA = { post: "x = norm(x + f(x))", pre: "x = x + f(norm(x))", reo: "x = x + norm(f(x))" };
    const vecStr = (v, d) => "[" + v.map((x) => fmt(x, d).replace("-", "−")).join(en ? ", " : "; ") + "]";
    // Splits a sentence into lines of at most n characters.
    const wrap = (text, n) => text.split(" ").reduce((ls, w) => {
      if (ls.length && (ls[ls.length - 1] + " " + w).length <= n) ls[ls.length - 1] += " " + w; else ls.push(w);
      return ls;
    }, []);
    let place = "pre", vk = "base";
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    // Wide: the Block runs left to right, the two norm panels sit side by side below it.
    // Narrow: the Block runs top to bottom, the panels are stacked.
    const W = narrow ? 380 : 760;
    const dg = narrow ? 420 : 235;                 // top of the panels
    const ph = 250, H = narrow ? dg + 2 * ph + 20 : dg + ph + 10;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);
    const headId = "viz-head-" + (++uid);

    function block() {
      const seq = ORDER[place];
      const P = (i) => (narrow ? [150, 26 + i * 62] : [70 + i * 155, 110]);
      const size = { x: [50, 32], f: [narrow ? 150 : 140, 36], norm: [narrow ? 110 : 90, 36], out: [narrow ? 150 : 130, 32] };
      const half = (k) => (k === "+" ? [18, 18] : size[k].map((v) => v / 2));
      // main path arrows
      for (let i = 0; i < seq.length - 1; i++) {
        const [xa, ya] = P(i), [xb, yb] = P(i + 1);
        const a = half(seq[i]), b = half(seq[i + 1]);
        svg.append(narrow
          ? s("line", { x1: xa, y1: ya + a[1], x2: xb, y2: yb - b[1] - 3, class: "viz__link", "marker-end": `url(#${headId})` })
          : s("line", { x1: xa + a[0], y1: ya, x2: xb - b[0] - 3, y2: yb, class: "viz__link", "marker-end": `url(#${headId})` }));
      }
      // residual branch
      const [x0, y0] = P(0), pi = seq.indexOf("+"), [xp, yp] = P(pi);
      const d = narrow
        ? `M ${x0 + 25} ${y0} L ${x0 + 140} ${y0} L ${x0 + 140} ${yp} L ${xp + 21} ${yp}`
        : `M ${x0} ${y0 - 16} L ${x0} ${y0 - 70} L ${xp} ${y0 - 70} L ${xp} ${yp - 21}`;
      svg.append(s("path", { d, class: "viz__link is-accent", "marker-end": `url(#${headId})` }),
        s("text", narrow ? { x: x0 + 146, y: (y0 + yp) / 2 + 4, class: "viz__small" } : { x: (x0 + xp) / 2, y: y0 - 78, "text-anchor": "middle", class: "viz__small" }, "residual"));
      seq.forEach((k, i) => {
        const [cx, cy] = P(i);
        if (k === "+") {
          svg.append(s("circle", { cx, cy, r: 18, class: "viz__node" }), s("text", { x: cx, y: cy + 6, "text-anchor": "middle", class: "viz__label" }, "+"));
          return;
        }
        const [w, hh] = size[k];
        const cls = k === "norm" ? "viz__node is-accent viz__pop" : k === "f" ? "viz__node" : "viz__cell";
        const label = k === "f" ? "f: attention / MLP" : k === "norm" ? "norm" : k === "x" ? "x" : T.next;
        svg.append(s("rect", { x: cx - w / 2, y: cy - hh / 2, width: w, height: hh, rx: 8, class: cls }),
          s("text", { x: cx, y: cy + 5, "text-anchor": "middle", class: k === "norm" ? "viz__onaccent" : k === "f" ? "" : "viz__small" }, label));
      });
      // formula and note
      const fy = narrow ? 26 + 4 * 62 + 50 : 172;
      svg.append(s("text", { x: narrow ? 16 : 20, y: fy, class: "viz__mono is-good" }, FORMULA[place]));
      wrap(T.notes[place], narrow ? 46 : 96).forEach((t, i) => svg.append(s("text", { x: narrow ? 16 : 20, y: fy + 24 + i * 18, class: "viz__small" }, t)));
    }

    function panel(px, py, pw, title, lines, out) {
      svg.append(s("rect", { x: px, y: py, width: pw, height: ph - 14, rx: 10, class: "viz__panel" }),
        s("text", { x: px + 14, y: py + 24, class: "viz__label" }, title));
      lines.forEach((t, i) => svg.append(s("text", { x: px + 14, y: py + 50 + i * 22, class: i === lines.length - 1 ? "viz__mono is-good" : "viz__mono" }, t)));
      // output values as bars around a zero line
      const zy = py + 50 + lines.length * 22 + 30, bw = 46, gap = (pw - 28 - 4 * bw) / 3;
      svg.append(s("line", { x1: px + 14, y1: zy, x2: px + pw - 14, y2: zy, class: "viz__axis" }));
      out.forEach((v, i) => {
        const bx = px + 14 + i * (bw + gap), hgt = Math.max(1, Math.abs(v) * 22);
        svg.append(s("rect", { x: bx, y: v >= 0 ? zy - hgt : zy, width: bw, height: hgt, rx: 3, class: "viz__bar" }));
      });
    }

    function draw() {
      clear(svg);
      svg.append(s("defs", {}, s("marker", { id: headId, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 11, markerHeight: 11, markerUnits: "userSpaceOnUse", orient: "auto-start-reverse" },
        s("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "viz__headfill" }))));
      block();
      const x = VECS[vk], n = x.length;
      const mu = x.reduce((p, c) => p + c, 0) / n;
      const vr = x.reduce((p, c) => p + (c - mu) ** 2, 0) / n, sd = Math.sqrt(vr);
      const ms = x.reduce((p, c) => p + c * c, 0) / n, rms = Math.sqrt(ms);
      const ln = x.map((v) => (v - mu) / sd), rn = x.map((v) => v / rms);
      const pw = narrow ? 360 : 360;
      const [ax, ay, bx, by] = narrow ? [10, dg, 10, dg + ph] : [10, dg, 390, dg];
      panel(ax, ay, pw, "LayerNorm", [
        `x = ${vecStr(x, 0)}`, `μ = ${T.mean}(x) = ${fmt(mu, 2)}`,
        `σ = √var(x) = √${fmt(vr, 2)} = ${fmt(sd, 3)}`, "(x − μ) / σ =", vecStr(ln, 3),
      ], ln);
      panel(bx, by, pw, "RMSNorm", [
        `x = ${vecStr(x, 0)}`, `${T.rmsOf} = ${fmt(ms, 2)}`,
        `RMS = √${fmt(ms, 2)} = ${fmt(rms, 3)}`, "x / RMS =", vecStr(rn, 3),
      ], rn);
      if (T.cmp[vk]) svg.append(s("text", { x: 14, y: H - 6, class: "viz__small" }, T.cmp[vk]));
      info.textContent = T.info(T.lab[place]);
    }
    controls.append(
      choice([["post", T.post], ["pre", T.pre], ["reo", T.reo]], place, (v) => { place = v; draw(); }),
      choice([["base", vecStr(VECS.base, 0)], ["shift", "x + 10"], ["scale", "x × 2"]], vk, (v) => { vk = v; draw(); }),
    );
    draw();
  };

  // ---------- 14. moe: router memilih 2 dari 4 expert per token ----------
  VIZ.moe = (root) => {
    const T = {
      id: {
        title: "Mixture of Experts: router memilih 2 dari 4 expert per token",
        caption: "Router memberi tiap token satu skor untuk setiap expert. Softmax mengubah skor menjadi peluang, dua expert dengan peluang terbesar dipilih (top-2), lalu bobot keduanya dinormalkan ulang supaya jumlahnya 1. Output token = jumlah output dua expert itu dikali bobotnya. Bar di bawah menghitung bagian tiap expert dari semua penugasan. Tanpa load-balancing loss, router mudah condong ke satu expert sementara expert lain jarang dilatih. Token dan skor di sini contoh. Terukur di lab Modul 5: dengan aux loss, expert tersibuk per layer rata-rata menerima 30,4% penugasan; tanpa aux loss 40,7%, dan expert paling sepi hanya 3,9% (layer 5, tanpa aux loss).",
        tokens: ["Model", "ini", "belajar", "dari", "teks", "dan", "kode", "Python"],
        on: "dengan load-balancing loss", off: "tanpa load-balancing loss",
        expert: "expert", score: "skor", usage: "bagian penugasan (garis putus = 25%, rata)",
        info: (t, a, wa, b, wb, top) => `token "${t}": expert ${a} (bobot ${wa}) + expert ${b} (bobot ${wb}) · expert tersibuk sejauh ini ${top}`,
      },
      en: {
        title: "Mixture of Experts: the router picks 2 of 4 experts per token",
        caption: "The router gives every token one score for each expert. Softmax turns the scores into probabilities, the two experts with the largest probabilities are picked (top-2), and their weights are renormalized to sum to 1. The token's output is the sum of those two experts' outputs times their weights. The bars below count each expert's share of all assignments. Without a load-balancing loss, the router easily leans toward one expert while other experts are rarely trained. Tokens and scores here are made up. Measured in the Module 5 lab: with the aux loss, the busiest expert per layer received 30.4% of assignments on average; without it 40.7%, and the quietest expert only 3.9% (layer 5, no aux loss).",
        tokens: ["The", "model", "learns", "from", "text", "and", "Python", "code"],
        on: "with load-balancing loss", off: "without load-balancing loss",
        expert: "expert", score: "score", usage: "share of assignments (dashed line = 25%, even)",
        info: (t, a, wa, b, wb, top) => `token "${t}": expert ${a} (weight ${wa}) + expert ${b} (weight ${wb}) · busiest expert so far ${top}`,
      },
    }[lang()];
    // Example router scores, one row per token, one column per expert.
    const SCORES = {
      on: [[1.8, 0.2, 1.1, -0.5], [0.1, 1.5, -0.3, 1.0], [1.2, -0.4, 0.3, 1.6], [-0.2, 1.3, 1.7, 0.0],
        [1.4, 0.9, -0.6, 0.2], [0.0, -0.3, 1.2, 1.5], [1.0, 0.3, 1.6, -0.2], [-0.4, 0.2, 1.4, 1.1]],
      off: [[2.2, 0.4, 1.0, -0.8], [1.9, 1.2, -0.2, 0.3], [2.4, -0.1, 0.9, 0.5], [0.4, 1.5, 1.3, -0.6],
        [2.0, 1.1, -0.4, 0.2], [1.7, -0.2, 0.6, 1.0], [2.3, 0.2, 1.4, -0.3], [1.8, 1.0, 0.7, -0.5]],
    };
    const n = T.tokens.length, E = 4;
    let mode = "on", p = 0;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    // Wide: tokens in one row. Narrow: two rows of 4, narrower expert columns.
    const W = narrow ? 380 : 760;
    const tokY = (i) => (narrow ? 14 + Math.floor(i / 4) * 44 : 16);
    const tokX = (i) => (narrow ? 54 + (i % 4) * 90 : 70 + i * 88);
    const ry = narrow ? 112 : 78, ey = narrow ? 196 : 168, ew = narrow ? 84 : 140, eh = 70;
    const ex = (j) => (narrow ? 49 + j * 94 : 100 + j * 187);
    const H = ey + eh + 92;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);
    const headId = "viz-head-" + (++uid);
    const route = (i) => {
      const pr = softmax(SCORES[mode][i]);
      const top = [0, 1, 2, 3].sort((a, b) => pr[b] - pr[a]).slice(0, 2);
      const z = pr[top[0]] + pr[top[1]];
      return { pr, top, w: top.map((j) => pr[j] / z) };
    };
    function draw() {
      clear(svg);
      svg.append(s("defs", {}, s("marker", { id: headId, viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 11, markerHeight: 11, markerUnits: "userSpaceOnUse", orient: "auto-start-reverse" },
        s("path", { d: "M 0 0 L 10 5 L 0 10 z", class: "viz__headfill" }))));
      const { pr, top, w } = route(p);
      // token → router → experts; the token arrow is drawn first so the chips cover it
      const rx = W / 2;
      svg.append(s("path", { d: `M ${tokX(p)} ${tokY(p) + 34} C ${tokX(p)} ${ry - 6}, ${rx} ${tokY(p) + 40}, ${rx} ${ry - 3}`, class: "viz__link is-accent", "marker-end": `url(#${headId})` }));
      T.tokens.forEach((t, i) => {
        const cls = i < p ? " is-on" : i === p ? " is-hot" : "";
        svg.append(s("rect", { x: tokX(i) - 40, y: tokY(i), width: 80, height: 34, rx: 8, class: "viz__cell" + cls }),
          s("text", { x: tokX(i), y: tokY(i) + 22, "text-anchor": "middle", class: i < p ? "viz__oncell" : i === p ? "viz__onaccent" : "" }, t));
      });
      svg.append(s("rect", { x: rx - 60, y: ry, width: 120, height: 32, rx: 8, class: "viz__node" }),
        s("text", { x: rx, y: ry + 21, "text-anchor": "middle" }, "router"));
      for (let j = 0; j < E; j++) {
        const k = top.indexOf(j), mid = (ry + 32 + ey) / 2;
        const d = `M ${rx} ${ry + 32} C ${rx} ${mid}, ${ex(j)} ${mid}, ${ex(j)} ${ey - 3}`;
        if (k < 0) svg.append(s("path", { d, class: "viz__link is-faint" }));
        else {
          svg.append(s("path", { d, class: "viz__arc viz__draw", "stroke-width": (2 + 4 * w[k]).toFixed(1), "marker-end": `url(#${headId})` }));
          const right = ex(j) >= rx;
          svg.append(s("text", { x: ex(j) + (right ? 8 : -8), y: ey - 10, "text-anchor": right ? "start" : "end", class: "viz__small is-good" }, `× ${fmt(w[k], 2)}`));
        }
      }
      // experts with score and probability, then the usage bars
      const counts = new Array(E).fill(0);
      for (let i = 0; i <= p; i++) route(i).top.forEach((j) => counts[j]++);
      const total = 2 * (p + 1), share = counts.map((c) => c / total);
      const by = ey + eh + 16, bmax = ew;              // full bar = 50%, the most top-2 allows
      for (let j = 0; j < E; j++) {
        const on = top.includes(j), x = ex(j) - ew / 2;
        svg.append(s("rect", { x, y: ey, width: ew, height: eh, rx: 8, class: "viz__node" + (on ? " is-accent" : "") }),
          s("text", { x: ex(j), y: ey + 21, "text-anchor": "middle", class: "viz__label" + (on ? " viz__onaccent" : "") }, narrow ? `E${j + 1}` : `${T.expert} ${j + 1}`),
          s("text", { x: ex(j), y: ey + 41, "text-anchor": "middle", class: "viz__small" + (on ? " viz__onaccent" : "") }, `${T.score} ${fmt(SCORES[mode][p][j], 1).replace("-", "−")}`),
          s("text", { x: ex(j), y: ey + 59, "text-anchor": "middle", class: "viz__small" + (on ? " viz__onaccent" : "") }, `p ${pct(pr[j])}`),
          s("rect", { x, y: by, width: bmax, height: 16, rx: 4, class: "viz__track" }),
          s("rect", { x, y: by, width: Math.max(0, bmax * share[j] / 0.5), height: 16, rx: 4, class: "viz__fill" + (share[j] >= 0.375 ? " is-alt" : "") }),
          s("line", { x1: x + bmax / 2, y1: by - 3, x2: x + bmax / 2, y2: by + 19, class: "viz__guide" }),
          s("text", { x: ex(j), y: by + 36, "text-anchor": "middle", class: "viz__small" }, `${pct(share[j])} (${counts[j]})`));
      }
      svg.append(s("text", { x: narrow ? 8 : 30, y: by + 62, class: "viz__small" }, T.usage));
      const best = share.indexOf(Math.max(...share));
      info.textContent = T.info(T.tokens[p], top[0] + 1, fmt(w[0], 2), top[1] + 1, fmt(w[1], 2), `${best + 1} (${pct(share[best])})`);
    }
    controls.append(choice([["on", T.on], ["off", T.off]], mode, (v) => { mode = v; p = 0; draw(); }));
    player(root, controls, { step: () => { if (p >= n - 1) return false; p++; draw(); }, reset: () => { p = 0; draw(); }, interval: 1500 });
    draw();
  };

  // ---------- 15. lrschedule: cosine vs WSD, dan cabang decay dari checkpoint stable ----------
  VIZ.lrschedule = (root) => {
    const T = {
      id: {
        title: "Jadwal learning rate: cosine vs WSD",
        caption: "Learning rate per step untuk training 3.000 step. Cosine: warmup 200 step, lalu turun mengikuti kurva cosinus dari 1e-3 ke 1e-4. WSD (warmup, stable, decay): warmup 200 step, konstan di 1e-3, lalu turun linear ke 1e-4 di 20% step terakhir. Geser S untuk berhenti lebih awal. WSD cukup mengambil checkpoint fase stable di step 0,8·S dan menjalankan decay singkat (garis putus oranye). Cosine tidak bisa begitu: di step S learning rate-nya masih tinggi, jadi perlu run baru dari awal dengan jadwal sepanjang S (garis putus teal). Terukur di lab Modul 6 (val loss): cosine 2,9034 dan WSD 2,8639 setelah 3.000 step; cabang decay 300 step dari step 1.200 memberi 3,1352, sedangkan run cosine 1.500 step memberi 3,2668.",
        stop: "berhenti di step S", cos: "cosine 3.000 step", wsd: "WSD 3.000 step",
        branch: "cabang decay WSD (0,8·S → S)", fresh: "cosine run baru, S step",
        phases: ["warmup", "stable", "decay"],
        info: (S, c, w, b0) => `step ${S}: cosine 3.000 step ${c} · WSD ${w} · cabang WSD mulai di step ${b0} dan turun ke 1e-4 di step ${S}`,
        lab: { 1500: "Terukur: cabang 3,1352 vs cosine 1.500 step 3,2668", 3000: "Terukur: cosine 2,9034 · WSD 2,8639" },
      },
      en: {
        title: "Learning rate schedules: cosine vs WSD",
        caption: "Learning rate per step for a 3,000-step training run. Cosine: 200 warmup steps, then down along a cosine curve from 1e-3 to 1e-4. WSD (warmup, stable, decay): 200 warmup steps, constant at 1e-3, then a linear decay to 1e-4 over the last 20% of steps. Move S to stop earlier. WSD only needs a checkpoint from the stable phase at step 0.8·S and a short decay (dashed orange line). Cosine cannot do that: at step S its learning rate is still high, so it needs a new run from scratch with a schedule of length S (dashed teal line). Measured in the Module 6 lab (val loss): cosine 2.9034 and WSD 2.8639 after 3,000 steps; a 300-step decay branch from step 1,200 gave 3.1352, while a 1,500-step cosine run gave 3.2668.",
        stop: "stop at step S", cos: "cosine 3,000 steps", wsd: "WSD 3,000 steps",
        branch: "WSD decay branch (0.8·S → S)", fresh: "new cosine run, S steps",
        phases: ["warmup", "stable", "decay"],
        info: (S, c, w, b0) => `step ${S}: cosine 3,000 steps ${c} · WSD ${w} · WSD branch starts at step ${b0} and reaches 1e-4 at step ${S}`,
        lab: { 1500: "Measured: branch 3.1352 vs 1,500-step cosine 3.2668", 3000: "Measured: cosine 2.9034 · WSD 2.8639" },
      },
    }[lang()];
    const MAX = 1e-3, MIN = 1e-4, WU = 200, TOTAL = 3000;
    const cosine = (t, len) => (t < WU ? MAX * t / WU : MIN + 0.5 * (MAX - MIN) * (1 + Math.cos(Math.PI * Math.min(1, (t - WU) / (len - WU)))));
    const wsd = (t, len) => {
      const d0 = 0.8 * len;
      if (t < WU) return MAX * t / WU;
      if (t < d0) return MAX;
      return MAX - (MAX - MIN) * Math.min(1, (t - d0) / (len - d0));
    };
    // 6.93e-4 style, with the page's decimal mark
    const sci = (x) => { const e = Math.floor(Math.log10(x)); return `${fmt(x / 10 ** e, 2)}e${e}`; };
    let S = 1500;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760, x0 = narrow ? 46 : 64, x1 = W - 16, y1 = 24, y0 = narrow ? 230 : 250;
    const legendY = y0 + 44, H = legendY + (narrow ? 4 : 2) * 22;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);
    const X = (t) => x0 + (t / TOTAL) * (x1 - x0);
    const Y = (lr) => y0 - (lr / 1.1e-3) * (y0 - y1);
    const curve = (f, a, b) => {
      let d = "";
      for (let t = a; t <= b; t += 10) d += `${d ? " L" : "M"} ${X(t).toFixed(1)} ${Y(f(t)).toFixed(1)}`;
      return d;
    };
    function draw() {
      clear(svg);
      for (let t = 0; t <= TOTAL; t += narrow ? 1000 : 500) {
        svg.append(s("line", { x1: X(t), y1: y0, x2: X(t), y2: y1, class: "viz__grid" }),
          s("text", { x: X(t), y: y0 + 18, "text-anchor": "middle", class: "viz__small" }, fmt(t, 0)));
      }
      for (let k = 0; k <= 10; k += 2) {
        const lr = k * 1e-4;
        svg.append(s("line", { x1: x0, y1: Y(lr), x2: x1, y2: Y(lr), class: "viz__grid" }),
          s("text", { x: x0 - 6, y: Y(lr) + 4, "text-anchor": "end", class: "viz__small" }, k === 0 ? "0" : k === 10 ? "1e-3" : `${k}e-4`));
      }
      svg.append(s("text", { x: x1, y: y0 + 34, "text-anchor": "end", class: "viz__small" }, "step"));
      // phase names of the 3,000-step WSD run
      const ph = [[WU / 2, T.phases[0]], [(WU + 2400) / 2, T.phases[1]], [2700, T.phases[2]]];
      // narrow: "warmup" starts at the axis so it does not touch the "1e-3" tick label
      ph.forEach(([t, name], i) => svg.append(s("text", { x: narrow && i === 0 ? x0 + 2 : X(t), y: Y(MAX) - 8, "text-anchor": narrow && i === 0 ? "start" : "middle", class: "viz__small" }, name)));
      const b0 = Math.round(0.8 * S);
      svg.append(
        s("path", { d: curve((t) => cosine(t, TOTAL), 0, TOTAL), class: "viz__line" }),
        s("path", { d: curve((t) => wsd(t, TOTAL), 0, TOTAL), class: "viz__line is-alt" }),
      );
      if (S < TOTAL) {
        svg.append(
          s("path", { d: curve((t) => cosine(t, S), 0, S), class: "viz__line is-dash" }),
          s("path", { d: curve((t) => wsd(t, S), b0, S), class: "viz__line is-alt is-dash" }),
          s("circle", { cx: X(b0), cy: Y(MAX), r: 5, class: "viz__dot is-alt" }),
        );
      }
      // cursor at S
      const c = cosine(S, TOTAL), w = wsd(S, TOTAL);
      svg.append(s("line", { x1: X(S), y1: Y(MAX) - 4, x2: X(S), y2: y0, class: "viz__playhead" }),
        s("circle", { cx: X(S), cy: Y(c), r: 5, class: "viz__dot" }),
        s("circle", { cx: X(S), cy: Y(w), r: 5, class: "viz__dot is-alt" }),
        s("circle", { cx: X(S), cy: Y(MIN), r: 5, class: "viz__dot is-alt" }));
      const nearEnd = X(S) > x1 - 90;
      svg.append(s("text", { x: X(S) + (nearEnd ? -8 : 8), y: Y(c) + (c > 0.9e-3 ? 18 : -8), "text-anchor": nearEnd ? "end" : "start", class: "viz__small" }, sci(c)));
      // legend
      const items = [[T.cos, "viz__line"], [T.wsd, "viz__line is-alt"], [T.fresh, "viz__line is-dash"], [T.branch, "viz__line is-alt is-dash"]];
      items.forEach(([label, cls], i) => {
        const lx = narrow ? x0 - 30 : (i % 2 ? 400 : x0), ly = legendY + (narrow ? i : Math.floor(i / 2)) * 22;
        svg.append(s("line", { x1: lx, y1: ly - 4, x2: lx + 30, y2: ly - 4, class: cls }), s("text", { x: lx + 38, y: ly, class: "viz__small" }, label));
      });
      const lab = T.lab[S] ? ` · ${T.lab[S]}` : "";
      info.textContent = T.info(fmt(S, 0), sci(c), sci(w), fmt(b0, 0)) + lab;
    }
    const sl = slider(T.stop, 500, 3000, 100, S, (v) => { S = v; draw(); }, (v) => fmt(v, 0));
    controls.append(sl.el);
    draw();
  };

  // ---------- 16. packing-lora: document packing + LoRA rank ----------
  VIZ["packing-lora"] = (root) => {
    const T = {
      id: {
        title: "Document packing dan efisiensi parameter LoRA",
        caption: "Atas: 5 dokumen (panjang 5, 4, 3, 6, 2 token; total 20 token) dimasukkan ke jendela konteks 8 token. Padding membuang 50% slot; chunk-and-concatenate memotong 2 dokumen di tengah batas; best-fit packing mengemas ke 3 sekuens tanpa satu pun dokumen terpotong (contoh ilustrasi). Bawah: perbandingan jumlah parameter yang dilatih pada 1 matriks linear 4.096 × 4.096 antara Full FT dan LoRA (W + B·A) saat rank r digeser (Rumus).",
        pad: "Padding", chunk: "Chunk-and-Concat", bestfit: "Best-Fit Packing",
        rank: "rank LoRA r", seq: "Seq", padTok: "PAD", split: "terpotong!", intact: "utuh",
        packTitle: "1. Document packing (konteks L = 8 token, 5 dokumen = 20 token)",
        loraTitle: "2. Parameter dilatih pada matriks 4.096 × 4.096 (Full FT vs LoRA)",
        fullFt: "Full FT (W)", loraLbl: (r) => `LoRA (A + B, r=${r})`,
        frozen: "W beku (16,78M)", trainable: "dilatih",
        info: (m, seqs, padPct, splits, r, lp, lPct) => `${m}: ${seqs} sekuens, padding ${padPct}, dokumen terpotong ${splits} · LoRA r=${r}: ${lp} param (${lPct} dari Full FT)`,
      },
      en: {
        title: "Document packing and LoRA parameter efficiency",
        caption: "Top: 5 documents (lengths 5, 4, 3, 6, 2 tokens; 20 tokens total) placed into an 8-token context window. Padding wastes 50% of slots; chunk-and-concatenate splits 2 documents across boundaries; best-fit packing packs into 3 sequences with zero splits (illustrative example). Bottom: trainable parameter count on one 4,096 × 4,096 linear matrix comparing Full FT vs LoRA (W + B·A) as rank r varies (Formula).",
        pad: "Padding", chunk: "Chunk-and-Concat", bestfit: "Best-Fit Packing",
        rank: "LoRA rank r", seq: "Seq", padTok: "PAD", split: "split!", intact: "intact",
        packTitle: "1. Document packing (context L = 8 tokens, 5 docs = 20 tokens)",
        loraTitle: "2. Trainable parameters on a 4,096 × 4,096 matrix (Full FT vs LoRA)",
        fullFt: "Full FT (W)", loraLbl: (r) => `LoRA (A + B, r=${r})`,
        frozen: "W frozen (16.78M)", trainable: "trainable",
        info: (m, seqs, padPct, splits, r, lp, lPct) => `${m}: ${seqs} seqs, padding ${padPct}, split docs ${splits} · LoRA r=${r}: ${lp} params (${lPct} of Full FT)`,
      },
    }[lang()];

    const L = 8;
    const COLORS = { D1: "req-A", D2: "req-B", D3: "req-C", D4: "req-D", D5: "req-E" };
    // Each sequence is an array of { doc, len, split? }
    const MODES = {
      pad: {
        label: T.pad, splits: 0,
        seqs: [
          [{ doc: "D1", len: 5 }, { doc: "PAD", len: 3 }],
          [{ doc: "D2", len: 4 }, { doc: "PAD", len: 4 }],
          [{ doc: "D3", len: 3 }, { doc: "PAD", len: 5 }],
          [{ doc: "D4", len: 6 }, { doc: "PAD", len: 2 }],
          [{ doc: "D5", len: 2 }, { doc: "PAD", len: 6 }],
        ],
      },
      chunk: {
        label: T.chunk, splits: 2,
        seqs: [
          [{ doc: "D1", len: 5 }, { doc: "D2", len: 3, split: "R" }],
          [{ doc: "D2", len: 1, split: "L" }, { doc: "D3", len: 3 }, { doc: "D4", len: 4, split: "R" }],
          [{ doc: "D4", len: 2, split: "L" }, { doc: "D5", len: 2 }, { doc: "PAD", len: 4 }],
        ],
      },
      bestfit: {
        label: T.bestfit, splits: 0,
        seqs: [
          [{ doc: "D4", len: 6 }, { doc: "D5", len: 2 }],
          [{ doc: "D1", len: 5 }, { doc: "D3", len: 3 }],
          [{ doc: "D2", len: 4 }, { doc: "PAD", len: 4 }],
        ],
      },
    };
    const RANKS = [4, 8, 16, 32, 64, 128];
    const D_MODEL = 4096, FULL_P = D_MODEL * D_MODEL;
    let mode = "bestfit", rIdx = 2; // default r=16

    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760;
    const svg = svgBox(W, 380, T.title, narrow);
    stage.append(svg);

    function fmtParams(n) {
      if (n >= 1e6) return fmt(n / 1e6, 2) + "M";
      if (n >= 1e3) return fmt(n / 1e3, 1) + "K";
      return fmt(n, 0);
    }

    function draw() {
      const m = MODES[mode];
      const r = RANKS[rIdx];
      const loraP = 2 * r * D_MODEL;
      const ratio = loraP / FULL_P;
      const totalSlots = m.seqs.length * L;
      const padSlots = m.seqs.reduce((acc, row) => acc + row.filter((b) => b.doc === "PAD").reduce((a, b) => a + b.len, 0), 0);
      const padFrac = padSlots / totalSlots;

      const rowH = 26, rowGap = 7;
      const packH = 34 + m.seqs.length * (rowH + rowGap) + 18;
      const loraY = packH + 14;
      const H = loraY + (narrow ? 168 : 138);
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      clear(svg);

      // --- Section 1: Packing ---
      svg.append(s("text", { x: 12, y: 20, class: "viz__label" }, T.packTitle));
      const x0 = narrow ? 50 : 72, x1 = W - (narrow ? 12 : 120);
      const slotW = (x1 - x0) / L;

      m.seqs.forEach((row, ri) => {
        const y = 34 + ri * (rowH + rowGap);
        svg.append(s("text", { x: x0 - 8, y: y + 17, "text-anchor": "end", class: "viz__small" }, `${T.seq} ${ri + 1}`));
        let col = 0;
        row.forEach((seg) => {
          const sx = x0 + col * slotW, sw = seg.len * slotW - 2;
          const isPad = seg.doc === "PAD";
          svg.append(s("rect", {
            x: sx, y, width: Math.max(4, sw), height: rowH, rx: 5,
            class: "viz__cell " + (isPad ? "is-mask" : COLORS[seg.doc]),
          }));
          const lbl = isPad ? T.padTok : `${seg.doc}${seg.split === "R" ? " ✂" : seg.split === "L" ? "✂" : ""} (${seg.len})`;
          svg.append(s("text", {
            x: sx + sw / 2, y: y + 17, "text-anchor": "middle",
            class: "viz__small" + (isPad ? "" : " viz__oncell"),
          }, narrow && seg.len === 1 ? seg.doc : lbl));
          col += seg.len;
        });
      });

      // Right-side summary badge (wide) or inline summary (narrow)
      const statText = `${T.padTok}: ${pct(padFrac, 1)} · ${m.splits > 0 ? `${m.splits} ${T.split}` : T.intact}`;
      if (!narrow) {
        const bx = x1 + 12, bw = W - bx - 8, by = 34, bh = Math.min(92, m.seqs.length * (rowH + rowGap) - rowGap);
        svg.append(
          s("rect", { x: bx, y: by, width: bw, height: bh, rx: 8, class: "viz__panel" }),
          s("text", { x: bx + bw / 2, y: by + 24, "text-anchor": "middle", class: "viz__label" }, `${pct(padFrac, 1)}`),
          s("text", { x: bx + bw / 2, y: by + 42, "text-anchor": "middle", class: "viz__small" }, T.padTok),
          s("text", { x: bx + bw / 2, y: by + 66, "text-anchor": "middle", class: "viz__small" + (m.splits === 0 ? " is-good" : "") }, m.splits > 0 ? `${m.splits} ${T.split}` : `0 ${T.split}`),
        );
      } else {
        svg.append(s("text", { x: 12, y: packH - 4, class: "viz__small" + (m.splits === 0 ? " is-good" : "") }, statText));
      }

      // Divider
      svg.append(s("line", { x1: 12, y1: loraY - 6, x2: W - 12, y2: loraY - 6, class: "viz__axis" }));

      // --- Section 2: LoRA rank comparison ---
      svg.append(s("text", { x: 12, y: loraY + 14, class: "viz__label" }, T.loraTitle));
      const barX = narrow ? 12 : 165, barW = narrow ? W - 24 : 330;
      const yFull = loraY + (narrow ? 42 : 34), yLora = yFull + (narrow ? 46 : 36);

      // Full FT bar
      svg.append(
        s("text", { x: narrow ? 12 : barX - 10, y: narrow ? yFull - 6 : yFull + 15, "text-anchor": narrow ? "start" : "end", class: "viz__small" }, T.fullFt),
        s("rect", { x: barX, y: yFull, width: barW, height: 22, rx: 5, class: "viz__fill" }),
        s("text", { x: barX + barW - 8, y: yFull + 15, "text-anchor": "end", class: "viz__small viz__oncell" }, `${fmtParams(FULL_P)} (100%)`),
      );
      // LoRA bar (min visible width 6px so r=4 is still clearly visible)
      const lw = Math.max(8, barW * ratio);
      svg.append(
        s("text", { x: narrow ? 12 : barX - 10, y: narrow ? yLora - 6 : yLora + 15, "text-anchor": narrow ? "start" : "end", class: "viz__small" }, T.loraLbl(r)),
        s("rect", { x: barX, y: yLora, width: barW, height: 22, rx: 5, class: "viz__track" }),
        s("rect", { x: barX, y: yLora, width: lw, height: 22, rx: 5, class: "viz__fill is-accent" }),
        s("text", { x: barX + lw + 8, y: yLora + 15, class: "viz__small is-good" }, `${fmtParams(loraP)} (${pct(ratio, 2)})`),
      );

      // Matrix diagram W + B * A (wide only on right, or compact below on narrow)
      const mx = narrow ? 12 : 525, my = narrow ? yLora + 34 : loraY + 26;
      const box = narrow ? 46 : 74;
      const thin = Math.max(5, Math.round(4 + (r / 128) * 18));
      svg.append(
        s("rect", { x: mx, y: my, width: box, height: box, rx: 6, class: "viz__cell is-fixed" }),
        s("text", { x: mx + box / 2, y: my + box / 2 + 4, "text-anchor": "middle", class: "viz__small" }, "W"),
        s("text", { x: mx + box + 12, y: my + box / 2 + 5, "text-anchor": "middle", class: "viz__label" }, "+"),
        s("rect", { x: mx + box + 24, y: my, width: thin, height: box, rx: 3, class: "viz__fill is-accent" }),
        s("text", { x: mx + box + 24 + thin / 2, y: my + box + 14, "text-anchor": "middle", class: "viz__small" }, "B"),
        s("text", { x: mx + box + 32 + thin, y: my + box / 2 + 5, "text-anchor": "middle", class: "viz__small" }, "×"),
        s("rect", { x: mx + box + 42 + thin, y: my + (box - thin) / 2, width: box, height: thin, rx: 3, class: "viz__fill is-accent" }),
        s("text", { x: mx + box + 42 + thin + box / 2, y: my + box + 14, "text-anchor": "middle", class: "viz__small" }, `A (r=${r})`),
      );

      info.textContent = T.info(m.label, m.seqs.length, pct(padFrac, 1), m.splits, r, fmtParams(loraP), pct(ratio, 2));
    }

    controls.append(
      choice([["pad", T.pad], ["chunk", T.chunk], ["bestfit", T.bestfit]], mode, (v) => { mode = v; draw(); }),
      slider(T.rank, 0, RANKS.length - 1, 1, rIdx, (v) => { rIdx = v; draw(); }, (v) => `r = ${RANKS[v]}`).el,
    );
    draw();
  };

  // ---------- 17. rl-compare: PPO vs GRPO vs Dr. GRPO vs OPD ----------
  VIZ["rl-compare"] = (root) => {
    const T = {
      id: {
        title: "Perbandingan RL untuk LLM: PPO vs GRPO vs Dr. GRPO vs OPD",
        caption: "Bandingkan 4 metode dari jumlah model di VRAM, kepadatan sinyal reward, dan bias panjang jawaban. Aktifkan mode bias panjang (jawaban salah 3× lebih panjang) untuk melihat bagaimana pembagian 1/|o| pada GRPO mengecilkan penalti per token pada jawaban salah yang panjang, sementara Dr. GRPO menghilangkannya. OPD mengganti reward skalar di akhir dengan sinyal dense per token dari model guru (contoh ilustrasi).",
        vram: "Model di VRAM", signal: "Sinyal advantage",
        lenOff: "Panjang seragam (10 token)", lenOn: "Uji bias panjang (10 vs 30 token)",
        models: { pol: "Policy π_θ", ref: "Ref π_ref", rm: "Reward / Verif", val: "Critic V_φ", tea: "Teacher π_T" },
        rollouts: ["o₁ (benar)", "o₂ (salah)", "o₃ (benar)", "o₄ (salah)"],
        opdToks: ["Untuk", "2+3×4,", "hitung", "2+3=5", "lalu", "×4=20"],
        opdTitle: "Advantage dense per token: A_t = log π_teacher(y_t) − log π_θ(y_t)",
        ppoNote: "Reward skalar di akhir → Critic V_φ mempropagasikan GAE ke tiap token (4 model di VRAM)",
        grpoNote: "A_i = (r_i − μ) / σ, lalu dibagi |o_i| → jawaban salah panjang kena penalti per token 3× lebih kecil!",
        drNote: "A_i = r_i − μ (tanpa /σ dan tanpa /|o_i|) → penalti per token sama rata, bebas bias panjang",
        opdNote: "Sinyal dense di setiap token: token salah ('2+3=5') langsung mendapat gradien negatif tajam",
        tokUnit: "tok", perTok: "bobot/tok",
        info: (m, nMod, sig, detail) => `${m}: ${nMod} model di VRAM · sinyal ${sig} · ${detail}`,
        sigSparse: "sparse (skalar di akhir)", sigDense: "dense (per token)",
      },
      en: {
        title: "Comparing RL for LLMs: PPO vs GRPO vs Dr. GRPO vs OPD",
        caption: "Compare 4 methods by models held in VRAM, reward signal density, and response length bias. Toggle the length-bias test (wrong answers 3× longer) to see how GRPO's 1/|o| normalization shrinks per-token penalties on long wrong answers, while Dr. GRPO removes it. OPD replaces the sparse end-of-sequence reward with a dense per-token signal from a teacher model (illustrative example).",
        vram: "Models in VRAM", signal: "Advantage signal",
        lenOff: "Uniform length (10 tokens)", lenOn: "Length-bias test (10 vs 30 tokens)",
        models: { pol: "Policy π_θ", ref: "Ref π_ref", rm: "Reward / Verif", val: "Critic V_φ", tea: "Teacher π_T" },
        rollouts: ["o₁ (right)", "o₂ (wrong)", "o₃ (right)", "o₄ (wrong)"],
        opdToks: ["For", "2+3×4,", "compute", "2+3=5", "then", "×4=20"],
        opdTitle: "Dense per-token advantage: A_t = log π_teacher(y_t) − log π_θ(y_t)",
        ppoNote: "Sparse end reward → Critic V_φ propagates GAE per token (4 models in VRAM)",
        grpoNote: "A_i = (r_i − μ) / σ, divided by |o_i| → long wrong answer gets 3× smaller per-token penalty!",
        drNote: "A_i = r_i − μ (no /σ, no /|o_i|) → equal per-token penalty, zero length bias",
        opdNote: "Dense signal at every token: the exact wrong step ('2+3=5') gets a sharp negative gradient",
        tokUnit: "tok", perTok: "wt/tok",
        info: (m, nMod, sig, detail) => `${m}: ${nMod} models in VRAM · ${sig} signal · ${detail}`,
        sigSparse: "sparse (end scalar)", sigDense: "dense (per token)",
      },
    }[lang()];

    let method = "grpo", lenBias = true;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760, H = narrow ? 350 : 285;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);

    const SPEC = {
      ppo: { name: "PPO", nMod: 4, sig: T.sigSparse, boxes: ["pol", "ref", "rm", "val"], note: T.ppoNote },
      grpo: { name: "GRPO", nMod: 2, sig: T.sigSparse, boxes: ["pol", "ref"], note: T.grpoNote },
      drgrpo: { name: "Dr. GRPO", nMod: 2, sig: T.sigSparse, boxes: ["pol", "ref"], note: T.drNote },
      opd: { name: "OPD", nMod: 2, sig: T.sigDense, boxes: ["pol", "tea"], note: T.opdNote },
    };
    const OPD_ADV = [0.15, 0.20, 0.10, -2.40, -0.35, -1.80];

    function draw() {
      clear(svg);
      const sp = SPEC[method];
      // --- Top row: Models in VRAM ---
      svg.append(s("text", { x: 12, y: 20, class: "viz__label" }, `${T.vram} (${sp.nMod}×)`));
      const allSlots = method === "opd" ? ["pol", "tea", "ref", "val"] : ["pol", "ref", "rm", "val"];
      const bw = narrow ? 84 : 172, gap = narrow ? 8 : 14, by = 30, bh = 38;
      allSlots.forEach((key, i) => {
        const active = sp.boxes.includes(key);
        const x = 12 + i * (bw + gap);
        svg.append(
          s("rect", {
            x, y: by, width: bw, height: bh, rx: 7,
            class: active ? ("viz__cell " + (key === "pol" ? "is-on" : key === "tea" ? "is-hot" : "req-C")) : "viz__cell is-mask",
          }),
          s("text", {
            x: x + bw / 2, y: by + 23, "text-anchor": "middle",
            class: "viz__small" + (active ? (key === "tea" ? " viz__onaccent" : " viz__oncell") : ""),
          }, T.models[key]),
        );
      });

      // --- Bottom section: Signal / Rollouts ---
      const sy = 96;
      if (method === "opd") {
        svg.append(s("text", { x: 12, y: sy, class: "viz__label" }, T.opdTitle));
        const n = T.opdToks.length;
        const cw = (W - 24 - (n - 1) * 6) / n;
        const midY = sy + 72, maxBar = 46;
        svg.append(s("line", { x1: 12, y1: midY, x2: W - 12, y2: midY, class: "viz__axis" }));
        T.opdToks.forEach((tok, i) => {
          const v = OPD_ADV[i];
          const x = 12 + i * (cw + 6);
          const bh2 = Math.abs(v) / 2.5 * maxBar;
          const yBar = v >= 0 ? midY - bh2 : midY;
          svg.append(
            s("rect", { x: x + cw * 0.15, y: yBar, width: cw * 0.7, height: Math.max(3, bh2), rx: 4, class: v >= 0 ? "viz__fill" : "viz__fill is-bad" }),
            s("text", { x: x + cw / 2, y: v >= 0 ? yBar - 5 : yBar + bh2 + 13, "text-anchor": "middle", class: "viz__small" }, (v >= 0 ? "+" : "") + fmt(v, 2).replace("-", "−")),
            s("rect", { x, y: midY + 62, width: cw, height: 28, rx: 6, class: v < -1 ? "viz__cell is-bad" : "viz__cell is-on" }),
            s("text", { x: x + cw / 2, y: midY + 80, "text-anchor": "middle", class: "viz__small viz__oncell" }, tok),
          );
        });
      } else {
        svg.append(s("text", { x: 12, y: sy, class: "viz__label" }, `${T.signal} (${sp.name})`));
        const rewards = [1, 0, 1, 0];
        const lens = lenBias ? [10, 30, 10, 10] : [10, 10, 10, 10];
        const mean = 0.5, std = 0.5;
        const xLbl = narrow ? 88 : 112;
        const centerX = narrow ? 215 : 410;
        const maxW = narrow ? 90 : 190;
        svg.append(s("line", { x1: centerX, y1: sy + 12, x2: centerX, y2: sy + 146, class: "viz__axis" }));

        rewards.forEach((r, i) => {
          const y = sy + 18 + i * 32;
          const adv = method === "drgrpo" ? (r - mean) : (r - mean) / std; // ±0.5 or ±1.0
          // Effective per-token gradient magnitude
          const eff = method === "grpo" ? adv / (lens[i] / 10) : adv;
          const norm = eff / 1.0; // [-1, 1]
          const w = Math.abs(norm) * maxW;
          const bx = norm >= 0 ? centerX : centerX - w;
          const isShrunk = method === "grpo" && lenBias && i === 1;
          svg.append(
            s("text", { x: xLbl - 6, y: y + 16, "text-anchor": "end", class: "viz__small" }, `${T.rollouts[i]} · ${lens[i]}${T.tokUnit}`),
            s("rect", { x: bx, y, width: Math.max(4, w), height: 22, rx: 4, class: norm >= 0 ? "viz__fill" : (isShrunk ? "viz__fill is-alt" : "viz__fill is-bad") }),
            s("text", {
              x: norm >= 0 ? bx + w + 6 : bx - 6, y: y + 15,
              "text-anchor": norm >= 0 ? "start" : "end", class: "viz__small" + (isShrunk ? " is-good" : ""),
            }, `${T.perTok}: ${(eff >= 0 ? "+" : "") + fmt(eff, 2).replace("-", "−")}`),
          );
        });
      }

      svg.append(s("text", { x: 12, y: H - 10, class: "viz__small" }, sp.note));
      info.textContent = T.info(sp.name, sp.nMod, sp.sig, sp.note);
    }

    controls.append(
      choice([["ppo", "PPO"], ["grpo", "GRPO"], ["drgrpo", "Dr. GRPO"], ["opd", "OPD"]], method, (v) => { method = v; draw(); }),
      choice([["on", T.lenOn], ["off", T.lenOff]], "on", (v) => { lenBias = v === "on"; draw(); }),
    );
    draw();
  };

  // ---------- 18. speculative: Standard AR vs Speculative Decoding ----------
  VIZ.speculative = (root) => {
    const T = {
      id: {
        title: "Decode standar (AR) vs Speculative Decoding",
        caption: "Atas: decode standar menghasilkan tepat 1 token per forward pass model target. Bawah: model draft kecil mengusulkan K token, lalu model target memverifikasi semuanya dalam 1 pass paralel lewat rejection sampling (distribusi output tetap sama persis) dan menambah 1 token bonus/koreksi. Geser K dan tingkat penerimaan α untuk melihat speedup teoretis (1 − α^(K+1)) / ((1 − α)(1 + K·c)) dengan biaya draft c = 0,1 (Rumus; urutan diterima/ditolak disimulasikan deterministik).",
        arLbl: "Decode standar (Target: 1 token / pass)",
        spLbl: "Speculative (Draft K + 1 verifikasi paralel Target)",
        kLbl: "panjang draft K", aLbl: "penerimaan α",
        pass: "pass target", tok: "token", acc: "diterima", rej: "ditolak", bonus: "bonus target",
        info: (p, arT, spT, expT, spd) => `pass target #${p}: AR ${arT}/12 token · Speculative ${spT}/12 token · E[tok/pass] = ${expT} · speedup ≈ ${spd}×`,
      },
      en: {
        title: "Standard AR decoding vs Speculative Decoding",
        caption: "Top: standard decoding produces exactly 1 token per target forward pass. Bottom: a small draft model proposes K tokens, then the target model verifies all of them in 1 parallel pass via rejection sampling (preserving the exact output distribution) plus 1 bonus/corrected token. Move K and acceptance rate α to inspect the theoretical speedup (1 − α^(K+1)) / ((1 − α)(1 + K·c)) with draft cost ratio c = 0.1 (Formula; accept/reject trace is deterministically simulated).",
        arLbl: "Standard decoding (Target: 1 token / pass)",
        spLbl: "Speculative (Draft K + 1 parallel Target verify)",
        kLbl: "draft length K", aLbl: "acceptance α",
        pass: "target passes", tok: "tokens", acc: "accepted", rej: "rejected", bonus: "target bonus",
        info: (p, arT, spT, expT, spd) => `target pass #${p}: AR ${arT}/12 tokens · Speculative ${spT}/12 tokens · E[tok/pass] = ${expT} · speedup ≈ ${spd}×`,
      },
    }[lang()];

    const TOTAL = 12, DRAFT_C = 0.1;
    // Deterministic pseudo-random thresholds in [0, 1) per (round, slot) so sliders feel smooth
    const U = [
      [0.21, 0.58, 0.72, 0.84, 0.31, 0.91],
      [0.44, 0.19, 0.67, 0.52, 0.88, 0.79],
      [0.12, 0.76, 0.38, 0.63, 0.93, 0.49],
      [0.35, 0.28, 0.81, 0.45, 0.69, 0.95],
      [0.18, 0.61, 0.42, 0.77, 0.54, 0.86],
      [0.29, 0.48, 0.66, 0.39, 0.82, 0.73],
    ];
    let K = 4, alpha = 0.75, stepIdx = 0;

    function buildRounds() {
      const rounds = [];
      let pos = 0, r = 0;
      while (pos < TOTAL && r < 14) {
        const uRow = U[r % U.length];
        const kNow = Math.min(K, TOTAL - pos);
        let accepted = 0;
        for (let j = 0; j < kNow; j++) {
          if (uRow[j] < alpha) accepted++; else break;
        }
        const rejected = kNow - accepted;
        const gained = Math.min(TOTAL - pos, accepted + 1);
        rounds.push({ start: pos, kNow, accepted, rejected, gained });
        pos += gained;
        r++;
      }
      return rounds;
    }

    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760, H = narrow ? 260 : 230;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);

    function draw() {
      clear(svg);
      const rounds = buildRounds();
      const maxSteps = Math.max(rounds.length, 1);
      if (stepIdx > maxSteps) stepIdx = maxSteps;
      const p = stepIdx;
      const arTokens = Math.min(TOTAL, p);
      let spTokens = 0;
      for (let i = 0; i < Math.min(p, rounds.length); i++) spTokens += rounds[i].gained;
      const curRound = p > 0 && p <= rounds.length ? rounds[p - 1] : null;

      const x0 = 12, gap = 4, cellW = (W - 24 - (TOTAL - 1) * gap) / TOTAL, cellH = 30;

      // Track 1: Standard AR
      svg.append(s("text", { x: x0, y: 20, class: "viz__label" }, `${T.arLbl}  (${arTokens}/${TOTAL})`));
      for (let i = 0; i < TOTAL; i++) {
        const x = x0 + i * (cellW + gap);
        const cls = i < arTokens - 1 ? " is-on" : i === arTokens - 1 ? " is-hot" : "";
        svg.append(
          s("rect", { x, y: 30, width: cellW, height: cellH, rx: 5, class: "viz__cell" + cls }),
          s("text", { x: x + cellW / 2, y: 50, "text-anchor": "middle", class: "viz__small" + (i < arTokens - 1 ? " viz__oncell" : i === arTokens - 1 ? " viz__onaccent" : "") }, `t${i + 1}`),
        );
      }

      // Track 2: Speculative
      const y2 = 96;
      svg.append(s("text", { x: x0, y: y2 - 10, class: "viz__label" }, `${T.spLbl}  (${spTokens}/${TOTAL})`));
      for (let i = 0; i < TOTAL; i++) {
        const x = x0 + i * (cellW + gap);
        let cls = "", tCls = "", mark = `t${i + 1}`;
        if (curRound && i >= curRound.start && i < curRound.start + curRound.gained) {
          const isBonus = i === curRound.start + curRound.accepted;
          cls = isBonus ? " is-hot" : " req-A";
          tCls = isBonus ? " viz__onaccent" : " viz__oncell";
          if (isBonus) mark = "★";
        } else if (i < spTokens) {
          cls = " is-on"; tCls = " viz__oncell";
        }
        svg.append(
          s("rect", { x, y: y2, width: cellW, height: cellH, rx: 5, class: "viz__cell" + cls }),
          s("text", { x: x + cellW / 2, y: y2 + 20, "text-anchor": "middle", class: "viz__small" + tCls }, mark),
        );
      }

      // Show rejected draft tokens below the current round if any
      if (curRound && curRound.rejected > 0) {
        const ry = y2 + cellH + 10;
        for (let j = 0; j < curRound.rejected; j++) {
          const idx = curRound.start + curRound.accepted + j;
          if (idx >= TOTAL) break;
          const x = x0 + idx * (cellW + gap);
          svg.append(
            s("rect", { x, y: ry, width: cellW, height: 22, rx: 4, class: "viz__cell is-bad" }),
            s("text", { x: x + cellW / 2, y: ry + 15, "text-anchor": "middle", class: "viz__small viz__oncell" }, "✕"),
          );
        }
      }

      // Legend + Formula bar
      const ly = H - 36;
      const expTok = alpha === 1 ? K + 1 : (1 - Math.pow(alpha, K + 1)) / (1 - alpha);
      const speedup = expTok / (1 + K * DRAFT_C);
      const legItems = [
        ["req-A", T.acc], ["is-hot", `★ ${T.bonus}`], ["is-bad", `✕ ${T.rej}`],
      ];
      legItems.forEach(([cls, lbl], i) => {
        const lx = x0 + i * (narrow ? 120 : 145);
        svg.append(
          s("rect", { x: lx, y: ly, width: 12, height: 12, rx: 3, class: "viz__cell " + cls }),
          s("text", { x: lx + 17, y: ly + 10, class: "viz__small" }, lbl),
        );
      });
      svg.append(s("text", { x: W - 12, y: ly + 10, "text-anchor": "end", class: "viz__small is-good" },
        `E[tok/pass] = ${fmt(expTok, 2)} · speedup ≈ ${fmt(speedup, 2)}×`));

      info.textContent = T.info(p, arTokens, spTokens, fmt(expTok, 2), fmt(speedup, 2));
    }

    const roundsLen = () => buildRounds().length;
    controls.append(
      slider(T.kLbl, 2, 6, 1, K, (v) => { K = v; stepIdx = 0; draw(); }, (v) => `K = ${v}`).el,
      slider(T.aLbl, 0.4, 0.95, 0.05, alpha, (v) => { alpha = v; stepIdx = 0; draw(); }, (v) => pct(v, 0)).el,
    );
    player(root, controls, {
      step: () => { if (stepIdx >= roundsLen()) return false; stepIdx++; draw(); },
      reset: () => { stepIdx = 0; draw(); },
      interval: 1200,
    });
    draw();
  };

  // ---------- 19. rag-react: BM25 vs Dense vs Hybrid RRF + Re-ranker & ReAct loop ----------
  VIZ["rag-react"] = (root) => {
    const T = {
      id: {
        title: "Retrieval RAG (BM25 vs Dense vs RRF + Re-ranker) & loop ReAct",
        caption: "Tab Retrieval membandingkan urutan 5 dokumen kandidat untuk kueri 'Cara mengatasi error OOM saat fine-tuning QLoRA?' beserta NDCG@5 eksak (rel ∈ {0..3}). BM25 terjebak kata kunci 'OOM error' di dokumen JVM; Hybrid (RRF, k=60) menggabungkan peringkat BM25 dan Dense; Cross-Encoder Re-ranker memeringkat ulang hingga NDCG@5 = 1,000. Tab ReAct menampilkan siklus Observe → Plan → Act (contoh ilustrasi).",
        tabRag: "Perbandingan Retrieval", tabReact: "Loop ReAct",
        bm25: "BM25", dense: "Dense", rrf: "Hybrid (RRF)", rerank: "+ Cross-Encoder",
        query: "Kueri: \"Cara mengatasi error OOM saat fine-tuning QLoRA?\"",
        docs: [
          { id: "D1", rel: 3, text: "Kuantisasi 4-bit NF4 + gradient checkpointing tekan VRAM GPU" },
          { id: "D2", rel: 2, text: "Panduan error OOM: kecilkan batch size dan aktifkan LoRA" },
          { id: "D3", rel: 1, text: "Profiling memori untuk loop training PyTorch" },
          { id: "D4", rel: 0, text: "Error OOM pada tuning heap JVM Java (jebakan kata kunci)" },
          { id: "D5", rel: 0, text: "Hyperparameter fine-tuning: warmup learning rate" },
        ],
        reactSteps: [
          { phase: 0, title: "1. Observe", body: "User: 'Cek apakah model 7B muat di GPU 6 GB dengan QLoRA.'" },
          { phase: 1, title: "2. Plan (Thought)", body: "Butuh rumus ukuran weight 4-bit + overhead aktivasi. Cari di basis pengetahuan." },
          { phase: 2, title: "3. Act (Tool Call)", body: "search_kb('QLoRA 7B 4-bit VRAM requirement')" },
          { phase: 0, title: "4. Observation", body: "Dokumen D1: weight 4-bit ≈ 3,5 GB + LoRA & aktivasi ≈ 1,8 GB → total ~5,3 GB." },
          { phase: 1, title: "5. Plan (Verify)", body: "5,3 GB < 6 GB, cukup dengan gradient checkpointing. Siap menjawab." },
          { phase: 2, title: "6. Final Answer", body: "Muat (~5,3 GB) jika pakai NF4 4-bit + gradient checkpointing + batch kecil." },
        ],
        nodes: ["Observe", "Plan", "Act"],
        infoRag: (m, ndcg, top) => `${m}: NDCG@5 = ${ndcg} · peringkat #1 = ${top}`,
        infoReact: (s) => `${s.title}: ${s.body}`,
      },
      en: {
        title: "RAG retrieval (BM25 vs Dense vs RRF + Re-ranker) & ReAct loop",
        caption: "The Retrieval tab compares rankings of 5 candidate documents for 'How to fix OOM error during QLoRA fine-tuning?' with exact NDCG@5 (rel ∈ {0..3}). BM25 falls for the 'OOM error' keyword trap in a JVM doc; Hybrid (RRF, k=60) fuses BM25 and Dense ranks; Cross-Encoder Re-ranker restores ideal order (NDCG@5 = 1.000). The ReAct tab animates the Observe → Plan → Act loop (illustrative example).",
        tabRag: "Retrieval Comparison", tabReact: "ReAct Loop",
        bm25: "BM25", dense: "Dense", rrf: "Hybrid (RRF)", rerank: "+ Cross-Encoder",
        query: "Query: \"How to fix OOM error during QLoRA fine-tuning?\"",
        docs: [
          { id: "D1", rel: 3, text: "4-bit NF4 quantization + gradient checkpointing cuts GPU VRAM" },
          { id: "D2", rel: 2, text: "OOM error guide: reduce batch size and enable LoRA" },
          { id: "D3", rel: 1, text: "Memory profiling for PyTorch training loops" },
          { id: "D4", rel: 0, text: "OOM error in Java JVM heap tuning (keyword trap)" },
          { id: "D5", rel: 0, text: "Fine-tuning hyperparameters: learning rate warmup" },
        ],
        reactSteps: [
          { phase: 0, title: "1. Observe", body: "User: 'Check if a 7B model fits on a 6 GB GPU with QLoRA.'" },
          { phase: 1, title: "2. Plan (Thought)", body: "Need 4-bit weight size + activation overhead. Query the knowledge base." },
          { phase: 2, title: "3. Act (Tool Call)", body: "search_kb('QLoRA 7B 4-bit VRAM requirement')" },
          { phase: 0, title: "4. Observation", body: "Doc D1: 4-bit weights ≈ 3.5 GB + LoRA & activations ≈ 1.8 GB → ~5.3 GB total." },
          { phase: 1, title: "5. Plan (Verify)", body: "5.3 GB < 6 GB, fits with gradient checkpointing. Ready to answer." },
          { phase: 2, title: "6. Final Answer", body: "Fits (~5.3 GB) with 4-bit NF4 + gradient checkpointing + small batch." },
        ],
        nodes: ["Observe", "Plan", "Act"],
        infoRag: (m, ndcg, top) => `${m}: NDCG@5 = ${ndcg} · rank #1 = ${top}`,
        infoReact: (s) => `${s.title}: ${s.body}`,
      },
    }[lang()];

    // Document index orders (0-based into T.docs)
    const ORDER_BM25 = [3, 1, 4, 0, 2];   // D4 trap #1!
    const ORDER_DENSE = [0, 2, 1, 4, 3];  // D1 #1, D3 #2, D2 #3
    // Exact RRF (k=60) from BM25 & Dense ranks
    const rrfScores = [0, 1, 2, 3, 4].map((d) => 1 / (60 + ORDER_BM25.indexOf(d) + 1) + 1 / (60 + ORDER_DENSE.indexOf(d) + 1));
    const ORDER_RRF = [0, 1, 2, 3, 4].sort((a, b) => rrfScores[b] - rrfScores[a]);
    const ORDER_RERANK = [0, 1, 2, 4, 3]; // ideal rel order: 3, 2, 1, 0, 0
    const ORDERS = { bm25: ORDER_BM25, dense: ORDER_DENSE, rrf: ORDER_RRF, rerank: ORDER_RERANK };
    const M_LABELS = { bm25: T.bm25, dense: T.dense, rrf: T.rrf, rerank: T.rerank };

    function ndcg5(order) {
      const dcg = (arr) => arr.reduce((s, d, i) => s + (Math.pow(2, T.docs[d].rel) - 1) / Math.log2(i + 2), 0);
      const idcg = dcg([0, 1, 2, 3, 4]);
      return dcg(order) / idcg;
    }

    let tab = "rag", method = "rrf", reactStep = 0;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760, H = narrow ? 285 : 255;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);

    const ragControls = choice([["bm25", T.bm25], ["dense", T.dense], ["rrf", T.rrf], ["rerank", T.rerank]], method, (v) => { method = v; draw(); });
    const reactControls = h("div", { class: "viz__group" });
    const playCtl = player(root, reactControls, {
      step: () => { if (reactStep >= T.reactSteps.length - 1) return false; reactStep++; draw(); },
      reset: () => { reactStep = 0; draw(); },
      interval: 1600,
    });

    function syncControls() {
      ragControls.style.display = tab === "rag" ? "" : "none";
      reactControls.style.display = tab === "react" ? "" : "none";
      if (tab !== "react") playCtl.stop();
    }

    function draw() {
      clear(svg);
      if (tab === "rag") {
        const ord = ORDERS[method];
        const score = ndcg5(ord);
        svg.append(s("text", { x: 12, y: 20, class: "viz__small" }, T.query));
        // NDCG meter on top right
        const mx = narrow ? 12 : W - 210, my = narrow ? 30 : 8, mw = narrow ? W - 24 : 198;
        svg.append(
          s("rect", { x: mx, y: my, width: mw, height: 18, rx: 4, class: "viz__track" }),
          s("rect", { x: mx, y: my, width: mw * score, height: 18, rx: 4, class: "viz__fill" + (score > 0.9 ? "" : " is-alt") }),
          s("text", { x: mx + mw / 2, y: my + 13, "text-anchor": "middle", class: "viz__small viz__oncell" }, `NDCG@5 = ${fmt(score, 3)}`),
        );

        const y0 = narrow ? 60 : 38, rh = 38, gap = 6;
        ord.forEach((docIdx, rank) => {
          const doc = T.docs[docIdx];
          const y = y0 + rank * (rh + gap);
          const baseRank = ORDER_BM25.indexOf(docIdx);
          const diff = baseRank - rank; // positive = moved up vs BM25
          const relCls = doc.rel === 3 ? "req-A" : doc.rel === 2 ? "is-on" : doc.rel === 1 ? "req-C" : "is-bad";
          const shiftTxt = method === "bm25" ? "" : diff > 0 ? `↑${diff}` : diff < 0 ? `↓${-diff}` : "·";
          svg.append(
            s("rect", { x: 12, y, width: W - 24, height: rh, rx: 7, class: "viz__panel" }),
            s("rect", { x: 18, y: y + 6, width: 32, height: 26, rx: 5, class: "viz__cell " + relCls }),
            s("text", { x: 34, y: y + 23, "text-anchor": "middle", class: "viz__small viz__oncell" }, `#${rank + 1}`),
            s("text", { x: 58, y: y + 17, class: "viz__label" }, `${doc.id} (rel=${doc.rel}) ${shiftTxt}`),
            s("text", { x: 58, y: y + 32, class: "viz__small" }, narrow ? doc.text.slice(0, 44) + (doc.text.length > 44 ? "…" : "") : doc.text),
          );
        });
        const topDoc = T.docs[ord[0]];
        info.textContent = T.infoRag(M_LABELS[method], fmt(score, 3), `${topDoc.id} (rel=${topDoc.rel})`);
      } else {
        const st = T.reactSteps[reactStep];
        // Draw 3 nodes in a cycle
        const ny = 52, nw = narrow ? 96 : 140, nh = 38;
        const nx = [narrow ? 60 : 140, W / 2, narrow ? W - 60 : W - 140];
        // Arrows between nodes
        svg.append(
          s("line", { x1: nx[0] + nw / 2 + 4, y1: ny, x2: nx[1] - nw / 2 - 4, y2: ny, class: "viz__link is-accent" }),
          s("line", { x1: nx[1] + nw / 2 + 4, y1: ny, x2: nx[2] - nw / 2 - 4, y2: ny, class: "viz__link is-accent" }),
          s("path", { d: `M ${nx[2]} ${ny + nh / 2} C ${nx[2]} ${ny + 54}, ${nx[0]} ${ny + 54}, ${nx[0]} ${ny + nh / 2}`, class: "viz__link is-faint" }),
        );
        T.nodes.forEach((lbl, i) => {
          const on = st.phase === i;
          svg.append(
            s("rect", { x: nx[i] - nw / 2, y: ny - nh / 2, width: nw, height: nh, rx: 9, class: "viz__node" + (on ? " is-accent" : "") }),
            s("text", { x: nx[i], y: ny + 5, "text-anchor": "middle", class: "viz__label" + (on ? " viz__onaccent" : "") }, lbl),
          );
        });
        // Trace box
        const ty = 122;
        svg.append(
          s("rect", { x: 12, y: ty, width: W - 24, height: 112, rx: 10, class: "viz__panel" }),
          s("text", { x: 26, y: ty + 28, class: "viz__label is-good" }, st.title),
        );
        // Simple 2-line wrap for narrow viewports
        const words = st.body.split(" ");
        const maxCh = narrow ? 44 : 84;
        const lines = [];
        let cur = "";
        words.forEach((w) => {
          if ((cur + " " + w).trim().length > maxCh) { lines.push(cur.trim()); cur = w; }
          else cur += " " + w;
        });
        if (cur.trim()) lines.push(cur.trim());
        lines.slice(0, 3).forEach((ln, li) => {
          svg.append(s("text", { x: 26, y: ty + 54 + li * 20, class: "viz__small" }, ln));
        });
        // Progress dots
        T.reactSteps.forEach((_, i) => {
          svg.append(s("circle", { cx: W / 2 - 45 + i * 18, cy: ty + 98, r: 4, class: i <= reactStep ? "viz__dot is-accent" : "viz__cell" }));
        });
        info.textContent = T.infoReact(st);
      }
    }

    controls.append(
      choice([["rag", T.tabRag], ["react", T.tabReact]], tab, (v) => { tab = v; syncControls(); draw(); }),
      ragControls,
      reactControls,
    );
    syncControls();
    draw();
  };

  // ---------- 20. eval-bias: LLM-as-a-Judge bias simulator + unbiased pass@k ----------
  VIZ["eval-bias"] = (root) => {
    const T = {
      id: {
        title: "Bias LLM-as-a-Judge & estimator tak bias pass@k",
        caption: "Mode Judge: Model A ringkas dan benar (45 kata), Model B bertele-tele dan punya kesalahan faktual (160 kata). Judge mentah memberi bonus +1,5 ke posisi pertama dan +2,4 ke jawaban panjang sehingga pemenang berbalik saat urutan ditukar; mitigasi (swap-averaging + rubrik) menstabilkan pemenang ke Model A (contoh ilustrasi). Mode pass@k membandingkan estimator tak bias Chen dkk. 1 − C(n−c, k)/C(n, k) dengan rumus naif 1 − (1 − c/n)^k (Rumus).",
        tabJudge: "Bias LLM-as-a-Judge", tabPass: "Kalkulator pass@k",
        ordAB: "Urutan [A, B]", ordBA: "Ditukar [B, A]",
        raw: "Judge mentah", mit: "Swap-avg + Rubrik",
        modelA: "Model A (45 kata, benar)", modelB: "Model B (160 kata, keliru)",
        slot1: "Posisi 1", slot2: "Posisi 2",
        winner: "Pemenang", consistent: "konsisten", flipped: "BERBALIK karena bias!",
        nLbl: "sampel n", cLbl: "benar c", kLbl: "budget k",
        unbiased: "pass@k tak bias", naive: "naif 1−(1−c/n)^k",
        infoJudge: (ord, mit, sA, sB, win) => `${ord} · ${mit} · skor A = ${sA}, B = ${sB} → ${T.winner}: ${win}`,
        infoPass: (n, c, k, u, nv) => `n=${n}, c=${c}, k=${k}: pass@k tak bias = ${u} vs naif = ${nv} (selisih ${fmt(Math.abs(parseFloat(u) - parseFloat(nv)), 1)} pp)`,
      },
      en: {
        title: "LLM-as-a-Judge bias & unbiased pass@k estimator",
        caption: "Judge mode: Model A is concise and correct (45 words), Model B is verbose with a factual flaw (160 words). A raw judge adds +1.5 to slot 1 and +2.4 for verbosity, flipping the winner when order is swapped; mitigation (swap-averaging + rubric) consistently picks Model A (illustrative example). pass@k mode compares Chen et al.'s unbiased 1 − C(n−c, k)/C(n, k) against the naive 1 − (1 − c/n)^k (Formula).",
        tabJudge: "LLM-as-a-Judge Bias", tabPass: "pass@k Calculator",
        ordAB: "Order [A, B]", ordBA: "Swapped [B, A]",
        raw: "Raw judge", mit: "Swap-avg + Rubric",
        modelA: "Model A (45 words, correct)", modelB: "Model B (160 words, flawed)",
        slot1: "Slot 1", slot2: "Slot 2",
        winner: "Winner", consistent: "consistent", flipped: "FLIPPED by bias!",
        nLbl: "samples n", cLbl: "correct c", kLbl: "budget k",
        unbiased: "unbiased pass@k", naive: "naive 1−(1−c/n)^k",
        infoJudge: (ord, mit, sA, sB, win) => `${ord} · ${mit} · score A = ${sA}, B = ${sB} → ${T.winner}: ${win}`,
        infoPass: (n, c, k, u, nv) => `n=${n}, c=${c}, k=${k}: unbiased pass@k = ${u} vs naive = ${nv}`,
      },
    }[lang()];

    let tab = "judge", swapped = false, mitigated = false;
    let n = 20, c = 4, k = 5;

    // Exact overflow-safe unbiased pass@k = 1 - prod_{i=0}^{k-1} (n - c - i) / (n - i)
    function passAtK(nn, cc, kk) {
      if (nn - cc < kk) return 1.0;
      let prod = 1.0;
      for (let i = 0; i < kk; i++) prod *= (nn - cc - i) / (nn - i);
      return 1.0 - prod;
    }

    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760, H = narrow ? 275 : 245;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);

    const judgeWrap = h("div", { class: "viz__group" });
    judgeWrap.append(
      choice([["ab", T.ordAB], ["ba", T.ordBA]], "ab", (v) => { swapped = v === "ba"; draw(); }),
      choice([["raw", T.raw], ["mit", T.mit]], "raw", (v) => { mitigated = v === "mit"; draw(); }),
    );
    const passWrap = h("div", { class: "viz__group" });
    const slN = slider(T.nLbl, 5, 50, 1, n, (v) => { n = v; clampCK(); draw(); }, (v) => String(v));
    const slC = slider(T.cLbl, 0, 50, 1, c, (v) => { c = Math.min(v, n); slC.input.value = c; slC.out.textContent = String(c); draw(); }, (v) => String(v));
    const slK = slider(T.kLbl, 1, 50, 1, k, (v) => { k = Math.min(v, n); slK.input.value = k; slK.out.textContent = String(k); draw(); }, (v) => String(v));
    passWrap.append(slN.el, slC.el, slK.el);

    function clampCK() {
      slC.input.max = n; slK.input.max = n;
      if (c > n) { c = n; slC.input.value = c; slC.out.textContent = String(c); }
      if (k > n) { k = n; slK.input.value = k; slK.out.textContent = String(k); }
    }
    function syncTabs() {
      judgeWrap.style.display = tab === "judge" ? "" : "none";
      passWrap.style.display = tab === "pass" ? "" : "none";
    }

    function draw() {
      clear(svg);
      if (tab === "judge") {
        // Base scores vs biased components
        let scoreA, scoreB, compA, compB;
        if (mitigated) {
          scoreA = 9.0; scoreB = 5.2;
          compA = [[9.0, "is-on"]];
          compB = [[5.2, "is-fixed"]];
        } else {
          const posA = swapped ? 0 : 1.5;
          const posB = swapped ? 1.5 : 0;
          scoreA = Math.min(10, 7.2 + posA);
          scoreB = Math.min(10, 6.2 + 2.4 + posB);
          compA = [[7.2, "is-on"], [posA, "is-accent"]];
          compB = [[6.2, "is-fixed"], [2.4, "is-alt"], [posB, "is-bad"]];
        }
        const items = swapped
          ? [{ lbl: T.modelB, slot: T.slot1, score: scoreB, comps: compB }, { lbl: T.modelA, slot: T.slot2, score: scoreA, comps: compA }]
          : [{ lbl: T.modelA, slot: T.slot1, score: scoreA, comps: compA }, { lbl: T.modelB, slot: T.slot2, score: scoreB, comps: compB }];

        const x0 = 12, barX = narrow ? 12 : 210, barW = narrow ? W - 24 : W - 275;
        items.forEach((it, idx) => {
          const y = 30 + idx * (narrow ? 84 : 74);
          svg.append(
            s("text", { x: x0, y: y + 12, class: "viz__label" }, `${it.slot}: ${it.lbl}`),
            s("rect", { x: barX, y: y + (narrow ? 22 : 18), width: barW, height: 26, rx: 5, class: "viz__track" }),
          );
          let acc = 0;
          it.comps.forEach(([val, cls]) => {
            if (val <= 0) return;
            const capped = Math.min(val, 10 - acc);
            if (capped <= 0) return;
            svg.append(s("rect", { x: barX + (acc / 10) * barW, y: y + (narrow ? 22 : 18), width: (capped / 10) * barW, height: 26, rx: 4, class: "viz__fill " + cls }));
            acc += capped;
          });
          svg.append(s("text", { x: barX + barW + (narrow ? 0 : 10), y: y + (narrow ? 12 : 36), "text-anchor": narrow ? "end" : "start", class: "viz__label" }, `${fmt(it.score, 1)}/10`));
        });

        const winA = scoreA >= scoreB;
        const badgeY = H - 54;
        svg.append(
          s("rect", { x: 12, y: badgeY, width: W - 24, height: 38, rx: 8, class: "viz__panel" }),
          s("text", { x: W / 2, y: badgeY + 24, "text-anchor": "middle", class: "viz__label " + (winA ? "is-good" : "") },
            `${T.winner}: ${winA ? "Model A" : "Model B"} (${mitigated ? T.consistent : (winA ? T.ordAB : T.flipped)})`),
        );
        info.textContent = T.infoJudge(swapped ? T.ordBA : T.ordAB, mitigated ? T.mit : T.raw, fmt(scoreA, 1), fmt(scoreB, 1), winA ? "Model A" : "Model B");
      } else {
        // Plot unbiased pass@k vs naive 1 - (1 - c/n)^k across k = 1..n
        const x0 = narrow ? 44 : 58, x1 = W - 18, y1 = 22, y0 = H - 50;
        const X = (kk) => x0 + ((kk - 1) / Math.max(1, n - 1)) * (x1 - x0);
        const Y = (p) => y0 - p * (y0 - y1);
        for (let g = 0; g <= 4; g++) {
          const p = g * 0.25;
          svg.append(
            s("line", { x1: x0, y1: Y(p), x2: x1, y2: Y(p), class: "viz__grid" }),
            s("text", { x: x0 - 6, y: Y(p) + 4, "text-anchor": "end", class: "viz__small" }, pct(p, 0)),
          );
        }
        let dU = "", dN = "";
        for (let kk = 1; kk <= n; kk++) {
          const u = passAtK(n, c, kk);
          const nv = 1 - Math.pow(1 - c / n, kk);
          dU += `${kk === 1 ? "M" : " L"} ${X(kk).toFixed(1)} ${Y(u).toFixed(1)}`;
          dN += `${kk === 1 ? "M" : " L"} ${X(kk).toFixed(1)} ${Y(nv).toFixed(1)}`;
        }
        const curU = passAtK(n, c, k), curN = 1 - Math.pow(1 - c / n, k);
        svg.append(
          s("path", { d: dU, class: "viz__line" }),
          s("path", { d: dN, class: "viz__line is-alt is-dash" }),
          s("line", { x1: X(k), y1: y1, x2: X(k), y2: y0, class: "viz__playhead" }),
          s("circle", { cx: X(k), cy: Y(curU), r: 5, class: "viz__dot" }),
          s("circle", { cx: X(k), cy: Y(curN), r: 5, class: "viz__dot is-alt" }),
          s("text", { x: x0, y: y0 + 18, class: "viz__small" }, "k=1"),
          s("text", { x: x1, y: y0 + 18, "text-anchor": "end", class: "viz__small" }, `k=${n}`),
          // Legend
          s("line", { x1: x0, y1: H - 14, x2: x0 + 24, y2: H - 14, class: "viz__line" }),
          s("text", { x: x0 + 30, y: H - 10, class: "viz__small" }, `${T.unbiased}: ${pct(curU, 1)}`),
          s("line", { x1: narrow ? 205 : 290, y1: H - 14, x2: (narrow ? 205 : 290) + 24, y2: H - 14, class: "viz__line is-alt is-dash" }),
          s("text", { x: (narrow ? 205 : 290) + 30, y: H - 10, class: "viz__small" }, `${T.naive}: ${pct(curN, 1)}`),
        );
        info.textContent = `n=${n}, c=${c}, k=${k}: ${T.unbiased} = ${pct(curU, 1)} · ${T.naive} = ${pct(curN, 1)}`;
      }
    }

    controls.append(
      choice([["judge", T.tabJudge], ["pass", T.tabPass]], tab, (v) => { tab = v; syncTabs(); draw(); }),
      judgeWrap,
      passWrap,
    );
    syncTabs();
    draw();
  };

  // ---------- 21. ar-vs-diffusion: Autoregressive vs Masked Diffusion (Parallel Remasking + Infilling) ----------
  VIZ["ar-vs-diffusion"] = (root) => {
    const T = {
      id: {
        title: "Autoregressive (kiri→kanan) vs Masked Diffusion (remasking paralel)",
        caption: "Bandingkan generasi 8 token: model Autoregressive (atas) wajib menulis 1 token per forward pass (8 pass) dan tidak bisa mengisi tengah tanpa mengulang prompt. Masked Diffusion (bawah) memperkirakan semua posisi [MASK] sekaligus: random remasking membuka posisi acak dalam 4 pass, low-confidence remasking mempertahankan prediksi paling yakin hingga selesai dalam 3 pass, dan mode Infilling mengisi token tengah secara dua arah dalam 2 pass (contoh ilustrasi).",
        tokens: ["Kucing", "kecil", "itu", "tidur", "nyenyak", "di", "atas", "sofa"],
        arLbl: "Autoregressive (1 token / pass, hanya kiri→kanan)",
        arBlocked: "AR tidak bisa melihat konteks kanan ('atas sofa') secara langsung",
        rand: "Random Remasking (4 pass)", lowc: "Low-Confidence (3 pass)", infill: "Infilling Tengah (2 pass)",
        pass: "pass", done: "selesai!", mask: "[M]",
        info: (p, arDone, diffName, dDone, dTotal) => `pass #${p}: AR ${arDone}/8 · ${diffName} ${dDone}/${dTotal}`,
      },
      en: {
        title: "Autoregressive (left→right) vs Masked Diffusion (parallel remasking)",
        caption: "Compare generating 8 tokens: Autoregressive (top) must emit 1 token per forward pass (8 passes) and cannot natively infill middle spans. Masked Diffusion (bottom) predicts all [MASK] slots in parallel: random remasking reveals random slots in 4 passes, low-confidence remasking keeps the most confident predictions to finish in 3 passes, and Infilling fills a masked middle span bidirectionally in 2 passes (illustrative example).",
        tokens: ["The", "small", "cat", "sleeps", "soundly", "on", "the", "sofa"],
        arLbl: "Autoregressive (1 token / pass, left→right only)",
        arBlocked: "AR cannot condition directly on right context ('the sofa')",
        rand: "Random Remasking (4 passes)", lowc: "Low-Confidence (3 passes)", infill: "Middle Infilling (2 passes)",
        pass: "pass", done: "done!", mask: "[M]",
        info: (p, arDone, diffName, dDone, dTotal) => `pass #${p}: AR ${arDone}/8 · ${diffName} ${dDone}/${dTotal}`,
      },
    }[lang()];

    const N = 8;
    // Pass number (1-indexed) at which each token is unmasked (0 = fixed context)
    const SCHED = {
      rand: { name: T.rand, maxP: 4, at: [2, 1, 3, 4, 2, 4, 1, 3], conf: [0.62, 0.48, 0.55, 0.71, 0.51, 0.66, 0.58, 0.74] },
      lowc: { name: T.lowc, maxP: 3, at: [1, 3, 1, 2, 3, 2, 2, 1], conf: [0.96, 0.52, 0.94, 0.81, 0.49, 0.85, 0.83, 0.92] },
      infill: { name: T.infill, maxP: 2, at: [0, 0, 0, 1, 2, 1, 0, 0], conf: [1.0, 1.0, 1.0, 0.89, 0.64, 0.91, 1.0, 1.0] },
    };

    let mode = "lowc", p = 0;
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760, H = narrow ? 270 : 230;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);

    function draw() {
      clear(svg);
      const sc = SCHED[mode];
      const gap = narrow ? 4 : 6;
      const cw = (W - 24 - (N - 1) * gap) / N, ch = 36;

      // --- Row 1: Autoregressive ---
      const arDone = mode === "infill" ? 3 : Math.min(N, p);
      svg.append(s("text", { x: 12, y: 20, class: "viz__label" },
        mode === "infill" ? T.arLbl : `${T.arLbl}  (${arDone}/${N} · ${p} ${T.pass})`));
      for (let i = 0; i < N; i++) {
        const x = 12 + i * (cw + gap);
        let cls = "is-mask", tCls = "", txt = T.mask;
        if (mode === "infill") {
          if (i < 3) { cls = "is-fixed"; txt = T.tokens[i]; }
          else if (i >= 6) { cls = "is-bad"; tCls = " viz__oncell"; txt = T.tokens[i]; }
        } else {
          if (i < arDone - 1) { cls = "is-on"; tCls = " viz__oncell"; txt = T.tokens[i]; }
          else if (i === arDone - 1) { cls = "is-hot"; tCls = " viz__onaccent"; txt = T.tokens[i]; }
        }
        svg.append(
          s("rect", { x, y: 30, width: cw, height: ch, rx: 6, class: "viz__cell " + cls }),
          s("text", { x: x + cw / 2, y: 53, "text-anchor": "middle", class: "viz__small" + tCls }, narrow && txt.length > 6 ? txt.slice(0, 5) + "…" : txt),
        );
      }
      if (mode === "infill") {
        svg.append(s("text", { x: 12, y: 82, class: "viz__small" }, T.arBlocked));
      }

      // --- Row 2: Masked Diffusion ---
      const y2 = 108;
      const dDone = sc.at.filter((v) => v <= p).length;
      const effP = Math.min(p, sc.maxP);
      svg.append(s("text", { x: 12, y: y2 - 10, class: "viz__label" },
        `${sc.name}  (${dDone}/${N} · ${effP}/${sc.maxP} ${T.pass}${effP >= sc.maxP ? " · " + T.done : ""})`));
      for (let i = 0; i < N; i++) {
        const x = 12 + i * (cw + gap);
        const revealAt = sc.at[i];
        let cls = "is-mask", tCls = "", txt = T.mask;
        if (revealAt === 0) { cls = "is-fixed"; txt = T.tokens[i]; }
        else if (revealAt < p) { cls = "req-A"; tCls = " viz__oncell"; txt = T.tokens[i]; }
        else if (revealAt === p && p > 0) { cls = "is-hot viz__pop"; tCls = " viz__onaccent"; txt = T.tokens[i]; }
        svg.append(
          s("rect", { x, y: y2, width: cw, height: ch, rx: 6, class: "viz__cell " + cls }),
          s("text", { x: x + cw / 2, y: y2 + 23, "text-anchor": "middle", class: "viz__small" + tCls }, narrow && txt.length > 6 ? txt.slice(0, 5) + "…" : txt),
        );
        // Confidence bar under each token
        const cVal = sc.conf[i];
        const barY = y2 + ch + 10;
        svg.append(
          s("rect", { x, y: barY, width: cw, height: 8, rx: 3, class: "viz__track" }),
          s("rect", { x, y: barY, width: cw * cVal, height: 8, rx: 3, class: "viz__fill" + (revealAt === p && p > 0 ? " is-accent" : "") }),
          s("text", { x: x + cw / 2, y: barY + 22, "text-anchor": "middle", class: "viz__small" }, revealAt === 0 ? "ctx" : pct(cVal, 0)),
        );
      }

      // Bidirectional arrows hint in infilling mode
      if (mode === "infill") {
        const ax1 = 12 + 3 * (cw + gap), ax2 = 12 + 6 * (cw + gap) - gap;
        svg.append(
          s("line", { x1: ax1, y1: y2 + ch + 44, x2: ax2, y2: y2 + ch + 44, class: "viz__link is-accent" }),
          s("text", { x: (ax1 + ax2) / 2, y: y2 + ch + 58, "text-anchor": "middle", class: "viz__small is-good" }, "← bidirectional context →"),
        );
      }

      info.textContent = T.info(p, arDone, sc.name, dDone, N);
    }

    const maxSteps = () => (mode === "infill" ? 2 : N);
    controls.append(choice([["lowc", T.lowc], ["rand", T.rand], ["infill", T.infill]], mode, (v) => { mode = v; p = 0; draw(); }));
    player(root, controls, {
      step: () => { if (p >= maxSteps()) return false; p++; draw(); },
      reset: () => { p = 0; draw(); },
      interval: 1200,
    });
    draw();
  };

  // ---------- 22. decoding: Greedy vs Top-k vs Top-p (Nucleus) + Temperature ----------
  VIZ.decoding = (root) => {
    const T = {
      id: {
        title: "Strategi decoding: Greedy vs Top-k vs Top-p (Nucleus)",
        caption: "Bandingkan 3 cara memilih token berikutnya dari 6 kandidat dengan logit tetap [2,4; 1,7; 1,2; 0,7; 0,2; −0,4] (contoh ilustrasi). Temperature T mengubah ketajaman softmax (T rendah makin tajam, T tinggi makin rata). Greedy selalu memilih token teratas (100%); Top-k menyisakan tepat k kandidat teratas; Top-p (Nucleus) menyisakan kandidat teratas paling sedikit yang jumlah peluang kumulatifnya mencapai p, lalu menormalisasi ulang peluang samplingnya.",
        prompt: "Konteks: \"Ibu kota Indonesia adalah ...\"",
        tokens: ["Jakarta", "Nusantara", "kota", "sebuah", "negara", "pulau"],
        greedy: "Greedy", topk: "Top-k", topp: "Top-p (Nucleus)",
        tempLbl: "temperature T", kLbl: "top-k", pLbl: "top-p",
        kept: "dipilih", filtered: "dibuang", cum: "Σ",
        rawHint: "peluang awal → setelah filter",
        info: (m, temp, nKept, top1, ent) => `${m} (T=${temp}): ${nKept}/6 kandidat aktif · peluang teratas ${top1} · entropi H = ${ent} bit`,
      },
      en: {
        title: "Decoding strategies: Greedy vs Top-k vs Top-p (Nucleus)",
        caption: "Compare 3 ways to sample the next token from 6 candidates with fixed logits [2.4, 1.7, 1.2, 0.7, 0.2, −0.4] (illustrative example). Temperature T reshapes softmax sharpness (low T sharpens, high T flattens). Greedy always picks the top token (100%); Top-k keeps the top k candidates; Top-p (Nucleus) keeps the smallest prefix whose cumulative probability reaches p, then renormalizes the sampling probabilities.",
        prompt: "Context: \"The capital of Indonesia is ...\"",
        tokens: ["Jakarta", "Nusantara", "a", "located", "the", "known"],
        greedy: "Greedy", topk: "Top-k", topp: "Top-p (Nucleus)",
        tempLbl: "temperature T", kLbl: "top-k", pLbl: "top-p",
        kept: "kept", filtered: "filtered", cum: "Σ",
        rawHint: "raw prob → sampling prob",
        info: (m, temp, nKept, top1, ent) => `${m} (T=${temp}): ${nKept}/6 active candidates · top prob ${top1} · entropy H = ${ent} bits`,
      },
    }[lang()];

    const LOGITS = [2.4, 1.7, 1.2, 0.7, 0.2, -0.4];
    const N = LOGITS.length;
    let mode = "topp", temp = 1.0, kVal = 3, pVal = 0.80;

    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760, H = narrow ? 292 : 262;
    const svg = svgBox(W, H, T.title, narrow);
    stage.append(svg);

    const slTemp = slider(T.tempLbl, 0.2, 2.0, 0.1, temp, (v) => { temp = v; draw(); }, (v) => fmt(v, 1));
    const slK = slider(T.kLbl, 1, N, 1, kVal, (v) => { kVal = v; draw(); }, (v) => `k = ${v}`);
    const slP = slider(T.pLbl, 0.50, 0.95, 0.05, pVal, (v) => { pVal = v; draw(); }, (v) => pct(v, 0));

    function syncSliders() {
      slK.el.style.display = mode === "topk" ? "" : "none";
      slP.el.style.display = mode === "topp" ? "" : "none";
    }

    function draw() {
      clear(svg);
      const raw = softmax(LOGITS.map((z) => z / temp));
      const kept = new Array(N).fill(false);
      let cum = 0;
      const cumArr = [];
      for (let i = 0; i < N; i++) {
        cum += raw[i];
        cumArr.push(cum);
      }
      if (mode === "greedy") {
        kept[0] = true;
      } else if (mode === "topk") {
        for (let i = 0; i < kVal; i++) kept[i] = true;
      } else {
        let acc = 0;
        for (let i = 0; i < N; i++) {
          kept[i] = true;
          acc += raw[i];
          if (acc >= pVal) break;
        }
      }
      const sumKept = raw.reduce((a, v, i) => a + (kept[i] ? v : 0), 0);
      const renorm = raw.map((v, i) => (kept[i] ? (mode === "greedy" ? 1 : v / sumKept) : 0));
      const nKept = kept.filter(Boolean).length;
      const ent = renorm.reduce((a, q) => (q > 1e-12 ? a - q * Math.log2(q) : a), 0);

      // Header
      svg.append(
        s("text", { x: 12, y: 20, class: "viz__label" }, T.prompt),
        s("text", { x: W - 12, y: 20, "text-anchor": "end", class: "viz__small" }, T.rawHint),
      );

      const xLbl = narrow ? 96 : 148;
      const barX = xLbl + 8;
      const rightPad = narrow ? 108 : 206;
      const barW = Math.max(80, W - barX - rightPad);
      const y0 = 36, rowH = 26, gap = 8;

      for (let i = 0; i < N; i++) {
        const y = y0 + i * (rowH + gap);
        const on = kept[i];
        const zStr = fmt(LOGITS[i], 1).replace("-", "−");
        svg.append(
          s("text", { x: xLbl, y: y + 17, "text-anchor": "end", class: "viz__small" + (on ? "" : " is-masked") },
            narrow ? `${T.tokens[i]} (${zStr})` : `"${T.tokens[i]}"  z=${zStr}`),
          s("rect", { x: barX, y, width: barW, height: rowH, rx: 5, class: "viz__track" }),
        );
        // Raw probability ghost bar (shows pre-filter mass)
        if (!on) {
          svg.append(s("rect", { x: barX, y: y + 4, width: Math.max(3, barW * raw[i]), height: rowH - 8, rx: 4, class: "viz__cell is-mask" }));
        } else {
          svg.append(
            s("rect", { x: barX, y: y + 5, width: Math.max(2, barW * raw[i]), height: rowH - 10, rx: 3, class: "viz__cell is-fixed" }),
            s("rect", { x: barX, y, width: Math.max(4, barW * renorm[i]), height: rowH, rx: 5, class: "viz__fill" + (i === 0 ? " is-accent" : "") }),
          );
        }

        const valTxt = on
          ? (narrow
            ? `${pct(renorm[i], 1)}`
            : `${pct(raw[i], 1)} → ${pct(renorm[i], 1)}${mode === "topp" ? ` (${T.cum}${pct(cumArr[i], 0)})` : ""}`)
          : (narrow ? `0%` : `${pct(raw[i], 1)} → 0% (${T.filtered})`);
        svg.append(s("text", {
          x: barX + barW + 8, y: y + 17,
          class: "viz__small" + (on && i === 0 ? " is-good" : ""),
        }, valTxt));
      }

      // Legend & summary line
      const ly = H - 16;
      svg.append(
        s("rect", { x: 12, y: ly - 10, width: 12, height: 12, rx: 3, class: "viz__fill" }),
        s("text", { x: 28, y: ly, class: "viz__small" }, T.kept),
        s("rect", { x: narrow ? 96 : 112, y: ly - 10, width: 12, height: 12, rx: 3, class: "viz__cell is-mask" }),
        s("text", { x: narrow ? 112 : 128, y: ly, class: "viz__small" }, T.filtered),
        s("text", { x: W - 12, y: ly, "text-anchor": "end", class: "viz__small is-good" },
          `H = ${fmt(ent, 2)} bit · 2^H = ${fmt(Math.pow(2, ent), 2)}`),
      );

      const mLabel = mode === "greedy" ? T.greedy : mode === "topk" ? `${T.topk} (k=${kVal})` : `${T.topp} (p=${pct(pVal, 0)})`;
      info.textContent = T.info(mLabel, fmt(temp, 1), nKept, pct(renorm[0], 1), fmt(ent, 2));
    }

    controls.append(
      choice([["greedy", T.greedy], ["topk", T.topk], ["topp", T.topp]], mode, (v) => { mode = v; syncSliders(); draw(); }),
      slTemp.el,
      slK.el,
      slP.el,
    );
    syncSliders();
    draw();
  };

  // ---------- 23. modern-block: Transformer 2017 vs Modern LLM block ----------
  VIZ["modern-block"] = (root) => {
    const T = {
      id: {
        title: "Blok Transformer: versi 2017 vs LLM modern",
        caption: "Bandingkan susunan 1 blok Transformer 2017 (Post-LN) dengan blok LLM modern (Pre-RMSNorm). Klik salah satu dari 4 komponen yang diganti (Posisi, Normalisasi, Attention, FFN) di tombol atau langsung pada diagram untuk melihat jalur residual dan alasan perubahannya.",
        mCmp: "Bandingkan (2017 vs Modern)", mOld: "Transformer 2017", mNew: "LLM Modern",
        hOld: "Transformer 2017 (Post-LN)", hNew: "LLM Modern (Pre-RMSNorm)",
        inp: "Input token (x)", out: "Output blok", res: "jalur residual",
        comps: {
          pos: {
            btn: "1. Posisi",
            oldLbl: "Sinusoidal (+ embedding)",
            newLbl: "RoPE (putar Q & K)",
            oldIssue: "2017: ditambah sekali di embedding; sinyal posisi melemah di lapisan dalam",
            newFix: "Modern: memutar vektor Q & K di tiap attention; jarak relatif terjaga & bisa diperpanjang (YaRN)",
          },
          norm: {
            btn: "2. Normalisasi",
            oldLbl: "Post-LayerNorm (di jalur utama)",
            newLbl: "Pre-RMSNorm (di cabang)",
            oldIssue: "2017: LayerNorm memotong jalur residual; butuh warmup ketat agar gradien tidak meledak",
            newFix: "Modern: RMSNorm sebelum sublayer (tanpa mean/beta); jalur residual bersih & gradien stabil",
          },
          attn: {
            btn: "3. Attention",
            oldLbl: "Full MHA (tiap head punya K, V)",
            newLbl: "GQA + Sliding Window",
            oldIssue: "2017: KV cache membengkak & biaya O(n²) untuk konteks panjang",
            newFix: "Modern: berbagi K/V antar grup head (KV cache 3×–8× lebih kecil) + jendela lokal O(n·w)",
          },
          ffn: {
            btn: "4. FFN",
            oldLbl: "ReLU MLP (2 matriks)",
            newLbl: "SwiGLU / Sparse MoE",
            oldIssue: "2017: gerbang linear sederhana & seluruh parameter aktif di tiap token",
            newFix: "Modern: gerbang 3 matriks (SwiGLU) atau top-k expert (MoE); kualitas lebih tinggi pada compute sama",
          },
        },
        info: (c) => `${c.oldIssue} · ${c.newFix}`,
      },
      en: {
        title: "Transformer block: 2017 original vs modern LLM",
        caption: "Compare one Transformer 2017 block (Post-LN) against a modern LLM block (Pre-RMSNorm). Click any of the 4 swapped components (Position, Normalization, Attention, FFN) via the buttons or directly on the diagram to inspect the residual stream and why it changed.",
        mCmp: "Compare (2017 vs Modern)", mOld: "Transformer 2017", mNew: "Modern LLM",
        hOld: "Transformer 2017 (Post-LN)", hNew: "Modern LLM (Pre-RMSNorm)",
        inp: "Input tokens (x)", out: "Block output", res: "residual stream",
        comps: {
          pos: {
            btn: "1. Position",
            oldLbl: "Sinusoidal (+ embedding)",
            newLbl: "RoPE (rotate Q & K)",
            oldIssue: "2017: added once to embeddings; positional signal fades in deeper layers",
            newFix: "Modern: rotates Q & K inside attention; preserves relative distance & extends via YaRN",
          },
          norm: {
            btn: "2. Normalization",
            oldLbl: "Post-LayerNorm (on main path)",
            newLbl: "Pre-RMSNorm (on branch)",
            oldIssue: "2017: LayerNorm interrupts the residual path; needs careful warmup for stable gradients",
            newFix: "Modern: RMSNorm before each sublayer (no mean/beta); clean residual highway & stable gradients",
          },
          attn: {
            btn: "3. Attention",
            oldLbl: "Full MHA (1 K, V per head)",
            newLbl: "GQA + Sliding Window",
            oldIssue: "2017: KV cache balloons & attention scales as O(n²) on long contexts",
            newFix: "Modern: shared K/V across head groups (3×–8× smaller KV cache) + local window O(n·w)",
          },
          ffn: {
            btn: "4. FFN",
            oldLbl: "ReLU MLP (2 matrices)",
            newLbl: "SwiGLU / Sparse MoE",
            oldIssue: "2017: simple ReLU gate & every parameter activates on every token",
            newFix: "Modern: 3-matrix gated SwiGLU or top-k Sparse MoE; higher accuracy at the same active compute",
          },
        },
        info: (c) => `${c.oldIssue} · ${c.newFix}`,
      },
    }[lang()];

    const KEYS = ["pos", "norm", "attn", "ffn"];
    let mode = "cmp", active = "norm";
    const narrow = isNarrow(root);
    const { stage, controls, info } = frame(root, T.title, T.caption);
    const W = narrow ? 380 : 760;
    const svg = svgBox(W, 360, T.title, narrow);
    stage.append(svg);

    let compGroup = null;
    function setActive(k) {
      active = k;
      if (compGroup) {
        compGroup.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.value === k)));
      }
      draw();
    }

    function clickableBox(x, y, w, hgt, label, compKey, isModern) {
      const sel = active === compKey;
      const g = s("g", { class: "viz__token", tabindex: 0, role: "button", "aria-label": label });
      const cls = sel ? "viz__cell is-hot" : (isModern ? "viz__cell is-on" : "viz__cell is-fixed");
      g.append(
        s("rect", { x, y, width: w, height: hgt, rx: 7, class: cls }),
        s("text", { x: x + w / 2, y: y + hgt / 2 + 4, "text-anchor": "middle", class: "viz__small" + (sel ? " viz__onaccent" : isModern ? " viz__oncell" : "") }, label),
      );
      g.addEventListener("click", () => setActive(compKey));
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setActive(compKey); } });
      return g;
    }

    function drawOldPanel(px, py, pw, ph) {
      svg.append(
        s("rect", { x: px, y: py, width: pw, height: ph, rx: 10, class: "viz__panel" }),
        s("text", { x: px + pw / 2, y: py + 22, "text-anchor": "middle", class: "viz__label" }, T.hOld),
      );
      const rx = px + 26, bx = px + 54, bw = pw - 70;
      const yPos = py + 34, yAttn = py + 74, yAdd1 = py + 114, yLn1 = py + 130, yFfn = py + 170, yAdd2 = py + 210, yLn2 = py + 226;
      // Spine & residual bypasses (Post-LN: residual merges BEFORE LayerNorm, so LN sits on main path)
      svg.append(
        s("line", { x1: bx + bw / 2, y1: yPos + 28, x2: bx + bw / 2, y2: yLn2 + 28, class: "viz__link" }),
        s("path", { d: `M ${bx + bw / 2} ${yPos + 32} L ${rx} ${yPos + 32} L ${rx} ${yAdd1} L ${bx + bw / 2 - 10} ${yAdd1}`, class: "viz__link is-faint" }),
        s("path", { d: `M ${bx + bw / 2} ${yLn1 + 32} L ${rx} ${yLn1 + 32} L ${rx} ${yAdd2} L ${bx + bw / 2 - 10} ${yAdd2}`, class: "viz__link is-faint" }),
        s("circle", { cx: bx + bw / 2, cy: yAdd1, r: 9, class: "viz__node" }),
        s("text", { x: bx + bw / 2, y: yAdd1 + 4, "text-anchor": "middle", class: "viz__small" }, "+"),
        s("circle", { cx: bx + bw / 2, cy: yAdd2, r: 9, class: "viz__node" }),
        s("text", { x: bx + bw / 2, y: yAdd2 + 4, "text-anchor": "middle", class: "viz__small" }, "+"),
      );
      svg.append(
        clickableBox(bx, yPos, bw, 28, T.comps.pos.oldLbl, "pos", false),
        clickableBox(bx, yAttn, bw, 28, T.comps.attn.oldLbl, "attn", false),
        clickableBox(bx, yLn1, bw, 28, T.comps.norm.oldLbl, "norm", false),
        clickableBox(bx, yFfn, bw, 28, T.comps.ffn.oldLbl, "ffn", false),
        clickableBox(bx, yLn2, bw, 28, T.comps.norm.oldLbl, "norm", false),
      );
    }

    function drawNewPanel(px, py, pw, ph) {
      svg.append(
        s("rect", { x: px, y: py, width: pw, height: ph, rx: 10, class: "viz__panel" }),
        s("text", { x: px + pw / 2, y: py + 22, "text-anchor": "middle", class: "viz__label is-good" }, T.hNew),
      );
      const rx = px + 26, bx = px + 56, bw = pw - 72;
      const yN1 = py + 44, yAttn = py + 80, yAdd1 = py + 124, yN2 = py + 144, yFfn = py + 180, yAdd2 = py + 224;
      // Clean unbroken residual highway on the left!
      svg.append(
        s("line", { x1: rx, y1: py + 34, x2: rx, y2: py + ph - 12, class: "viz__line" }),
        // Branch 1: Pre-RMSNorm -> GQA+RoPE -> +
        s("path", { d: `M ${rx} ${yN1 - 4} L ${bx + bw / 2} ${yN1 - 4} L ${bx + bw / 2} ${yAttn + 34} L ${rx + 10} ${yAdd1}`, class: "viz__link" }),
        // Branch 2: Pre-RMSNorm -> SwiGLU/MoE -> +
        s("path", { d: `M ${rx} ${yN2 - 4} L ${bx + bw / 2} ${yN2 - 4} L ${bx + bw / 2} ${yFfn + 34} L ${rx + 10} ${yAdd2}`, class: "viz__link" }),
        s("circle", { cx: rx, cy: yAdd1, r: 9, class: "viz__node is-accent" }),
        s("text", { x: rx, y: yAdd1 + 4, "text-anchor": "middle", class: "viz__small viz__onaccent" }, "+"),
        s("circle", { cx: rx, cy: yAdd2, r: 9, class: "viz__node is-accent" }),
        s("text", { x: rx, y: yAdd2 + 4, "text-anchor": "middle", class: "viz__small viz__onaccent" }, "+"),
        s("text", { x: rx + 14, y: py + ph - 14, class: "viz__small is-good" }, T.res),
      );
      const attnW = Math.round(bw * 0.62), posW = bw - attnW - 6;
      svg.append(
        clickableBox(bx, yN1, bw, 28, T.comps.norm.newLbl, "norm", true),
        clickableBox(bx, yAttn, attnW, 30, T.comps.attn.newLbl, "attn", true),
        clickableBox(bx + attnW + 6, yAttn, posW, 30, T.comps.pos.newLbl, "pos", true),
        clickableBox(bx, yN2, bw, 28, T.comps.norm.newLbl, "norm", true),
        clickableBox(bx, yFfn, bw, 30, T.comps.ffn.newLbl, "ffn", true),
      );
    }

    function draw() {
      const ph = 266;
      const stacked = mode === "cmp" && narrow;
      const calloutY = stacked ? (10 + ph + 12 + ph + 10) : (10 + ph + 10);
      const calloutH = narrow ? 74 : 52;
      const H = calloutY + calloutH + 8;
      svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
      clear(svg);

      if (mode === "cmp") {
        if (narrow) {
          drawOldPanel(10, 10, W - 20, ph);
          drawNewPanel(10, 10 + ph + 12, W - 20, ph);
        } else {
          const pw = (W - 32) / 2;
          drawOldPanel(10, 10, pw, ph);
          drawNewPanel(22 + pw, 10, pw, ph);
        }
      } else if (mode === "old") {
        const pw = narrow ? W - 20 : 480;
        drawOldPanel((W - pw) / 2, 10, pw, ph);
      } else {
        const pw = narrow ? W - 20 : 480;
        drawNewPanel((W - pw) / 2, 10, pw, ph);
      }

      // Bottom comparison callout for selected component
      const c = T.comps[active];
      svg.append(s("rect", { x: 10, y: calloutY, width: W - 20, height: calloutH, rx: 8, class: "viz__panel" }));
      if (narrow) {
        const wrap = (str, lim) => {
          const out = []; let cur = "";
          str.split(" ").forEach((w) => {
            if ((cur + " " + w).trim().length > lim) { out.push(cur.trim()); cur = w; }
            else cur += " " + w;
          });
          if (cur.trim()) out.push(cur.trim());
          return out.slice(0, 2);
        };
        const l1 = wrap(c.oldIssue, 50), l2 = wrap(c.newFix, 50);
        svg.append(
          s("text", { x: 20, y: calloutY + 18, class: "viz__small" }, l1[0] || ""),
          s("text", { x: 20, y: calloutY + 34, class: "viz__small" }, l1[1] || ""),
          s("text", { x: 20, y: calloutY + 52, class: "viz__small is-good" }, l2[0] || ""),
          s("text", { x: 20, y: calloutY + 66, class: "viz__small is-good" }, l2[1] || ""),
        );
      } else {
        svg.append(
          s("text", { x: 22, y: calloutY + 21, class: "viz__small" }, c.oldIssue),
          s("text", { x: 22, y: calloutY + 41, class: "viz__small is-good" }, c.newFix),
        );
      }
      info.textContent = T.info(c);
    }

    compGroup = choice(KEYS.map((k) => [k, T.comps[k].btn]), active, (v) => setActive(v));
    controls.append(
      choice([["cmp", T.mCmp], ["old", T.mOld], ["new", T.mNew]], mode, (v) => { mode = v; draw(); }),
      compGroup,
    );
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
  window.RakitViz = { names: () => Object.keys(VIZ), boot };
  if (typeof window.document$ !== "undefined" && window.document$.subscribe) window.document$.subscribe(boot);
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot); else boot();
})();
