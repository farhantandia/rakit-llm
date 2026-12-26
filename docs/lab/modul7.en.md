# Module 7 · Wrap-up

After [Module 0](modul0.md) through [Module 6](modul6.md) tested language-model components one by one (tokenizer, position, attention, normalization, FFN, and training configuration), this module moves to full integration. In those earlier single-change experiments (called **ablations**), only one part was swapped so we knew exactly what caused a change in `val_loss`.

Modern LLMs such as LLaMA, OLMo 2, and Qwen3 do not adopt one new component at a time; they combine all of them together. In this module, **recipe** means a complete **model architecture bundle** (the 5 core choices: position, normalization, FFN, attention, and QK-norm). We compare two complete architecture bundles:

| | GPT-2 recipe | Modern recipe |
|---|---|---|
| Position | learned position embedding (table `wpe`) | RoPE |
| Normalization | LayerNorm, pre-norm | RMSNorm, pre-norm |
| FFN | GELU, hidden 4 × 384 = 1,536 | SwiGLU, hidden 1,024 |
| Attention | MHA, 6 q heads and 6 kv heads | GQA, 6 q heads and 2 kv heads |
| QK-norm | no | yes |

A simple example: [Module 2B](modul2b.md) found RoPE 0.0898 better than a learned position embedding, and [Module 3](modul3.md) found QK-norm 0.0477 better than the RoPE model without QK-norm. If both are used together, is the improvement 0.0898 + 0.0477 = 0.1375 (Formula)? This module answers that question for all five components at once.

Both recipes are trained with exactly the same settings as the earlier modules, in the same session, and then compared on val loss, speed, memory, KV cache size, and sample text. This module also sums up the whole lab: what each module asked, which numbers were measured, and what the lab does not cover.

## Goals

After this module, we can:

1. State the question and the measured answer of every module in this lab.
2. Explain the difference between the GPT-2 recipe and the modern recipe component by component, together with the module that covers each one.
3. Compare the two recipes fairly: val loss, bpb, training speed, peak memory, and parameter count, measured in the same session.
4. Judge whether the improvements from each module add up when combined, and explain why the answer is not always yes.
5. Compute the KV cache size of both recipes with a formula, then read the measured generation speed with and without a KV cache.
6. Read sample text from a small model critically: the text looks fluent, but its content is often wrong.
7. Name the important things this lab does not cover, with reading to learn them.

## Why it matters

| Point | The problem | Covered in |
|---|---|---|
| The result of one ablation does not always hold when combined | two improvements of 0.05 each do not automatically become 0.10; it can be smaller, or larger | Step 3 |
| Modern components are not chosen for val loss alone | GQA barely changes val loss, but makes the KV cache 3 times smaller. KV cache size decides the cost of running the model. Qwen3 uses GQA (Literature) | Step 4 |
| A low val loss does not mean the model is useful | a model with 11–12 million parameters can write tidy sentences whose facts are wrong | Step 5 |
| This lab is small | many important decisions for real LLMs (scale, data, fine-tune, evaluation) are not measured here | Step 6 |

The modern recipe in this module follows public models. LLaMA (Touvron et al., 2023) replaced three GPT components at once: RMSNorm pre-norm, SwiGLU, and RoPE. Qwen3 (Qwen Team, 2025) uses all five, including GQA and QK-norm (Literature). By combining them in a small model, we can see for ourselves how much we gain and what it costs.

## Prerequisites

- **Knowledge:** [Module 0](modul0.md) (measuring tools), [Module 2A](modul2a.md) (training a small GPT), [Module 2B](modul2b.md) (position, RoPE), and [Module 3](modul3.md) (attention, KV cache, GQA, QK-norm). [Module 4](modul4.md), [Module 5](modul5.md), and [Module 6](modul6.md) help, but the code needed is rewritten in this module's notebook. The basic theory is in [Foundations](../teori/fondasi.md) and [Systems](../teori/sistem.md).
- **Files from earlier modules:** the tokenizer, the data, four checkpoints, and the result files `results/modul*.csv`. The full list is in the Download section.
- **To run the notebook:** an NVIDIA GPU that supports bf16 and FlashAttention (Ampere generation or newer), PyTorch with CUDA, and about 9 minutes on this lab's laptop (RTX 4050 Laptop 6 GB).

Before comparing anything, the notebook reloads all tools from the earlier modules (Step 0 in the notebook). The model class in this module has every component option at once, so one class can build both recipes. The check of this class is in Step 2.

**Setup code.** The four blocks below hold the Step 0 code of the notebook: measuring tools, tokenizer and data, the model class, and the training functions. Code blocks on this page are collapsed; click the title to open one.

??? example "Setup code 1: measuring tools (bench, memory, seed, CSV log)"

    ```python
    # ═══ Setup 1: alat ukur (dari Modul 0) ═══
    import sys, os, time, json, math, random, csv, datetime, glob
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import matplotlib.pyplot as plt
    import pandas as pd

    device = "cuda"

    def bench(fn, warmup=3, iters=10):                 # waktu median (detik), dengan synchronize
        for _ in range(warmup): fn()
        times = []
        for _ in range(iters):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        return sorted(times)[len(times) // 2]

    def mem_mb():  return torch.cuda.memory_allocated() / 2**20       # MB terpakai sekarang
    def peak_mb(): return torch.cuda.max_memory_allocated() / 2**20   # MB peak

    def set_seed(seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # semua hasil Modul 7 dicatat di sini
    os.makedirs("results", exist_ok=True); os.makedirs("ckpt", exist_ok=True)
    LOG = "results/modul7.csv"
    def log_result(row, path=LOG):
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru: w.writeheader()
            w.writerow(row)

    print(sys.executable, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
    ```

??? example "Setup code 2: tokenizer and data"

    ```python
    # ═══ Setup 2: tokenizer + data (dari Modul 2A langkah 1–2) ═══
    import regex as re

    # ── tokenizer: encode (BPE + cache) dan decode ──
    with open("tokenizer/bpe_idwiki_4000.json") as f:
        tok = json.load(f)
    PAT = re.compile(tok["pattern"])
    merges = {(a, b): 256 + k for k, (a, b) in enumerate(tok["merges"])}
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), idx in merges.items():
        vocab[idx] = vocab[a] + vocab[b]
    EOT = len(vocab)                # 4000
    VOCAB_SIZE = len(vocab) + 1     # 4001

    cache = {}
    def encode(text):
        ids = []
        for chunk in PAT.findall(text):
            hasil = cache.get(chunk)
            if hasil is None:
                c = list(chunk.encode("utf-8"))
                while len(c) >= 2:
                    pairs = list(zip(c, c[1:]))
                    pair = min(pairs, key=lambda p: merges.get(p, float("inf")))
                    if pair not in merges:
                        break
                    idx, baru, i = merges[pair], [], 0
                    while i < len(c):
                        if i < len(c) - 1 and (c[i], c[i + 1]) == pair:
                            baru.append(idx); i += 2
                        else:
                            baru.append(c[i]); i += 1
                    c = baru
                cache[chunk] = hasil = c
            ids.extend(hasil)
        return ids

    def decode(ids):
        return b"".join(vocab[i] if i != EOT else b"\n<|eot|>\n" for i in ids).decode("utf-8", errors="replace")

    # ── data: memmap + get_batch ──
    with open("data/meta.json") as f:
        meta = json.load(f)
    train_data = np.memmap("data/idwiki_train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap("data/idwiki_val.bin", dtype=np.uint16, mode="r")
    BLOCK_SIZE, BATCH_SIZE = 256, 32

    def get_batch(split, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)

    print("encode:", [decode([i]) for i in encode("Pembangkit listrik tenaga uap")])
    print(f"train {len(train_data):,} token | val {len(val_data):,} token | VOCAB_SIZE {VOCAB_SIZE}")
    ```

??? example "Setup code 3: GPT model with every component option"

    ```python
    # ═══ Setup 3: model GPT dengan semua pilihan komponen (Modul 2A, 2B, 3, 4, 5) ═══
    from dataclasses import dataclass, fields

    # ── RoPE (Modul 2B langkah 7b) ──
    #   rope_cos_sin → cos, sin [T, 32];  apply_rope → putar q atau k [..., T, 64]
    #   Bedanya dengan Modul 3: tabel dihitung SEKALI untuk minimal 256 posisi, lalu dipotong [:T].
    #   Nilainya sama persis (sudut posisi p tidak bergantung pada T), tetapi saat generate tidak ada
    #   tabel baru yang dihitung di CPU dan disalin ke GPU untuk setiap panjang teks.
    ROPE_BASE = 10000.0
    _rope_cache = {}
    def rope_cos_sin(T, hd, device):
        kunci = (hd, str(device))
        if kunci not in _rope_cache or _rope_cache[kunci][0].shape[0] < T:
            n = max(T, BLOCK_SIZE)
            freq = 1.0 / ROPE_BASE ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
            sudut = torch.arange(n, dtype=torch.float32)[:, None] * freq[None, :]
            _rope_cache[kunci] = (sudut.cos().to(device), sudut.sin().to(device))
        cos, sin = _rope_cache[kunci]
        return cos[:T], sin[:T]

    def apply_rope(x, cos, sin):
        d2 = x.shape[-1] // 2
        xf = x.float()
        x1, x2 = xf[..., :d2], xf[..., d2:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)

    @dataclass
    class GPTConfig:
        vocab_size: int = VOCAB_SIZE    # 4001
        block_size: int = BLOCK_SIZE    # 256
        n_layer: int = 6
        n_head: int = 6
        n_embd: int = 384
        pos: str = "rope"               # "learned" (tabel wpe, Modul 2A) | "rope" (Modul 2B)
        norm: str = "layer"             # "layer" (LayerNorm) | "rms" (RMSNorm); selalu pre-norm (Modul 4)
        ffn: str = "gelu"               # "gelu" (4×) | "swiglu" (Modul 5)
        ffn_hidden: int = None          # None → 1536 untuk gelu, 1024 untuk swiglu (param-matched)
        n_kv_head: int = None           # None = n_head (MHA); 2 = GQA-2 (Modul 3)
        qk_norm: bool = False           # RMSNorm pada q, k per head (Modul 3)

    def make_norm(cfg, dim):
        return nn.LayerNorm(dim, bias=False) if cfg.norm == "layer" else nn.RMSNorm(dim)

    class CausalSelfAttention(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.n_head, self.pos = cfg.n_head, cfg.pos
            self.n_kv_head = cfg.n_kv_head or cfg.n_head
            assert self.n_head % self.n_kv_head == 0, "n_head harus habis dibagi n_kv_head"
            self.hd = cfg.n_embd // cfg.n_head                                        # 64
            # c_attn: 384 → q (384) + k (n_kv × 64) + v (n_kv × 64). MHA: 1152, GQA-2: 640
            self.c_attn = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * self.n_kv_head * self.hd, bias=False)
            self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.qk_norm = cfg.qk_norm
            if self.qk_norm:
                self.q_norm = nn.RMSNorm(self.hd)
                self.k_norm = nn.RMSNorm(self.hd)

        def qkv(self, x, mulai=0):
            """x [B, T, 384] → q [B, 6, T, 64], k dan v [B, n_kv, T, 64]; QK-norm lalu RoPE mulai posisi `mulai`"""
            B, T, C = x.shape
            kv = self.n_kv_head * self.hd
            q, k, v = self.c_attn(x).split([C, kv, kv], dim=2)
            q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
            k = k.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
            v = v.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
            if self.qk_norm:
                q, k = self.q_norm(q), self.k_norm(k)
            if self.pos == "rope":
                cos, sin = rope_cos_sin(mulai + T, self.hd, x.device)
                q, k = apply_rope(q, cos[mulai:], sin[mulai:]), apply_rope(k, cos[mulai:], sin[mulai:])
            return q, k, v

        def forward(self, x):
            B, T, C = x.shape
            q, k, v = self.qkv(x)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(self.n_kv_head != self.n_head))
            return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

    class MLP(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.ffn = cfg.ffn
            if cfg.ffn == "gelu":
                h = cfg.ffn_hidden or 4 * cfg.n_embd                               # 1536
                self.c_fc = nn.Linear(cfg.n_embd, h, bias=False)
            else:
                h = cfg.ffn_hidden or 1024
                self.c_fc = nn.Linear(cfg.n_embd, 2 * h, bias=False)               # gate dan up dalam 1 matmul
            self.c_proj = nn.Linear(h, cfg.n_embd, bias=False)

        def forward(self, x):
            if self.ffn == "gelu":
                return self.c_proj(F.gelu(self.c_fc(x)))
            gate, up = self.c_fc(x).chunk(2, dim=-1)
            return self.c_proj(F.silu(gate) * up)

    class Block(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.ln_1 = make_norm(cfg, cfg.n_embd)
            self.attn = CausalSelfAttention(cfg)
            self.ln_2 = make_norm(cfg, cfg.n_embd)
            self.mlp = MLP(cfg)
        def forward(self, x):                      # pre-norm
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x

    class GPT(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            if cfg.pos == "learned":
                self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)                # 256 × 384
            self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
            self.ln_f = make_norm(cfg, cfg.n_embd)
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight                                 # weight tying
            self.apply(self._init_weights)
            for nama, p in self.named_parameters():
                if nama.endswith("c_proj.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        def _init_weights(self, m):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.wte(idx)                                                     # [B, T, 384]
            if self.cfg.pos == "learned":
                x = x + self.wpe(torch.arange(T, device=idx.device))
            for block in self.h:
                x = block(x)
            logits = self.lm_head(self.ln_f(x))
            loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    count_params = lambda m: sum(p.numel() for p in m.parameters())
    print(f"GPTConfig() bawaan (RoPE, LayerNorm, GELU, MHA): {count_params(GPT(GPTConfig())):,} parameter")
    ```

??? example "Setup code 4: training, evaluation, and generation"

    ```python
    # ═══ Setup 4: training, evaluate, generate (dari Modul 2A langkah 5 dan Modul 3) ═══
    LR_MAX, LR_MIN, WARMUP, MAX_STEPS = 1e-3, 1e-4, 200, 3000

    def get_lr(step):                                   # warmup linear → cosine
        if step < WARMUP:
            return LR_MAX * (step + 1) / WARMUP
        rasio = (step - WARMUP) / (MAX_STEPS - WARMUP)
        return LR_MIN + 0.5 * (1 + math.cos(math.pi * rasio)) * (LR_MAX - LR_MIN)

    def make_optimizer(model, lr=LR_MAX, weight_decay=0.1):
        params = [p for p in model.parameters() if p.requires_grad]
        grup = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
                {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
        return torch.optim.AdamW(grup, lr=lr, betas=(0.9, 0.95), fused=True)

    BYTE_PER_TOKEN_VAL = meta["n_byte_val"] / meta["n_token_val"]     # 3,31

    @torch.no_grad()
    def evaluate(model, n_batch=None, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
        """val loss + bpb pada chunk val yang tetap (tidak acak)."""
        model.eval()
        total_batch = ((len(val_data) - 1) // block_size) // batch_size
        if n_batch is not None:
            total_batch = min(n_batch, total_batch)
        jumlah = 0.0
        for b in range(total_batch):
            mulai = torch.arange(b * batch_size, (b + 1) * batch_size) * block_size
            xv = torch.stack([torch.from_numpy(val_data[i:i + block_size].astype(np.int64)) for i in mulai]).to(device)
            yv = torch.stack([torch.from_numpy(val_data[i + 1:i + 1 + block_size].astype(np.int64)) for i in mulai]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(xv, yv)
            jumlah += loss.item()
        model.train()
        vl = jumlah / total_batch
        return vl, vl / math.log(2) / BYTE_PER_TOKEN_VAL

    def train_model(cfg, nama, max_steps=MAX_STEPS, eval_every=250, log_every=100, seed=42):
        set_seed(seed)
        model = GPT(cfg).to(device)
        opt = make_optimizer(model)
        riwayat = {"step": [], "train_loss": [], "val_step": [], "val_loss": []}
        torch.cuda.reset_peak_memory_stats()
        t_mulai = time.perf_counter()
        for step in range(max_steps):
            lr = get_lr(step)
            for g in opt.param_groups:
                g["lr"] = lr
            xb, yb = get_batch("train")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(xb, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % log_every == 0 or step == max_steps - 1:
                riwayat["step"].append(step); riwayat["train_loss"].append(loss.item())
                print(f"step {step:5} | loss {loss.item():.3f} | lr {lr:.1e} | grad_norm {norm:.2f}"
                      f" | {time.perf_counter() - t_mulai:5.0f} s")
            if (step > 0 and step % eval_every == 0) or step == max_steps - 1:
                vl, _ = evaluate(model, n_batch=20)
                riwayat["val_step"].append(step); riwayat["val_loss"].append(vl)
                print(f"           val_loss {vl:.3f}")
        durasi = time.perf_counter() - t_mulai
        vl, bpb = evaluate(model)
        hasil = {"nama": nama, "pos": cfg.pos, "norm": cfg.norm, "ffn": cfg.ffn,
                 "n_kv_head": cfg.n_kv_head or cfg.n_head, "qk_norm": cfg.qk_norm, "params": count_params(model),
                 "steps": max_steps, "val_loss": round(vl, 4), "bpb": round(bpb, 4),
                 "tok_per_s": round(max_steps * BATCH_SIZE * BLOCK_SIZE / durasi),
                 "peak_mb": round(peak_mb()), "menit": round(durasi / 60, 1), "seed": seed}
        print(f"\nSELESAI {nama}: val_loss {vl:.4f} | bpb {bpb:.4f} | {hasil['tok_per_s']:,} tok/s"
              f" | peak {hasil['peak_mb']} MB | {hasil['menit']} menit")
        return model, riwayat, hasil

    @torch.no_grad()
    def generate(model, prompt, max_new_tokens=60, temperature=0.8, top_k=50, seed=0):
        model.eval()
        g = torch.Generator(device=device).manual_seed(seed)
        idx = torch.tensor([encode(prompt)], device=device)
        for _ in range(max_new_tokens):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(idx[:, -model.cfg.block_size:])
            logits = logits[:, -1, :].float() / temperature
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1, generator=g)
            idx = torch.cat([idx, nxt], dim=1)
            if nxt.item() == EOT:
                break
        model.train()
        return decode(idx[0].tolist())

    FIELD_CFG = {f.name for f in fields(GPTConfig)}
    def load_ckpt(path):
        """Load checkpoint dari modul mana pun → model siap dipakai."""
        ck = torch.load(path, map_location=device)
        lama = {k: v for k, v in ck["cfg"].items() if k not in FIELD_CFG}        # field Modul 3 yang tidak dipakai lagi
        assert all(v in (None, "all") for v in lama.values()), f"opsi config tidak dikenal: {lama}"
        model = GPT(GPTConfig(**{k: v for k, v in ck["cfg"].items() if k in FIELD_CFG})).to(device)
        state = {k: v for k, v in ck["state"].items() if not k.endswith("attn.mask")}   # buffer kelas lama
        model.load_state_dict(state)
        return model
    print("alat training siap")
    ```

## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 1 | What did each module ask and find? | see the table in Step 1; every number is read from the CSV result files of each module |
| 2 | How do the two recipes differ, and how many parameters does each have? | 12,256,512 parameters for the GPT-2 recipe, 10,979,328 for the modern recipe (10.4% smaller); the FFN is the same size |
| 3 | Trained with the same settings, how large is the difference? Do the improvements add up? | val loss 2.8546 versus 2.9932 (−0.1386); 27% slower per step; 83% of the sum of the individual improvements |
| 4 | How large is the KV cache, and how fast is generation? | 9 KB and 3 KB per token (Formula); the KV cache speeds up generation 5.61× and 3.59× at batch 16, not at batch 1 |
| 5 | What text do the two models write? | fluent Indonesian in Wikipedia format, but the facts are made up |
| 6 | What does this lab not cover? | scale, data quality, SFT, RLHF, benchmark evaluation, several seeds, training on many GPUs |

!!! note "Number labels"
    Every number carries a label: **Measured** (comes from running the lab notebook), **Formula** (computed, with the calculation shown), **Estimate** (a guess or explanation not measured directly), or **Literature** (from a paper or technical report of another model). The definitions are on the [home page](../index.md).

## Glossary

| Term | Meaning | Example in this module |
|---|---|---|
| Recipe | One complete set of component choices for a model: position, normalization, FFN, attention. | GPT-2 recipe, modern recipe |
| Ablation | An experiment that swaps only one component while everything else stays fixed, so the effect of that component shows on its own. | Modules 2B, 3, 4, 5 |
| Additive | When the effect of several changes combined equals the sum of their individual effects. | Step 3c |
| Token | A piece of text that is the input unit of the model. | "Pembangkit" becomes `'Pemb'`, `'angk'`, `'it'` |
| Embedding | A vector of numbers that represents one token or one position. | 384 numbers per token |
| Learned position embedding, `wpe` | A trained position table: one vector of 384 numbers for each position 0–255, added to the token embedding. | 256 × 384 = 98,304 parameters |
| RoPE (rotary position embedding) | A way to give position information by rotating q and k according to the token position, in every layer. It has no parameters. | Module 2B |
| Normalization | An operation that rescales activation vectors so their size stays steady from layer to layer. | `ln_1`, `ln_2`, `ln_f` |
| LayerNorm | Normalization that subtracts the mean of the vector, divides by the standard deviation, then multiplies by a weight gamma. | `nn.LayerNorm(384, bias=False)` |
| RMSNorm | Normalization that only divides the vector by its root mean square, without subtracting the mean, then multiplies by gamma. | `nn.RMSNorm(384)` |
| Pre-norm, post-LN | Pre-norm normalizes the input before attention and before the FFN: x + attn(norm(x)). Post-LN normalizes after the addition: norm(x + attn(x)), as in the original Transformer. | both recipes use pre-norm |
| Residual stream | The vector of each token that flows from block to block; attention and the FFN add their output to it. In this lab it is kept in fp32. | `x = x + self.attn(self.ln_1(x))` |
| FFN (feed-forward network) | The part of a block after attention that processes each token on its own: widen, activation function, narrow again. | class `MLP` |
| FFN hidden size | The width of the middle layer of the FFN. | GELU 1,536, SwiGLU 1,024 |
| GELU | The activation function of GPT-2: similar to ReLU, but curves smoothly around 0. | `F.gelu` |
| SwiGLU, SiLU | SwiGLU uses two projections: one goes through SiLU (x × sigmoid(x)) as a gate, then is multiplied element by element with the second projection. | `F.silu(gate) * up` |
| MoE (mixture of experts) | An FFN made of several experts; a router picks some of the experts for each token. | Module 5 |
| Param-matched | Two variants are given the same parameter count, so a difference in results cannot be explained by a larger model. | SwiGLU 3 × 384 × 1,024 = GELU 2 × 384 × 1,536 |
| q, k, v | Query, key, value: three vectors per token per head in attention. | 64 numbers per head |
| MHA, GQA, MQA | MHA (multi-head attention): every q head has its own k and v. GQA (grouped-query attention): several q heads share one k and v. MQA (multi-query attention): all q heads share one k and v. | MHA 6 kv heads, GQA-2 2 kv heads |
| `n_kv_head` | The number of k and v heads. | 6 for the GPT-2 recipe, 2 for the modern recipe |
| QK-norm | RMSNorm on q and k of each head before the attention scores are computed. | Module 3 |
| FlashAttention | An attention algorithm that computes block by block without storing the T × T score table. | Module 3 |
| Sliding window, hybrid | Sliding window: each token only sees a fixed number of recent tokens. Hybrid: some layers use a window, some use full attention. | window 64 in Module 3 |
| ALiBi, YaRN | ALiBi: gives position by subtracting from the attention score in proportion to distance. YaRN: a way to extend the context length of a RoPE model without retraining. | Module 2B |
| Weight tying | The token embedding matrix is reused as the output matrix (`lm_head`). | 4,001 × 384 parameters used twice |
| Parameter | A number inside the model that training changes. | 12,256,512 in the GPT-2 recipe |
| Loss, val loss | A measure of how wrong the next-token guess is; val loss is computed on validation data not used for training. | Module 2B baseline: 2.9034 |
| bpb (bits per byte) | val loss / ln 2 / bytes per token. It can be compared across tokenizers. | 3.31 bytes per token in the validation data |
| Tie | A val loss difference below ±0.02, the seed variation limit in this lab. | RMSNorm versus LayerNorm |
| Seed | The starting number of the random number generator. The same seed gives the same initial weights and the same batch order. | seed 42 |
| Learning rate, warmup, cosine, WSD | Learning rate: how much the weights change per step. Warmup: rises slowly at the start. Cosine: decreases along a cosine curve. WSD (warmup-stable-decay): warmup, a long flat stretch, then a fast drop at the end. | 1e-3, warmup 200 steps, cosine down to 1e-4 |
| AdamW, weight decay, gradient clipping | AdamW: the standard LLM optimizer. Weight decay: pulls weights slightly towards 0 at each step. Gradient clipping: limits the length of the gradient. | weight decay 0.1; clipping 1.0 |
| grad_norm | The length of the gradient vector at one step, printed in the training log. | 0.55–0.75 for the modern recipe |
| bf16, fp32, tf32 | Number formats: bf16 is 16 bits, fp32 is 32 bits, tf32 is an NVIDIA GPU matmul format with lower precision than fp32. Autocast runs matmuls in bf16 while weights stay in fp32. | Module 0, Module 6 |
| tok/s | Tokens per second, a measure of training or generation speed. | 135,091 tok/s |
| Peak memory | The highest GPU memory use during training. | 1,605 MB |
| Checkpoint | A file with the config and weights of a trained model. | `ckpt/modul7_modern.pt` |
| KV cache | Storage for k and v of all processed tokens, in every layer, so they are not recomputed during generation. | Step 4 |
| Prefill, decode | Prefill: processing the whole prompt at once. Decode: producing new tokens one at a time. | 16-token prompt, then 240 tokens of decode |
| Generate, prompt | Generate: producing text token by token. Prompt: the starting text given to the model. | "Sejarah kota Jakarta" |
| Greedy, sampling | Greedy: always picks the token with the highest score. Sampling: picks a token at random according to its probability. | greedy in Step 4, sampling in Step 5 |
| Temperature, top-k | Temperature: the divisor of the logits before softmax; below 1 it makes choices more confident. Top-k: only the k tokens with the highest scores can be picked. | temperature 0.8; top-k 50 |
| Logits | The raw score of the model for every token in the vocabulary, before conversion to probabilities. | 4,001 numbers per position |
| Batch, B | A group of sequences processed together; B is their count. | B=1 and B=16 in Step 4 |
| Launch overhead | The fixed time the CPU needs to tell the GPU to run one operation. For very small operations this cost is larger than the compute time. | Step 4 |
| Fused kernel, `torch.compile` | Fused kernel: several small operations merged into one GPU program. `torch.compile`: a PyTorch function that translates the model into more efficient kernels. | Step 3b, Module 6 |
| FLOP | One arithmetic operation on floating-point numbers. Training needs about 6 × parameters × tokens FLOP. | Module 6 |
| Pretraining | The first training of a model, with the task of guessing the next token on large amounts of text. All training in this lab is pretraining. | |
| SFT (supervised fine-tuning) | Further training with example pairs of instructions and good answers, so the model learns to answer instructions. | Step 6 |
| RLHF, DPO, GRPO | RLHF (reinforcement learning from human feedback): further training with a "which answer is better" signal from humans. DPO (direct preference optimization): uses pairs of better and worse answers without a separate reward model. GRPO (group relative policy optimization): compares several model answers to the same question. | Step 6 |
| Evaluation benchmark | A standard set of questions to measure model ability. | MMLU |
| Scaling law | A measured relation between model size, number of training tokens, compute, and loss. | Step 6 |
| Deduplication | Removing identical or nearly identical documents from training data. | Step 6 |
| Hallucination | Model text that sounds convincing but is not true. | Step 5 |
| CSV | A table file in text form, one row per record. | `results/modul7.csv` |

## Step 1: Summary of the journey

Each module in this lab writes its results to a CSV file in the `results/` folder. Notebook cell outputs can be lost when a notebook is run again, while the CSV files stay. So the summary in this step is read from the CSV files, not copied from the module text.

**Experiment:** the notebook reads every `results/modul*.csv` file from Modules 0 to 6 (19 files) and prints every training run that recorded a val loss (44 rows). No model is trained in this step.

??? example "Code for step 1: read every result CSV file and print the summary"

    ```python
    # ── baca_csv(path) → (header, list baris dict); baris yang kolomnya lebih dari header tetap dibaca ──
    def baca_csv(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.reader(f) if r]
        header, isi = rows[0], []
        for r in rows[1:]:
            d = dict(zip(header, r))
            if len(r) > len(header):
                d["_lebih"] = r[len(header):]
            isi.append(d)
        return header, isi

    def angka(s, fmt):                                  # sel kosong → "-"
        try:
            return format(float(s), fmt)
        except (TypeError, ValueError):
            return "-"

    CSV = {os.path.basename(f): baca_csv(f) for f in sorted(glob.glob("results/modul*.csv"))
           if not os.path.basename(f).startswith("modul7")}

    # ── A. file yang ada ──
    print("A. File hasil yang ada")
    print(f"{'file':22} | baris | kolom")
    for nama, (header, isi) in CSV.items():
        print(f"{nama:22} | {len(isi):5} | {', '.join(h for h in header if h != 'waktu')}")
    belum = [f for f in ["modul4.csv", "modul5.csv", "modul6.csv"] if f not in CSV]
    print("belum ada:", ", ".join(belum) if belum else "tidak ada, Modul 4, 5, dan 6 lengkap")

    # ── B. semua run training dengan val_loss (modul2_panjang.csv berisi evaluasi teks panjang, bukan training) ──
    print("\nB. Run training yang mencatat val_loss")
    print(f"{'file':18} | {'nama':24} | steps | val_loss | bpb    |   tok/s | peak MB")
    for nama, (header, isi) in CSV.items():
        if "val_loss" not in header or "T_eval" in header:
            continue
        for d in isi:
            print(f"{nama:18} | {d.get('nama', '?'):24} | {d.get('steps', '-'):>5} | {angka(d['val_loss'], '8.4f')} |"
                  f" {angka(d.get('bpb'), '.4f')} | {angka(d.get('tok_per_s'), '7,.0f')} | {angka(d.get('peak_mb'), '7.0f')}")

    # ── C. Modul 0 dan Modul 1 ──
    print("\nC. Modul 0 (matmul 4096 x 4096) dan Modul 1 (tokenizer, data validasi)")
    for d in CSV.get("modul0.csv", (None, []))[1]:
        print(f"  Modul 0 | {d['dtype']:5} | {angka(d['ms'], '.2f')} ms | {angka(d['tflops'], '.1f')} TFLOPS")
    for d in CSV.get("modul1.csv", (None, []))[1]:
        if d["eksperimen"] == "banding_tokenizer":
            print(f"  Modul 1 | {d['metode']:20} | kamus {int(d['ukuran_kamus']):7,} | {d['token_per_kata']} token per kata")
    ```

**Result (Measured):**

| Module | Question | Main finding |
|---|---|---|
| [0 · GPU and measuring tools](modul0.md) | How do we measure time, memory, and the effect of the seed correctly? | without `torch.cuda.synchronize()` a matmul appears to take 0.785 ms, while it really takes 27.201 ms; a 4,096 × 4,096 matmul in bf16 is about 4 times faster than in fp32 (6.82 ms and 20.2 TFLOPS versus 27.29 ms and 5.0 TFLOPS); the seed alone makes the loss of a small model differ by up to 2.3 times |
| [1 · Tokenizer](modul1.md) | How many tokens per word for Indonesian, and do we need our own vocabulary? | BPE with a 4,000-token vocabulary built from Indonesian Wikipedia: 2.22 tokens per word; GPT-2 2.69; Qwen3 2.31; Qwen3.5 1.86; char-level 7.22 |
| [2A · A first mini GPT](modul2a.md) | Can a small GPT be trained from scratch on a laptop? | 12,256,512 parameters, 3,000 steps in 3.6 minutes; val loss 2.9932, bpb 1.3027, better than gzip compression (bpb 2.673) and xz (2.031) |
| [2B · Positional encoding](modul2b.md) | Which way of giving position is best? | learned 2.9932, sinusoidal 3.0000, RoPE 2.9034, ALiBi 2.8949; at 1,024 tokens RoPE breaks (3.9261) and ALiBi stays stable (2.7902); YaRN improves RoPE at positions 256 and above from 4.2769 to 2.8445. RoPE is chosen for the following modules |
| [3 · Attention](modul3.md) | How can attention be computed more cheaply, and which mechanism is worth using? | FlashAttention at T = 2,048: 6.53 ms and 169 MB, manual 112.44 ms and 3,149 MB; KV cache 3.0 times faster; GQA-2 2.8961 and MQA 2.8944 (tie with MHA); window 64 in every layer 2.9594, hybrid 2.9016; QK-norm 2.8557 and still learns at lr 0.03 (3.7923, without QK-norm 5.9127) |
| [4 · Normalization](modul4.md) | LayerNorm or RMSNorm, and where should it go? | pre-LN 2.9034, pre-RMSNorm 2.9006 (tie); post-LN 2.8815 at the normal lr, but stuck around 6.9 at lr 3e-3 and 1e-2; OLMo 2 style norm placement without QK-norm 3.2492. Training speed pre-RMSNorm 89,481 tok/s, pre-LN 104,959 tok/s |
| [5 · Feed-forward network](modul5.md) | GELU, ReLU, SwiGLU, or MoE? | GELU 2.9034, ReLU 2.8966, SwiGLU with hidden 1,024 2.8832 (−0.0202, at the tie limit); MoE with 4 experts top-2 2.8271 with 19.2 million total parameters and 12.2 million active parameters, but a speed of 58,938 tok/s versus 98,759 tok/s for SwiGLU |
| [6 · Training recipe](modul6.md) | Which precision, learning rate, schedule, and model size are best for the same compute? | fp32, tf32, and bf16 give the same loss after 300 steps (4.3180; 4.3180; 4.3185), at speeds of 48,038; 65,823; 101,770 tok/s; `torch.compile` 152,590 versus 108,099 tok/s per step, after 21.5 seconds of compilation at the first step; WSD schedule 2.8639 versus cosine 2.9034; at the same compute (about 1.79 × 10¹⁵ FLOP), model d = 256 with 9.05 tokens per parameter 2.8183, lab model d = 384 2.9034, model d = 512 3.0585 |

**How to read the result:**

- Every val loss in this table is computed with the same protocol: data, tokenizer, batch 32 × 256 tokens, and evaluation on the full validation data. So val loss can be compared directly across modules. Speed and peak memory are only fair to compare within one module (one session), because the laptop's condition changes between sessions.
- The RoPE baseline run appears several times with the same number: `rope` in Module 2B, `pre_ln` in Module 4, `gelu` in Module 5, and `cosine_3000` in Module 6, all 2.9034. All four are the same model trained again in its own session. Training in this lab can be repeated exactly.
- The speed of that same baseline run differs between sessions: 105,562 tok/s in Module 2B, 104,959 in Module 4, 104,802 in Module 5, and 103,555 in Module 6, a spread of about 2%.
- The largest val loss improvements in this lab come from position (RoPE, −0.0898 against learned), QK-norm (−0.0477), the WSD schedule (−0.0395), MoE (−0.0763 against GELU, with 1.6 times the total parameters), and a smaller model with more tokens at the same compute (−0.0851). The last two are not dense architecture changes, so they are not part of the modern recipe. WSD is a training schedule, so it is left out too: both recipes use cosine so that only the architecture differs.

## Step 2: Two recipes

The GPT-2 recipe in this lab follows the GPT-2 layout (Radford et al., 2019): learned position embedding, LayerNorm in front of each sub-block (pre-norm) plus one final LayerNorm, an FFN with GELU and a hidden size 4 times the model width, and plain multi-head attention (Literature). The modern recipe replaces those five components with the choices used by later open models.

Both recipes use the lab protocol, so some things differ from the original GPT-2: linear and normalization layers have no bias, context length 256 (original GPT-2 1,024), a vocabulary of 4,001 tokens (original GPT-2 50,257), and 6 layers with width 384. Weight tying is the same as in the original GPT-2.

### 2a. Components and the public models that use them

| Component | GPT-2 recipe | Modern recipe | Covered in | Public models (Literature) |
|---|---|---|---|---|
| Position | learned position embedding | RoPE | [Module 2A](modul2a.md), [2B](modul2b.md) | learned: GPT-2. RoPE: LLaMA, OLMo 2, Qwen3 |
| Normalization | LayerNorm, pre-norm | RMSNorm, pre-norm | [Module 4](modul4.md) | LayerNorm pre-norm: GPT-2. RMSNorm pre-norm: LLaMA, Qwen3. OLMo 2 uses RMSNorm, but places it on the output of attention and the FFN, not in front of them |
| FFN | GELU, hidden 4 × d | SwiGLU | [Module 5](modul5.md) | GELU: GPT-2. SwiGLU: LLaMA (hidden 2/3 × 4d), OLMo 2, Qwen3 |
| k and v heads | MHA | GQA | [Module 3](modul3.md) | MHA: GPT-2, the first LLaMA. GQA: Qwen3 |
| QK-norm | no | yes | [Module 3](modul3.md) | no: GPT-2, LLaMA. yes: OLMo 2, Qwen3 |
| Bias in linear layers | the original GPT-2 uses bias; this lab does not | no | | LLaMA has no bias; Qwen3 removes the q, k, v bias that Qwen2 still used |

These public models are far larger than the lab model and differ in many other ways (data, number of training tokens, context length). This table only compares their architecture components.

**Why SwiGLU uses hidden 1,024.** SwiGLU has three matrices (gate, up, down), while the GELU FFN has two (up and down). To give them the same parameter count (param-matched):

- GELU: 2 × 384 × 1,536 = 1,179,648 parameters per layer (Formula);
- SwiGLU: 3 × 384 × 1,024 = 1,179,648 parameters per layer (Formula).

### 2b. Parameter count per part

**Experiment:** the notebook builds both models with seed 42, sums the parameters per part, then runs one batch without changing the weights to see the initial loss. The token embedding is counted once because it is also used as `lm_head` (weight tying).

??? example "Code for step 2b: build both recipes and count parameters per part"

    ```python
    # ── Dua resep ──
    CFG_GPT2 = GPTConfig(pos="learned", norm="layer", ffn="gelu", n_kv_head=None, qk_norm=False)
    CFG_MODERN = GPTConfig(pos="rope", norm="rms", ffn="swiglu", ffn_hidden=1024, n_kv_head=2, qk_norm=True)
    RESEP = {"gpt2": CFG_GPT2, "modern": CFG_MODERN}

    # ── rincian_param(model) → dict bagian → jumlah parameter (lm_head = wte, dihitung sekali) ──
    def rincian_param(model):
        b = {"embedding token (wte = lm_head)": 0, "posisi (wpe)": 0, "attention (c_attn, c_proj)": 0,
             "QK-norm (q_norm, k_norm)": 0, "FFN (c_fc, c_proj)": 0, "normalisasi (ln_1, ln_2, ln_f)": 0}
        for nama, p in model.named_parameters():
            if nama.startswith("wte"):            k = "embedding token (wte = lm_head)"
            elif nama.startswith("wpe"):          k = "posisi (wpe)"
            elif "q_norm" in nama or "k_norm" in nama: k = "QK-norm (q_norm, k_norm)"
            elif ".attn." in nama:                k = "attention (c_attn, c_proj)"
            elif ".mlp." in nama:                 k = "FFN (c_fc, c_proj)"
            else:                                 k = "normalisasi (ln_1, ln_2, ln_f)"
            b[k] += p.numel()
        return b

    m_a, m_b = GPT(CFG_GPT2), GPT(CFG_MODERN)
    r_a, r_b = rincian_param(m_a), rincian_param(m_b)
    print(f"{'bagian':34} | {'resep GPT-2':>12} | {'resep modern':>12} | selisih")
    for k in r_a:
        print(f"{k:34} | {r_a[k]:12,} | {r_b[k]:12,} | {r_b[k] - r_a[k]:+,}")
    print(f"{'TOTAL':34} | {count_params(m_a):12,} | {count_params(m_b):12,} | {count_params(m_b) - count_params(m_a):+,}")
    print(f"\nFFN per layer: GELU 2 x 384 x 1536 = {2 * 384 * 1536:,} | SwiGLU 3 x 384 x 1024 = {3 * 384 * 1024:,}")
    print(f"c_attn per layer: MHA 384 x 1152 = {384 * 1152:,} | GQA-2 384 x 640 = {384 * 640:,}")
    del m_a, m_b

    # ── Loss awal (belum di-train) harus mendekati ln(4001) ──
    set_seed(42); xb, yb = get_batch("train")
    for nama, cfg in RESEP.items():
        set_seed(42)
        m = GPT(cfg).to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss0 = m(xb, yb)
        print(f"loss awal resep {nama:6}: {loss0.item():.3f}   (ln 4001 = {math.log(VOCAB_SIZE):.3f})")
        del m
    torch.cuda.empty_cache()
    ```

**Result (Measured):**

| Part | GPT-2 recipe | Modern recipe | Difference |
|---|---|---|---|
| token embedding (`wte` = `lm_head`) | 1,536,384 | 1,536,384 | 0 |
| position (`wpe`) | 98,304 | 0 | −98,304 |
| attention (`c_attn`, `c_proj`) | 3,538,944 | 2,359,296 | −1,179,648 |
| QK-norm | 0 | 768 | +768 |
| FFN | 7,077,888 | 7,077,888 | 0 |
| normalization | 4,992 | 4,992 | 0 |
| **total** | **12,256,512** | **10,979,328** | **−1,277,184** |

Initial loss: 8.334 for the GPT-2 recipe and 8.354 for the modern recipe. Both are close to ln(4,001) = 8.294, the loss of a model that gives equal probability to every token (Formula).

**How to read the result:**

- The FFN of both recipes is exactly the same: 6 layers × 1,179,648 = 7,077,888 parameters (Formula). The val loss difference in Step 3 cannot be explained by a larger FFN.
- The modern recipe is 10.4% smaller (1,277,184 / 12,256,512 = 0.104, Formula). The difference comes from the `wpe` table (256 × 384 = 98,304) and from GQA. With GQA, `c_attn` per layer goes from 384 × 1,152 = 442,368 to 384 × 640 = 245,760, a difference of 196,608 per layer or 1,179,648 for 6 layers (Formula). QK-norm adds 768 parameters. The sum: −98,304 − 1,179,648 + 768 = −1,277,184.
- The normalization parameters are equal because `nn.LayerNorm(384, bias=False)` and `nn.RMSNorm(384)` both have only 384 gammas; 13 norm layers × 384 = 4,992 (Formula).
- The initial loss of the GPT-2 recipe (8.334) is the same as the initial loss in Module 2A. Both initial losses are slightly above 8.294 because random weights do not give a perfectly even probability.

### 2c. Check: the new model class gives the same numbers as the earlier modules

If the model class in this module computed something slightly differently from its source module, the differences in Step 3 could come from code differences rather than component choices. So the notebook loads four old checkpoints and recomputes their val loss.

??? example "Code for step 2c: load four old checkpoints and recompute val loss"

    ```python
    # ═══ Setup 5: kelas baru harus memberi angka yang sama dengan modul asal checkpoint ═══
    cek_ckpt = [("ckpt/modul2_learned.pt", "Modul 2A", 2.9932),
                ("ckpt/modul2_rope.pt",    "Modul 2B", 2.9034),
                ("ckpt/modul3_gqa2.pt",    "Modul 3",  2.8961),
                ("ckpt/modul3_qknorm.pt",  "Modul 3",  2.8557)]
    print("checkpoint              | dibuat di | val_loss | bpb    | angka asli | sama?")
    for path, asal, asli in cek_ckpt:
        m = load_ckpt(path)
        vl, bpb = evaluate(m)
        print(f"{path:23} | {asal:9} | {vl:8.4f} | {bpb:.4f} | {asli:10.4f} | {abs(vl - asli) < 5e-5}")
        del m
    torch.cuda.empty_cache()
    ```

**Result (Measured):**

| Checkpoint | Made in | Component tested along the way | val loss | bpb | Number in source module |
|---|---|---|---|---|---|
| `ckpt/modul2_learned.pt` | Module 2A | learned position (`wpe`) | 2.9932 | 1.3027 | 2.9932 |
| `ckpt/modul2_rope.pt` | Module 2B | RoPE | 2.9034 | 1.2636 | 2.9034 |
| `ckpt/modul3_gqa2.pt` | Module 3 | GQA-2 | 2.8961 | 1.2604 | 2.8961 |
| `ckpt/modul3_qknorm.pt` | Module 3 | QK-norm | 2.8557 | 1.2428 | 2.8557 |

**How to read the result:** all four numbers match exactly to four decimal places, so the new class computes learned position, RoPE, GQA, and QK-norm the same way. RMSNorm and SwiGLU have no old checkpoint that can be used here; they are checked through the parameter count in 2b and through training in Step 3.

## Step 3: Training both recipes

Both recipes are trained with the same protocol as all earlier modules: 3,000 steps, batch 32 chunks × 256 tokens = 8,192 tokens per step, so 3,000 × 8,192 = 24,576,000 tokens (Formula); learning rate 1e-3 with 200 warmup steps and cosine down to 1e-4; AdamW; seed 42; bf16. The only difference is the model config.

### 3a. Training results

**Experiment:** the GPT-2 recipe is trained first, then the modern recipe, in the same session. Both checkpoints are saved to `ckpt/modul7_gpt2.pt` and `ckpt/modul7_modern.pt`.

??? example "Code for step 3a: train both recipes"

    ```python
    # ── Training resep GPT-2 dan resep modern, protokol sama persis (3.000 step, seed 42) ──
    model7, riw7, hasil7 = {}, {}, {}
    for nama, cfg in RESEP.items():
        print(f"\n=== resep {nama} ===")
        m, riw, h = train_model(cfg, nama=f"resep_{nama}")
        log_result(h)
        torch.save({"cfg": m.cfg.__dict__, "state": m.state_dict()}, f"ckpt/modul7_{nama}.pt")
        print(f"tersimpan: ckpt/modul7_{nama}.pt")
        model7[nama], riw7[nama], hasil7[nama] = m, riw, h
    ```

??? example "Code for step 3a: comparison table and loss curves"

    ```python
    # ── Tabel: resep GPT-2 vs resep modern (sesi yang sama) ──
    a, b = hasil7["gpt2"], hasil7["modern"]
    print(f"{'resep':8} | parameter  | val_loss | bpb    |   tok/s | peak MB | menit")
    for nama, h in hasil7.items():
        print(f"{nama:8} | {h['params']:10,} | {h['val_loss']:8.4f} | {h['bpb']:.4f} | {h['tok_per_s']:7,} | {h['peak_mb']:7} | {h['menit']}")
    print(f"{'selisih':8} | {b['params'] - a['params']:+10,} | {b['val_loss'] - a['val_loss']:+8.4f} | {b['bpb'] - a['bpb']:+.4f} |"
          f" {b['tok_per_s'] - a['tok_per_s']:+7,} | {b['peak_mb'] - a['peak_mb']:+7} |")
    print(f"rasio speed modern / GPT-2: {b['tok_per_s'] / a['tok_per_s']:.3f}")

    # ── Patokan dari results/modul2.csv ──
    def val_csv(file, nama):
        """val_loss baris terakhir dengan kolom nama == nama di results/<file>; None kalau tidak ada"""
        if file not in CSV:
            return None
        cocok = [d for d in CSV[file][1] if d.get("nama") == nama]
        return float(cocok[-1]["val_loss"]) if cocok else None
    print(f"\npatokan Modul 2A (learned, sama dengan resep GPT-2): {val_csv('modul2.csv', 'learned')}")
    print(f"patokan Modul 2B (RoPE, patokan Modul 3-6)         : {val_csv('modul2.csv', 'rope')}")

    # ── Kurva loss ──
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for nama, riw in riw7.items():
        ax[0].plot(riw["step"], riw["train_loss"], "-", alpha=0.8, label=f"resep {nama}")
        ax[1].plot(riw["val_step"], riw["val_loss"], "o-", label=f"resep {nama}")
    ax[0].set_title("train loss (1 batch, setiap 100 step)"); ax[0].set_ylim(2.5, 6)
    ax[1].set_title("val loss (20 batch, setiap 250 step)"); ax[1].set_ylim(2.8, 4.8)
    for x in ax:
        x.set_xlabel("step"); x.grid(alpha=0.3); x.legend()
    plt.tight_layout(); plt.show()
    ```

**Result (Measured):**

| Recipe | Parameters | val loss | bpb | Training speed | Peak memory | Duration |
|---|---|---|---|---|---|---|
| GPT-2 | 12,256,512 | 2.9932 | 1.3027 | 135,091 tok/s | 1,296 MB | 3.0 minutes |
| modern | 10,979,328 | 2.8546 | 1.2423 | 98,037 tok/s | 1,605 MB | 4.2 minutes |
| difference (modern − GPT-2) | −1,277,184 | −0.1386 | −0.0604 | −37,054 tok/s (ratio 0.726) | +309 MB | |

![final val loss of the GPT-2 recipe and the modern recipe after 3,000 steps](../assets/charts/modul7_val.svg)

Val loss during training (20 batches, from the training log):

| Step | GPT-2 recipe | Modern recipe | Difference |
|---|---|---|---|
| 250 | 4.826 | 4.510 | −0.316 |
| 1,000 | 3.832 | 3.373 | −0.459 |
| 2,000 | 3.209 | 3.015 | −0.194 |
| 3,000 | 3.030 | 2.883 | −0.147 |

Both training runs had no loss spikes. After step 300, grad_norm stayed in the range 0.66–0.87 for the GPT-2 recipe and 0.55–0.75 for the modern recipe.

**How to read the result:**

- **The GPT-2 recipe gives 2.9932, exactly the same as the learned model of Module 2A.** The config, seed, and batch order are the same, so this result is expected. It also shows that the training code in this module is the same as in Module 2A.
- **The modern recipe is 0.1386 better**, almost seven times the ±0.02 tie limit, with 10.4% fewer parameters. In bpb, 1.3027 becomes 1.2423, a drop of 4.6% (0.0604 / 1.3027, Formula).
- **Compared with the RoPE model of Module 2B (2.9034), the modern recipe is only 0.0488 better.** This is almost the same as the QK-norm model of Module 3 (2.8557), which only has RoPE plus QK-norm. So almost the whole difference from the GPT-2 recipe can be explained by RoPE and QK-norm. Step 3c checks this more carefully.
- **The difference is largest early in training.** At step 1,000 it is 0.459, at step 3,000 only 0.147. The modern recipe learns faster at the start, then the GPT-2 recipe partly catches up.
- **The modern recipe is 27% slower per step** (speed ratio 0.726) and its peak memory is 309 MB higher. Even though it is slower per step, the modern recipe reaches the final val loss of the GPT-2 recipe first: 3.015 at step 2,000 after 166 seconds, while the GPT-2 recipe reaches 3.030 at step 3,000 after 182 seconds (Measured, from the training log; these times include the evaluation every 250 steps).
- Most of the extra peak memory matches two components measured earlier in the same session as their baseline: QK-norm +148 MB (Module 3) and SwiGLU +128 MB (Module 5), together 276 MB of the 309 MB. Both store extra activations for the backward pass.
- This is one seed per recipe. The difference of 0.1386 is far above the tie limit, so the direction is fairly clear, but its size could shift by about ±0.02 if repeated with another seed (Estimate).

### 3b. Speed measured in alternation

The speed in 3a is measured during training, one recipe after the other. A laptop GPU adjusts its clock to its temperature, so the recipe trained second may be slightly disadvantaged or advantaged. A fairer measurement: both models are measured in alternation several times with the same batch.

**Experiment:** one fixed training batch; three rounds, and in each round the forward + backward time (without the optimizer step) is measured for the GPT-2 recipe and then the modern recipe, each as the median of 20 repetitions.

??? example "Code for step 3b: forward + backward of both models in alternation"

    ```python
    # ── forward + backward pada batch yang sama, kedua model bergantian 3 putaran ──
    def fwd_bwd(model, xb, yb):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(xb, yb)
        loss.backward()

    set_seed(0); xb, yb = get_batch("train")
    waktu_step = {nama: [] for nama in model7}
    for putaran in range(3):
        for nama, m in model7.items():
            m.zero_grad(set_to_none=True)
            waktu_step[nama].append(bench(lambda: fwd_bwd(m, xb, yb), warmup=3, iters=20))
            m.zero_grad(set_to_none=True)
    print("resep   | putaran 1 | putaran 2 | putaran 3 | median ms | tok/s (fwd+bwd)")
    for nama, w in waktu_step.items():
        med = sorted(w)[1]
        print(f"{nama:7} | " + " | ".join(f"{x * 1000:9.2f}" for x in w) + f" | {med * 1000:9.2f} | {8192 / med:,.0f}")
    r = sorted(waktu_step["modern"])[1] / sorted(waktu_step["gpt2"])[1]
    print(f"waktu modern / GPT-2: {r:.3f}")
    ```

**Result (Measured):**

| Recipe | Round 1 | Round 2 | Round 3 | Median | Forward + backward speed |
|---|---|---|---|---|---|
| GPT-2 | 62.11 ms | 60.26 ms | 59.16 ms | 60.26 ms | 135,954 tok/s |
| modern | 83.60 ms | 80.94 ms | 81.32 ms | 81.32 ms | 100,738 tok/s |

Time of the modern recipe divided by the GPT-2 recipe: 1.350.

**How to read the result:**

- The three rounds differ by only about 5%, and the order of measurement does not change the result. The speed difference in 3a is not caused by the modern recipe being trained later while the GPU was hotter.
- The modern recipe needs 1.35 times the time of the GPT-2 recipe for forward + backward. The inverse, 1 / 1.350 = 0.741 (Formula), is close to the training speed ratio in 3a (0.726). The optimizer step and evaluation do not change the comparison much.
- **Where does the slowdown come from? (Estimate)** Each module measured the speed of its component. If those ratios are multiplied:

| Component | Speed ratio | Source |
|---|---|---|
| RoPE versus learned | 105,562 / 114,247 = 0.924 | Module 2B (two runs on the same day) |
| RMSNorm versus LayerNorm | 89,481 / 104,959 = 0.853 | Module 4 (same session) |
| SwiGLU versus GELU | 98,759 / 104,802 = 0.942 | Module 5 (same session) |
| GQA-2 versus MHA | 116,795 / 105,562 = 1.106 | Module 3 versus Module 2B (different sessions) |
| QK-norm | about 0.89 | Module 3, high learning rate run (same session) |

0.924 × 0.853 × 0.942 × 1.106 × 0.89 = 0.73 (Formula from Measured numbers), close to the measured 0.726. Two ratios come from different sessions, so this match is only a hint. What we can conclude: the slowdown comes from several small added operations (RMSNorm run on the fp32 residual stream, two RMSNorms for q and k, the RoPE rotation, the split and multiply in SwiGLU), and GQA only offsets part of it. In large-scale training, small operations like these are usually merged into fused kernels, so their cost is much smaller (Estimate). [Module 6](modul6.md) measures that `torch.compile` speeds up every step.

### 3c. Do the improvements from each module add up?

Each component of the modern recipe was tested on its own in its module, and each ablation gave one val loss difference against its baseline. If the effects of these components did not affect each other, the difference between the modern recipe and the GPT-2 recipe should be roughly the sum of those differences.

There are three reasons the sum can differ:

1. **Interaction.** Two components can fix the same problem. QK-norm and RMSNorm both keep the scale of activations in check; once one is in place, the other may not add much (Estimate).
2. **Different baselines.** The position difference is measured against the learned model, while the GQA and QK-norm differences are measured against the RoPE model. The effect of a component on the RoPE model is not necessarily the same as on the learned model.
3. **Seed noise.** Each difference carries an uncertainty of about ±0.02. When five differences are added, the uncertainty of the sum grows too.

**Experiment:** the notebook takes the val loss from each module's CSV file, computes the difference for each ablation, adds them up, then compares the sum with the difference measured in 3a. No new training.

??? example "Code for step 3c: val loss difference of each ablation from the CSV files"

    ```python
    # ── Selisih val loss setiap ablation, dari CSV modul masing-masing ──
    #   (komponen, modul, (file, nama run) pembanding, (file, nama run) dengan komponen baru)
    ABLATION = [
        ("posisi: learned -> RoPE",          "Modul 2B", ("modul2.csv", "learned"), ("modul2.csv", "rope")),
        ("normalisasi: LayerNorm -> RMSNorm", "Modul 4",  ("modul4.csv", "pre_ln"),  ("modul4.csv", "pre_rms")),
        ("FFN: GELU 4x -> SwiGLU",           "Modul 5",  ("modul5.csv", "gelu"),    ("modul5.csv", "swiglu")),
        ("attention: MHA -> GQA-2",          "Modul 3",  ("modul2.csv", "rope"),    ("modul3.csv", "gqa2")),
        ("QK-norm",                          "Modul 3",  ("modul2.csv", "rope"),    ("modul3.csv", "qknorm")),
    ]
    total, ada = 0.0, []
    print(f"{'komponen':34} | {'modul':8} | pembanding | dengan komponen | selisih")
    for komp, modul, (f0, n0), (f1, n1) in ABLATION:
        v0, v1 = val_csv(f0, n0), val_csv(f1, n1)
        if v0 is None or v1 is None:
            print(f"{komp:34} | {modul:8} | belum ada di {f1}")
            continue
        total += v1 - v0; ada.append(komp)
        print(f"{komp:34} | {modul:8} | {v0:10.4f} | {v1:15.4f} | {v1 - v0:+.4f}")
    terukur = hasil7["modern"]["val_loss"] - hasil7["gpt2"]["val_loss"]
    print(f"\njumlah selisih {len(ada)} ablation          : {total:+.4f}")
    print(f"selisih terukur, modern - GPT-2 (3a) : {terukur:+.4f}")
    print(f"terukur - jumlah                     : {terukur - total:+.4f}")
    ```

**Result (Measured):**

| Component | Module | Baseline | With component | Difference |
|---|---|---|---|---|
| position: learned to RoPE | Module 2B | 2.9932 | 2.9034 | −0.0898 |
| normalization: LayerNorm to RMSNorm | Module 4 | 2.9034 | 2.9006 | −0.0028 |
| FFN: GELU 4 × to SwiGLU | Module 5 | 2.9034 | 2.8832 | −0.0202 |
| attention: MHA to GQA-2 | Module 3 | 2.9034 | 2.8961 | −0.0073 |
| QK-norm | Module 3 | 2.9034 | 2.8557 | −0.0477 |
| **sum of the five differences** | | | | **−0.1678** |
| **measured: modern recipe − GPT-2 recipe (3a)** | | | | **−0.1386** |
| measured − sum | | | | +0.0292 |

**How to read the result:**

- **The improvements do not fully add up.** The five components combined give 83% of the sum of their individual improvements (0.1386 / 0.1678 = 0.826, Formula).
- **Position still gives the largest share.** Without RoPE (−0.0898), the other four components are expected to give −0.0780 (Formula: −0.0028 − 0.0202 − 0.0073 − 0.0477). What we measure, the modern recipe against the RoPE model of Module 2B, is only −0.0488 (2.8546 − 2.9034). That is almost the same as QK-norm alone (−0.0477).
- **Components that were already a tie in their module do not show when combined either.** RMSNorm (−0.0028) and GQA (−0.0073) were below the tie limit in their modules. SwiGLU (−0.0202) sits right at the tie limit, and its improvement does not appear again in the combination.
- **Why? One seed is not enough to tell.** The gap of +0.029 is about the size of the seed noise of one run. Two explanations are both possible (Estimate): interaction (QK-norm, RMSNorm, and SwiGLU all change the scale of activations, so once QK-norm is in place the rest add little), or noise (every number carries an uncertainty of about ±0.02, and the sum of five differences carries a larger one). To tell them apart we need several seeds per run, or an ablation in the opposite direction: start from the modern recipe and remove one component at a time.
- **The practical lesson:** the result of a single-component ablation is an upper estimate. Components with a large effect (RoPE, QK-norm) still show when combined; components with an effect near the noise limit can vanish. GQA is still worth using even though it does not improve val loss, because its gain is in the KV cache (Step 4).

## Step 4: KV cache

During generation, each new token only needs its own q, but needs k and v of all earlier tokens in every layer. The KV cache stores those k and v so they are not recomputed ([Module 3](modul3.md); full theory in [Systems](../teori/sistem.md)). Its size per token:

$$\text{KV per token} = 2 \times n_\text{layer} \times n_\text{kv head} \times \text{head dim} \times 2 \text{ byte (bf16)}$$

The first 2 is for k and v. The GPT-2 recipe has 6 kv heads, the modern recipe 2. Other components (position, normalization, FFN, QK-norm) do not change the KV cache size.

### 4a. KV cache size from the formula

**Per-layer example (Formula):** GPT-2 recipe: 2 × 6 × 64 × 2 bytes = 1,536 bytes per token per layer; modern recipe: 2 × 2 × 64 × 2 bytes = 512 bytes. Times 6 layers: 9,216 bytes = 9 KB and 3,072 bytes = 3 KB per token (1 KB = 1,024 bytes).

<div class="viz" data-viz="gqa"></div>

??? example "Code for step 4a: KV cache size from the formula"

    ```python
    # ── Ukuran KV cache: 2 (k dan v) × n_layer × n_kv_head × head_dim × byte ──
    def kv_per_token(n_layer, n_kv_head, head_dim, byte=2):
        return 2 * n_layer * n_kv_head * head_dim * byte

    print("resep   | n_kv | byte/token/layer | byte/token (6 layer) | T=256    | T=4.096  | T=32.768")
    for nama, cfg in RESEP.items():
        nkv, hd = cfg.n_kv_head or cfg.n_head, cfg.n_embd // cfg.n_head
        per_layer, per_tok = kv_per_token(1, nkv, hd), kv_per_token(cfg.n_layer, nkv, hd)
        print(f"{nama:7} | {nkv:4} | {per_layer:16,} | {per_tok:20,} | "
              + " | ".join(f"{per_tok * T / 2**20:6.2f} MB" for T in [256, 4096, 32768]))
    ```

**Result (Formula):**

| Recipe | `n_kv_head` | Bytes per token per layer | Bytes per token (6 layers) | T = 256 | T = 4,096 | T = 32,768 |
|---|---|---|---|---|---|---|
| GPT-2 | 6 | 1,536 | 9,216 | 2.25 MB | 36 MB | 288 MB |
| modern | 2 | 512 | 3,072 | 0.75 MB | 12 MB | 96 MB |

Example for the GPT-2 recipe at T = 32,768: 9,216 bytes × 32,768 tokens = 301,989,888 bytes = 288 MB (1 MB = 2²⁰ bytes).

**How to read the result:**

- The KV cache of the modern recipe is exactly 3 times smaller, because 6 q heads share 2 kv heads (6 / 2 = 3).
- For the lab model, these numbers are small. For a large model, the difference decides how many users or how long a text fit on one GPU. In Module 3, Qwen3-4B (36 layers, 8 kv heads, head_dim 128) needs 4.5 GB of KV cache per user at 32,768 tokens; if it used MHA with 32 kv heads, 18 GB (Formula).
- The T = 4,096 and T = 32,768 columns are only hypothetical calculations. The lab model was trained on 256 tokens, and the GPT-2 recipe cannot read token 257 at all because `wpe` has only 256 rows ([Module 2B](modul2b.md)).

### 4b. Generation speed with and without a KV cache

Without a KV cache, the model runs the whole text again for every new token. With a KV cache, the prompt is processed once (prefill), then each new token goes through the model alone (decode) using the stored k and v. For the GPT-2 recipe, the new token at position p must get row `wpe[p]`; for the modern recipe, q and k of the new token are rotated by RoPE with the angle for position p.

<div class="viz" data-viz="kvcache"></div>

**Experiment:** greedy generation in fp32, a 16-token prompt, then 240 new tokens up to 256 tokens in total. Four modes: without and with cache, each for one sequence (B=1) and for 16 sequences at once (B=16). Both recipes are measured in alternation over three rounds, and the median is taken. Two checks come first: the prefill logits with cache must equal a normal forward pass, and the generated tokens with and without cache must match exactly.

??? example "Code for step 4b: generation with and without KV cache, checks, and speed measurement"

    ```python
    # ── forward_cache: forward hanya untuk token baru; k, v lama diambil dari cache ──
    #   idx [B, T_baru]; cache: list per layer (k, v) [B, n_kv, T_lama, 64] atau None; mulai = panjang cache
    @torch.no_grad()
    def forward_cache(model, idx, cache, mulai):
        B, T = idx.shape
        x = model.wte(idx)
        if model.cfg.pos == "learned":                               # posisi absolut: baris wpe ke-mulai dst.
            x = x + model.wpe(torch.arange(mulai, mulai + T, device=idx.device))
        for li, blk in enumerate(model.h):
            a = blk.attn
            q, k, v = a.qkv(blk.ln_1(x), mulai)                      # QK-norm + RoPE (kalau dipakai) di posisi mulai..
            if cache[li] is not None:
                k = torch.cat([cache[li][0], k], dim=2); v = torch.cat([cache[li][1], v], dim=2)
            cache[li] = (k, v)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1), enable_gqa=(a.n_kv_head != a.n_head))
            x = x + a.c_proj(y.transpose(1, 2).contiguous().view(B, T, -1))
            x = x + blk.mlp(blk.ln_2(x))
        return model.lm_head(model.ln_f(x)), cache

    @torch.no_grad()
    def generate_no_cache(model, ids, n_baru):
        for _ in range(n_baru):
            logits, _ = model(ids)
            ids = torch.cat([ids, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
        return ids

    @torch.no_grad()
    def generate_with_cache(model, ids, n_baru):
        cache = [None] * len(model.h)
        logits, cache = forward_cache(model, ids, cache, 0)                  # prefill
        for _ in range(n_baru):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            logits, cache = forward_cache(model, nxt, cache, ids.shape[1])   # decode 1 token
            ids = torch.cat([ids, nxt], dim=1)
        return ids, cache

    def waktu(fn):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    prompt_ids = torch.tensor([encode("Pembangkit listrik tenaga uap adalah pembangkit yang")], device=device)
    T0 = prompt_ids.shape[1]
    N_BARU = BLOCK_SIZE - T0                                                   # sampai total 256 token
    ids16 = prompt_ids.repeat(16, 1)
    for m in model7.values():
        m.eval()

    # ── 1. Cek: logits prefill sama dengan forward biasa, token hasil sama dengan dan tanpa cache ──
    print(f"prompt {T0} token, {N_BARU} token baru, greedy, fp32\n")
    print("resep   | beda maks logits prefill | token sama? | KV cache terpakai B=16 (fp32)")
    cek_kv, ids_b = {}, None
    for nama, m in model7.items():
        with torch.no_grad():
            ref, _ = m(prompt_ids)
            lc, _ = forward_cache(m, prompt_ids, [None] * len(m.h), 0)
        beda = (ref - lc).abs().max().item()
        ids_a = generate_no_cache(m, prompt_ids, N_BARU)
        ids_b, _ = generate_with_cache(m, prompt_ids, N_BARU)
        _, cache16 = generate_with_cache(m, ids16, N_BARU)
        cache_mb = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache16) / 2**20
        cek_kv[nama] = (beda, torch.equal(ids_a, ids_b), cache_mb)
        print(f"{nama:7} | {beda:24.1e} | {str(cek_kv[nama][1]):11} | {cache_mb:6.1f} MB")
        del cache16

    # ── 2. Speed: 3 putaran bergantian (GPT-2, modern, GPT-2, ...), median dipakai ──
    #   cara: "tanpa cache B=1", "pakai cache B=1", "pakai cache B=16"; angka dalam token baru per detik
    CARA = {"tanpa cache, B=1": lambda m: generate_no_cache(m, prompt_ids, N_BARU),
            "pakai cache, B=1": lambda m: generate_with_cache(m, prompt_ids, N_BARU),
            "tanpa cache, B=16": lambda m: generate_no_cache(m, ids16, N_BARU),
            "pakai cache, B=16": lambda m: generate_with_cache(m, ids16, N_BARU)}
    BATCH = {"tanpa cache, B=1": 1, "pakai cache, B=1": 1, "tanpa cache, B=16": 16, "pakai cache, B=16": 16}
    speed = {nama: {c: [] for c in CARA} for nama in model7}
    for putaran in range(3):
        for nama, m in model7.items():
            for c, fn in CARA.items():
                _, t = waktu(lambda: fn(m))
                speed[nama][c].append(BATCH[c] * N_BARU / t)
    print("\nresep   | cara              | putaran 1 | putaran 2 | putaran 3 | median tok/s")
    med = {}
    for nama in model7:
        for c in CARA:
            v = speed[nama][c]; med[(nama, c)] = sorted(v)[1]
            print(f"{nama:7} | {c:17} | " + " | ".join(f"{x:9,.1f}" for x in v) + f" | {med[(nama, c)]:12,.1f}")
    print()
    for nama in model7:
        for B in [1, 16]:
            r = med[(nama, f"pakai cache, B={B}")] / med[(nama, f"tanpa cache, B={B}")]
            print(f"{nama:7}: pakai cache / tanpa cache, B={B:2}: {r:.2f}x")
        log_result({"resep": nama, "beda_logits": cek_kv[nama][0], "token_sama": cek_kv[nama][1],
                    "tok_s_no_cache_b1": round(med[(nama, "tanpa cache, B=1")], 1),
                    "tok_s_cache_b1": round(med[(nama, "pakai cache, B=1")], 1),
                    "tok_s_no_cache_b16": round(med[(nama, "tanpa cache, B=16")]),
                    "tok_s_cache_b16": round(med[(nama, "pakai cache, B=16")]),
                    "kv_cache_b16_mb_fp32": round(cek_kv[nama][2], 1)}, path="results/modul7_kv.csv")
    torch.cuda.empty_cache()
    print("\n" + decode(ids_b[0, :T0 + 30].tolist()))
    ```

**Result (Measured):**

| Recipe | Max difference of prefill logits | Same tokens with and without cache? | KV cache used, 16 sequences × 256 tokens, fp32 |
|---|---|---|---|
| GPT-2 | 0 | yes | 72.0 MB |
| modern | 0 | yes | 24.0 MB |

Generation speed (new tokens per second, median of 3 rounds):

| Recipe | No cache, B=1 | With cache, B=1 | No cache, B=16 | With cache, B=16 |
|---|---|---|---|---|
| GPT-2 | 467.6 | 451.3 | 1,092.2 | 6,131.2 |
| modern | 239.8 | 254.4 | 1,021.5 | 3,664.7 |
| cache / no cache, GPT-2 | | 0.97× | | 5.61× |
| cache / no cache, modern | | 1.06× | | 3.59× |

**How to read the result:**

- **Generation with cache is correct for both recipes.** The prefill logits match a normal forward pass exactly, and the 240 greedy tokens match exactly with and without cache. The `wpe` row and the RoPE angle are picked at the right position.
- **The measured KV cache memory matches the formula.** fp32 uses 4 bytes, twice bf16: 9,216 bytes × 2 × 16 sequences × 256 tokens = 75,497,472 bytes = 72 MB for the GPT-2 recipe, and a third of that, 24 MB, for the modern recipe (Formula).
- **At batch 1, the KV cache speeds up nothing in this lab** (0.97× and 1.06×). Without cache, each step reprocesses up to 256 tokens, yet it takes the same time as processing 1 token, so the GPU is not the limit. This model is very small, so the time of one step goes into launching dozens of small operations one by one from Python, each with a fixed launch overhead (Estimate, consistent with this data).
- **At batch 16, the KV cache speeds things up 5.61× and 3.59×.** Without cache, each step processes 16 × 256 tokens, a workload that does load the GPU. With cache, only 16 new tokens are processed.
- **Module 3 measured 3.0× at batch 1** (96.3 to 293.1 tok/s). In this session, generation without cache is already much faster (467.6 tok/s). We know of two differences: the RoPE table in this module is computed once, while in Module 3 a new table was computed for each text length; and the laptop's condition differs between sessions. We did not measure the exact cause.
- **The modern recipe is slower in all four modes**, about 0.56–0.60 times the GPT-2 recipe when using the cache (254.4 / 451.3 and 3,664.7 / 6,131.2, Formula). During decode, each layer of the modern recipe runs more small operations (RMSNorm for q and k, the RoPE rotation, SwiGLU). The 3 times smaller KV cache does not help here, because the KV cache of the lab model is at most 72 MB. The gain from GQA only shows when the KV cache limits how many sequences or how long a text fit on the GPU (Estimate).
- Numbers at batch 1 are sensitive to the laptop's CPU load: across rounds, the speed of the modern recipe without cache ranges over 230.1–273.6 tok/s. Speeds at batch 1 are best compared only within the same measurement.
- **Greedy text repeats a phrase.** The modern recipe writes: "Pembangkit listrik tenaga uap adalah pembangkit yang digunakan untuk mengurangi biaya yang digunakan untuk mengurangi biaya ..." ("A steam power plant is a plant used to reduce the cost used to reduce the cost ..."). Greedy always picks the same token for the same context, so a small model easily falls into a loop like this. That is why Step 5 uses sampling.

## Step 5: Sample text

val loss measures how well the model guesses the next token, averaged over the whole validation data. That number does not tell us whether the text the model writes is true. The simplest way to see this is to read the generated text.

**Experiment:** three prompts, "Indonesia adalah", "Pembangkit listrik tenaga uap", and "Sejarah kota Jakarta" ("Indonesia is", "Steam power plant", "History of the city of Jakarta"), each generated with both recipes: sampling, 80 new tokens, temperature 0.8, top-k 50, seed 42. The sampling seed is the same for both recipes and all three prompts, so differences in text come only from the model. All six full texts are saved in `results/modul7_teks.csv`.

??? example "Code for step 5: sample text from both recipes"

    ```python
    # ── Contoh teks: prompt, seed, temperature, top-k sama untuk kedua resep ──
    PROMPTS = ["Indonesia adalah", "Pembangkit listrik tenaga uap", "Sejarah kota Jakarta"]
    for p in PROMPTS:
        for nama, m in model7.items():
            teks = generate(m, p, max_new_tokens=80, temperature=0.8, top_k=50, seed=42)
            print(f"{'─' * 30} resep {nama} | prompt: {p!r}")
            print(teks + "\n")
            log_result({"prompt": p, "resep": nama, "seed": 42, "temperature": 0.8, "top_k": 50,
                        "max_new_tokens": 80, "teks": teks}, path="results/modul7_teks.csv")
    ```

!!! warning "This model makes up facts"
    The text below is quoted as is from the notebook output. The names, numbers, years, and causes in it are invented by the model. Do not read it as information.

**Result (Measured), two excerpts:**

| Recipe | Prompt | Excerpt |
|---|---|---|
| GPT-2 | "Indonesia adalah" | "Awalnya, pada tahun 2016, Rendral Banyang telah diumumkan bahwa Rendral merupakan ratus anggota DPRD Kabupaten Bangka Belitung." (roughly: "at first, Rendral Banyang was announced that Rendral is hundred members of the Bangka Belitung Regency council") |
| modern | "Pembangkit listrik tenaga uap" | "Pembangkit listrik tenaga uap dari gas bumi (rute gas bumi) dan gas listrik tenaga yang tersebar di seluruh dunia selama Perang Dunia Kedua." ("Steam power plant from natural gas (natural gas route) and power electric gas spread across the world during the Second World War.") |

**How to read the result:**

- **The form is convincing.** Almost every word is a correct Indonesian word, sentences have a subject and predicate pattern, and both models imitate the structure of Wikipedia articles: in other samples, section headings such as "Bibliografi", "Jenis", "Pranala luar", and "Riwayat Jabatan" (Bibliography, Types, External links, Career) appear, with years in parentheses.
- **The content is wrong or meaningless.** "Rendral Banyang" is an invented name, and "hundred members" is not a sensible count. A steam power plant has nothing to do with the Second World War in that sentence. The modern recipe's text for the same prompt also repeats the phrase "gas listrik tenaga uap".
- **Neither recipe can be trusted for facts.** From three samples we cannot say which recipe writes better. The val loss difference of 0.1386 is an average over 872,246 validation tokens, and a difference that size does not show in a few paragraphs.
- **Why this happens.** A model with 11–12 million parameters that has seen 24.6 million tokens learns surface patterns: spelling, grammar, and format. It has not stored facts about the world. Text that sounds convincing but is wrong is called hallucination, and large models can produce it too. A model this small also cannot answer questions yet, because it was never fine-tuned on examples of instructions and answers (Step 6).

## Step 6: Limits of this lab and next steps

All experiments in this lab use a small model (about 11–12 million parameters), about 24.6 million training tokens, context length 256, and one seed per run. At that size we can test many architecture and training choices on one laptop in minutes. Several things that decide the quality of real LLMs are not measured here. The table below maps them, so the lab results are not read further than what they measure.

| Topic | What this lab does | What it does not cover | Reading to start with |
|---|---|---|---|
| Model and data scale | a model of 12.3 million parameters, 24.6 million tokens, about 2 tokens per parameter (24,576,000 / 12,256,512 = 2.0, Formula) | the relation between model size, number of tokens, and loss (scaling law). Hoffmann et al. (2022) found that for a given compute, the optimal number of tokens is about 20 tokens per parameter (Literature). For the lab model that is about 245 million tokens, 10 times what we used (12,256,512 × 20 = 245,130,240, Formula). LLaMA was trained on 1–1.4 trillion tokens and Qwen3 on 36 trillion tokens (Literature) | Kaplan et al. (2020) and Hoffmann et al. (2022); Chip Huyen, *AI Engineering*, Chapter 2 |
| Data quality | Indonesian Wikipedia as is, including thousands of near-identical template articles ([Module 1](modul1.md) and [Module 2A](modul2a.md)) | quality filters, deduplication, mixing data sources, code and math data. Penedo et al. (2024) show that the way web data is filtered and deduplicated affects model performance (Literature) | FineWeb (Penedo et al., 2024); Chip Huyen, *AI Engineering*, Chapter 8 |
| SFT | none; the model only continues text and cannot follow instructions | building a dataset of instruction and answer pairs, chat format, fine-tuning a pretrained model | Raschka, Chapter 7; Alammar and Grootendorst, Chapter 12 |
| RLHF, preference tuning, GRPO | none | training with a "which answer is better" signal (RLHF, DPO), or with rewards from answers that can be checked, such as math problems (GRPO) | InstructGPT (Ouyang et al., 2022); DeepSeekMath (Shao et al., 2024) |
| Evaluation | val loss, bpb, and reading sample text | evaluation benchmarks (for example MMLU), task-specific evaluation, evaluation with another model as judge | Chip Huyen, *AI Engineering*, Chapters 3 and 4; MMLU (Hendrycks et al., 2020) |
| Uncertainty of results | one seed per run; differences below ±0.02 count as a tie | several seeds per variant, confidence intervals | [Module 0](modul0.md) |
| Training on many GPUs | one laptop GPU; the model and optimizer fit in 6 GB | splitting the model and data across many GPUs, saving and resuming long training runs | Stas Bekman, *Machine Learning Engineering Open Book* |

**What still holds at large scale** is the way of working: change one thing, keep everything else the same, measure in the same session, record to CSV, and keep measured numbers apart from guesses. The size of the differences does not necessarily hold. A component that ties in a 12 million parameter model can behave differently in a model with billions of parameters, in either direction.

## Summary

1. **The combined model class gives the same numbers as the earlier modules.** Four checkpoints from Modules 2A, 2B, and 3 give exactly the same val loss, and the retrained GPT-2 recipe gives 2.9932, the same as Module 2A.
2. **The modern recipe is better with fewer parameters.** val loss 2.8546 versus 2.9932 (−0.1386), bpb 1.2423 versus 1.3027, with 10,979,328 versus 12,256,512 parameters.
3. **The cost is speed and memory.** Training speed 98,037 versus 135,091 tok/s (0.726 times); forward + backward takes 1.35 times longer when measured in alternation; peak memory +309 MB. The modern recipe still reaches a val loss of about 3.03 first (166 seconds versus 182 seconds).
4. **The improvements do not fully add up.** The sum of five ablations is −0.1678, the combination −0.1386 (83%). Almost all of it comes from RoPE and QK-norm; the cause of the rest cannot be settled with one seed.
5. **GQA makes the KV cache 3 times smaller.** 9 KB and 3 KB per token, 288 MB and 96 MB for 32,768 tokens (Formula); measured 72 MB and 24 MB for 16 × 256 tokens in fp32.
6. **The KV cache speeds up generation only when the GPU is really loaded.** Not at batch 1 (0.97× and 1.06×), yes at batch 16 (5.61× and 3.59×).
7. **The text is fluent but the facts are invented.** Both recipes write Indonesian in Wikipedia format, and both make up names, numbers, and events.

**If you build your own model**, the results of this lab support the choices below. All of them come from a small model and one seed, so they need to be tested again at the target size.

| Component | Choice | Reason from this lab |
|---|---|---|
| Position | RoPE | largest val loss improvement (−0.0898, Module 2B), and still visible when combined |
| Stability | QK-norm | −0.0477 and still learns at a learning rate 30 times normal (Module 3); almost all of the remaining improvement of the modern recipe |
| Normalization | pre-norm; LayerNorm or RMSNorm work equally well | tie (Module 4); post-LN gets stuck at high learning rates |
| FFN | SwiGLU or GELU | −0.0202 in Module 5, not visible when combined |
| kv heads | GQA | val loss does not drop, KV cache 3 times smaller |
| Speed | fused kernels or `torch.compile` | without them, the small operations of the modern recipe make it 27% slower |

### The whole lab in one table

| Module | Question | Measured answer |
|---|---|---|
| [0 · GPU and measuring tools](modul0.md) | How do we measure time, memory, and the effect of the seed correctly? | GPU timing must end with `torch.cuda.synchronize()` (0.785 ms without, 27.201 ms with); bf16 is about 4 times faster than fp32 for large matmuls; the seed alone can change the loss by up to 2.3 times |
| [1 · Tokenizer](modul1.md) | How many tokens per word, and do we need our own vocabulary? | a 4,000-token BPE built from Indonesian Wikipedia: 2.22 tokens per word, more efficient than GPT-2 (2.69) and Qwen3 (2.31) |
| [2A · A first mini GPT](modul2a.md) | Can a small GPT be trained from scratch on a laptop? | yes: 12.3 million parameters, 3.6 minutes, val loss 2.9932, bpb 1.3027 |
| [2B · Positional encoding](modul2b.md) | Which way of giving position is best? | relative position is better: RoPE 2.9034 and ALiBi 2.8949 versus learned 2.9932; RoPE is chosen, with YaRN for longer text |
| [3 · Attention](modul3.md) | How can attention be made cheaper, and which mechanism is worth it? | FlashAttention 17 times faster at T = 2,048; GQA ties with MHA with a 3 times smaller KV cache; hybrid window matches full attention; QK-norm 2.8557 and stable at high learning rates |
| [4 · Normalization](modul4.md) | LayerNorm or RMSNorm, and where? | RMSNorm ties with LayerNorm (2.9006 and 2.9034); pre-norm is stable at every learning rate tested, post-LN gets stuck at high learning rates |
| [5 · Feed-forward network](modul5.md) | GELU, ReLU, SwiGLU, or MoE? | SwiGLU 2.8832 (at the tie limit); MoE 2.8271 with 1.6 times the total parameters, but 0.60 times the speed |
| [6 · Training recipe](modul6.md) | Which precision, learning rate, schedule, and model size? | bf16 is as accurate as fp32 and 2.1 times faster; WSD 2.8639 versus cosine 2.9034; at the same compute, a smaller model with more tokens is better (2.8183 versus 2.9034) |
| 7 · Wrap-up (this page) | If all modern components are combined, what is the result? | 2.8546 versus 2.9932 for the GPT-2 recipe; 83% of the sum of the individual improvements; 27% slower per step; KV cache 3 times smaller |

## Exercises

1. The modern recipe has 1,277,184 fewer parameters than the GPT-2 recipe. Break down where that difference comes from.
2. Compute the KV cache per token (bf16) for a model with 32 layers and head_dim 128, using 32 kv heads (MHA) and using 8 kv heads (GQA). How large is each KV cache for 8,192 tokens?
3. SwiGLU gave −0.0202 in Module 5, but it does not show in the modern recipe. Can we conclude that SwiGLU is useless? What would we need to do to answer this?
4. Why does the KV cache not speed up generation at batch 1, but speeds it up 5.61 times at batch 16 for the GPT-2 recipe?
5. Hoffmann et al. (2022) suggest about 20 tokens per parameter. How many tokens and how many steps (8,192 tokens per step) would the modern recipe need?

<details>
<summary>Answer</summary>

1. The `wpe` table: 256 × 384 = 98,304. GQA: `c_attn` per layer goes from 384 × 1,152 = 442,368 to 384 × 640 = 245,760, a difference of 196,608; for 6 layers 1,179,648. QK-norm adds 6 × 2 × 64 = 768. Total: 98,304 + 1,179,648 − 768 = 1,277,184. The FFN and normalization have the same count.
2. MHA: 2 × 32 × 32 × 128 × 2 bytes = 524,288 bytes = 512 KB per token; for 8,192 tokens 524,288 × 8,192 = 4,294,967,296 bytes = 4 GB. GQA with 8 kv heads: 4 times smaller, 131,072 bytes = 128 KB per token and 1 GB for 8,192 tokens.
3. Not yet. The difference of −0.0202 sits right at the seed noise limit, and the combined gap (+0.029 from the sum) is also the size of the noise of one run. How to answer it: train the modern recipe with GELU 4 × in place of SwiGLU, then compare it with the full modern recipe, each with 2–3 seeds.
4. At batch 1, a model this small does not load the GPU; the time of one step is set by launching small operations from Python, and the number of operations is the same with or without cache. At batch 16 without cache, each step processes 16 × 256 tokens, a workload large enough to load the GPU; the cache cuts it down to 16 tokens per step.
5. 10,979,328 × 20 = 219,586,560 tokens; 219,586,560 / 8,192 = 26,805 steps, almost 9 times the 3,000 steps used in this lab.

</details>

## Further reading

The books at the top of the table explain the topic of this module and the steps after this lab in plain language. The papers at the bottom are the original sources of the components and models discussed.

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Chapter 4, *Implementing a GPT model from scratch to generate text*; Chapter 5, *Pretraining on unlabeled data*; Chapter 7, *Fine-tuning to follow instructions* | Chapters 4 and 5 match Module 2A; Chapter 7 is the most direct next step after this lab: SFT on a GPT model you built yourself |
| Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Chapter 3, *Looking Inside Large Language Models*; Chapter 12, *Fine-Tuning Generation Models* | Chapter 3 sums up the architecture components covered in this lab with clear figures; Chapter 12 covers SFT and preference tuning |
| Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition (draft), free at [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/) | the *Transformers* chapter and the *Large Language Models* chapter (chapter numbers change between draft versions) | an orderly, free textbook; explains the underlying theory with clean notation |
| Chip Huyen, *AI Engineering*, O'Reilly, 2025 | Chapter 2, *Understanding Foundation Models*; Chapters 3 and 4 (evaluation); Chapter 7, *Finetuning*; Chapter 8, *Dataset Engineering* | explains what this lab does not cover (data, fine-tuning, evaluation) from the point of view of people building applications with models |
| Stas Bekman, *Machine Learning Engineering Open Book*, free at [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | the parts on training on many GPUs, training stability, and inference | practical, written from experience training large LLMs |
| Alec Radford et al., *Language Models are Unsupervised Multitask Learners*, OpenAI, 2019, [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | section 2.3, *Model* | the original source of the GPT-2 recipe: LayerNorm moved to the input of each sub-block, plus a final LayerNorm |
| Hugo Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, 2023, [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) | section 2.2, *Architecture* | one short paragraph that sums up three changes from GPT: pre-normalization with RMSNorm, SwiGLU, and RoPE |
| Team OLMo, *2 OLMo 2 Furious*, 2025, [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | the architecture and training stability sections | an open model that explains the reason for each architecture choice, including QK-norm and RMSNorm placement |
| Qwen Team, *Qwen3 Technical Report*, 2025, [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | the architecture section | a complete example of the modern recipe: GQA, SwiGLU, RoPE, RMSNorm pre-norm, and QK-norm |
| Noam Shazeer, *GLU Variants Improve Transformer*, 2020, [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) | the comparison of GLU variants, including SwiGLU | the original source of SwiGLU and of how to match its parameter count |
| Biao Zhang and Rico Sennrich, *Root Mean Square Layer Normalization*, 2019, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | the definition of RMSNorm | the original source of RMSNorm |
| Jordan Hoffmann et al., *Training Compute-Optimal Large Language Models*, 2022, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | the main result on tokens per parameter | the basis of the "about 20 tokens per parameter" figure in Step 6 |
| Jared Kaplan et al., *Scaling Laws for Neural Language Models*, 2020, [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | the plots of loss against model size, data, and compute | an early scaling law paper |
| Guilherme Penedo et al., *The FineWeb Datasets*, 2024, [arXiv:2406.17557](https://arxiv.org/abs/2406.17557) | the sections on filtering and deduplication | an open example of how data quality matters |
| Long Ouyang et al., *Training language models to follow instructions with human feedback*, 2022, [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | the overview of the three stages: SFT, reward model, reinforcement learning | the original source of the SFT then RLHF pipeline |
| Zhihong Shao et al., *DeepSeekMath*, 2024, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) | the GRPO section | the original source of GRPO |
| Dan Hendrycks et al., *Measuring Massive Multitask Language Understanding*, 2020, [arXiv:2009.03300](https://arxiv.org/abs/2009.03300) | how the benchmark is built and scored | the original source of MMLU, one of the most cited evaluation benchmarks |

## Download

- [Module 7 notebook (.ipynb)](../downloads/modul7.ipynb), without outputs.
- Prerequisites: run [Module 1](modul1.md) to [Module 6](modul6.md) first. This notebook uses these files:

| File | Contents | Made in |
|---|---|---|
| `tokenizer/bpe_idwiki_4000.json` | BPE tokenizer vocabulary, 4,000 tokens | Module 1 |
| `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` | training and validation data as tokens | Module 2A |
| `ckpt/modul2_learned.pt`, `ckpt/modul2_rope.pt` | learned position model and RoPE model, 3,000 steps | Module 2A, Module 2B |
| `ckpt/modul3_gqa2.pt`, `ckpt/modul3_qknorm.pt` | GQA-2 model and QK-norm model, 3,000 steps | Module 3 |
| `results/modul*.csv` | results of all modules; read in Steps 1 and 3 | Modules 0–6 |

- Packages: `torch` with CUDA (this lab uses 2.14.0, which has `nn.RMSNorm` and the `enable_gqa` argument), `numpy`, `pandas`, `matplotlib`, `regex`.
- Time: about 9 minutes on an RTX 4050 Laptop 6 GB (Measured; the sum over all cells is 526 seconds). Training both recipes 452 seconds, the generation speed measurement 41 seconds, the checkpoint check 16 seconds, the alternating speed measurement 10 seconds; every other cell under 4 seconds.
- Run the cells from top to bottom. Many cells use variables and functions from earlier cells; if the kernel restarts, start again from Step 0.
- Results are recorded to `results/modul7.csv`, `results/modul7_kv.csv`, and `results/modul7_teks.csv`; checkpoints to `ckpt/modul7_gpt2.pt` and `ckpt/modul7_modern.pt`.

Author: M Farhan Tandia · Licence CC BY 4.0
