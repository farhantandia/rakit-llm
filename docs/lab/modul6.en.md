# Module 6 · Training recipe

[Module 3](modul3.md) through [Module 5](modul5.md) tested architecture components inside the transformer block (attention, normalization, and FFN). Module 6 moves to the other side: keeping the model architecture fixed and testing the **training configuration** (*training recipe*).

A **training recipe (training configuration)** is every decision outside the model architecture that decides how fast and how well the model learns. Examples: the number format used for computing, the size of the learning rate, how the learning rate changes from the first step to the last, and how a **compute budget** (total available GPU compute) is split between model size and number of tokens. The same model, data, and code can give very different val losses only because the training configuration differs. In this module, changing only the learning rate schedule lowers the lab model's val loss from 2.9034 to 2.8639 (Measured, Step 5, one seed).

The five decisions covered:

| Decision | The question | Default setting of the lab model |
|---|---|---|
| Compute cost | how much computation training needs, and what share of the GPU's capability is actually used | 3,000 steps × 8,192 tokens |
| Precision | which number format is used for computing | bf16 autocast |
| Learning rate | how much the weights change at each step | peak 1e-3 = 0.001 |
| Schedule | how the learning rate changes during training | 200-step warmup, then cosine down to 1e-4 |
| Model size | for a fixed compute budget, is a large model with few tokens or a small model with many tokens better | 12.2 million parameters, 24.6 million tokens |

**Place in the lab.** [Module 3](modul3.md), [Module 4](modul4.md), and [Module 5](modul5.md) changed components inside the block: attention, normalization, and the feed-forward network. Module 5 found that Mixture of Experts lowers val loss at the same number of active parameters, and that SwiGLU is no worse than GELU. Module 6 keeps the architecture fixed, namely the RoPE model from [Module 2B](modul2b.md) (12,158,208 parameters, 6 layers, 6 heads, context length 256 tokens, val loss 2.9034), and changes only its training recipe. [Module 7](modul7.md) then combines the findings of all modules.

## Goals

After this module, we can:

1. Compute training cost in FLOPs from the model config (the 6N formula plus an attention term), and explain where the 6 comes from.
2. Compute MFU (Model FLOPs Utilization), the share of the GPU's peak capability actually used during training.
3. Explain the fp32, tf32, and bf16 formats by their bit counts, and their effect on speed, peak memory, and loss.
4. Weigh the gains and costs of `torch.compile`.
5. Find a good learning rate with a sweep, and recognise the "too small, right, too large" pattern from the numbers.
6. Compare the cosine and WSD (warmup-stable-decay) schedules, and explain why WSD is practical for training whose length is not yet fixed.
7. Split a fixed compute budget between model size and number of tokens, then compare the result with the Chinchilla rule (about 20 tokens per parameter).

## Why it matters

| Topic | The problem | Covered in |
|---|---|---|
| Planning training | without a FLOP count, we do not know how long training will run. The PaLM paper reports an MFU of 46.2% for a 540-billion-parameter model (Literature); numbers like this are used to estimate time and cost | Step 1 |
| Training speed | the number format and the way code runs can make training several times faster or slower, with the same model and data, without any error message | Steps 2 and 3 |
| Model quality | a wrong learning rate only shows up after training has run a long time; the schedule decides how much we get from the same compute. MiniCPM uses the WSD schedule so training can be extended without starting over (Literature) | Steps 4 and 5 |
| Model size | a model too large for its compute budget runs short of data. Chinchilla (70 billion parameters, 1.4 trillion tokens) beat Gopher (280 billion parameters, 300 billion tokens) with almost the same compute (Literature) | Step 6 |

## Prerequisites

- **Knowledge:** [Module 0](modul0.md) (measuring tools, the fp32, tf32, and bf16 formats), [Module 2A](modul2a.md) (training a small GPT, AdamW, learning rate), and [Module 2B](modul2b.md) (RoPE). Background on scaling laws is in [Theory: Foundations](../teori/fondasi.md), section Scaling.
- **Files from earlier modules:** the tokenizer vocabulary `tokenizer/bpe_idwiki_4000.json` (Module 1), the token data `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Module 2A), and the checkpoint `ckpt/modul2_rope.pt` (Module 2B).
- **To run the notebook:** an NVIDIA GPU with bf16 support (Ampere generation or newer), the `nvidia-smi` program, and about 27 minutes. Details are in the Download section.

**Setup code.** Step 0 of the notebook loads the measuring tools, tokenizer and data, model, and training functions from earlier modules, then checks the Module 2B checkpoint. The code is in the blocks below, closed by default.

??? example "Setup code 1: measuring tools"

    ```python
    # ═══ Setup 1: alat ukur (dari Modul 0) ═══
    import sys, os, time, json, math, random, csv, datetime, copy, subprocess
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

    # semua hasil training Modul 6 dicatat di sini (Langkah 2 dan 3 memakai file sendiri)
    LOG = "results/modul6.csv"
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

??? example "Setup code 3: GPT model with RoPE"

    ```python
    # ═══ Setup 3: RoPE + model GPT (dari Modul 2B, langsung memakai RoPE) ═══
    # Sama dengan model RoPE di Modul 2B. Ukuran model diatur lewat GPTConfig: n_layer, n_head, n_embd.
    # head_dim = n_embd / n_head; di modul ini selalu 64 (384/6, 256/4, 512/8).
    from dataclasses import dataclass

    # ── RoPE (Modul 2B langkah 7b) ──
    #   rope_cos_sin → cos, sin [T, 32];  apply_rope → putar q atau k [..., T, 64]
    ROPE_BASE = 10000.0
    _rope_cache = {}
    def rope_cos_sin(T, hd, device):
        kunci = (T, hd, str(device))
        if kunci not in _rope_cache:
            freq = 1.0 / ROPE_BASE ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
            sudut = torch.arange(T, dtype=torch.float32)[:, None] * freq[None, :]
            _rope_cache[kunci] = (sudut.cos().to(device), sudut.sin().to(device))
        return _rope_cache[kunci]

    def apply_rope(x, cos, sin):
        d2 = x.shape[-1] // 2
        xf = x.float()
        x1, x2 = xf[..., :d2], xf[..., d2:]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)

    # ── attention_core: q, k, v [B, h, T, 64] → y [B, h, T, 64] ──
    #   putar q, k memakai RoPE → SDPA causal (PyTorch otomatis memakai flash kalau bisa)
    def attention_core(attn, q, k, v):
        cos, sin = rope_cos_sin(q.shape[-2], q.shape[-1], q.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    @dataclass
    class GPTConfig:
        vocab_size: int = VOCAB_SIZE    # 4001
        block_size: int = BLOCK_SIZE    # 256
        n_layer: int = 6
        n_head: int = 6
        n_embd: int = 384
        pos: str = "rope"

    class CausalSelfAttention(nn.Module):
        def __init__(self, n_embd, n_head, block_size, pos="rope"):
            super().__init__()
            self.n_head, self.pos = n_head, pos
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))   # tidak dipakai; ada supaya ckpt lama bisa dimuat

        def forward(self, x):
            B, T, C = x.shape
            q, k, v = self.c_attn(x).split(C, dim=2)
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # [B, h, T, 64]
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            y = attention_core(self, q, k, v)
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.c_proj(y)

    class MLP(nn.Module):
        def __init__(self, n_embd):
            super().__init__()
            self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
            self.gelu = nn.GELU()
            self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)
        def forward(self, x):
            return self.c_proj(self.gelu(self.c_fc(x)))

    class Block(nn.Module):
        def __init__(self, n_embd, n_head, block_size, pos="rope"):
            super().__init__()
            self.ln_1 = nn.LayerNorm(n_embd, bias=False)
            self.attn = CausalSelfAttention(n_embd, n_head, block_size, pos)
            self.ln_2 = nn.LayerNorm(n_embd, bias=False)
            self.mlp = MLP(n_embd)
        def forward(self, x):
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x

    class GPT(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)          # tidak ada wpe: posisi dari RoPE
            self.h = nn.ModuleList([Block(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.pos)
                                    for _ in range(cfg.n_layer)])
            self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight                         # weight tying
            self.apply(self._init_weights)
            for nama, p in self.named_parameters():
                if nama.endswith("c_proj.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        def _init_weights(self, m):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx, targets=None):
            x = self.wte(idx)                                             # [B, T, n_embd]
            for block in self.h:
                x = block(x)
            logits = self.lm_head(self.ln_f(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    count_params = lambda m: sum(p.numel() for p in m.parameters())
    print(f"GPT RoPE: {count_params(GPT(GPTConfig())):,} parameter")
    ```

??? example "Setup code 4: training and evaluation functions"

    ```python
    # ═══ Setup 4: training dan evaluate (dari Modul 2A langkah 5, dengan opsi baru untuk Modul 6) ═══

    # ── Jadwal learning rate ──
    #   make_schedule() → dict, bawaan: {"jenis": "cosine", "lr_max": 1e-3, "lr_min": 1e-4, "warmup": 200,
    #                                    "total": 3000, "decay_frac": 0.2}
    #   "cosine": warmup linear → turun mengikuti kurva cosinus sampai lr_min (sama dengan Modul 2A)
    #   "wsd"   : warmup linear → konstan lr_max (stable) → turun linear ke lr_min di decay_frac step terakhir
    def make_schedule(jenis="cosine", lr_max=1e-3, lr_min=None, warmup=200, total=3000, decay_frac=0.2):
        if lr_min is None:
            lr_min = lr_max / 10                                         # bawaan: puncak / 10, 1e-3 → 1e-4
        return {"jenis": jenis, "lr_max": lr_max, "lr_min": lr_min, "warmup": warmup,
                "total": total, "decay_frac": decay_frac}

    def get_lr(step, sch):
        if step < sch["warmup"]:
            return sch["lr_max"] * (step + 1) / sch["warmup"]
        if sch["jenis"] == "cosine":
            rasio = (step - sch["warmup"]) / (sch["total"] - sch["warmup"])
            return sch["lr_min"] + 0.5 * (1 + math.cos(math.pi * rasio)) * (sch["lr_max"] - sch["lr_min"])
        if sch["jenis"] == "wsd":
            mulai_decay = round(sch["total"] * (1 - sch["decay_frac"]))   # 3.000 step × 0,8 → step 2.400
            if step < mulai_decay:
                return sch["lr_max"]
            rasio = (step + 1 - mulai_decay) / (sch["total"] - mulai_decay)   # step terakhir: rasio 1 → lr_min
            return sch["lr_max"] + rasio * (sch["lr_min"] - sch["lr_max"])
        raise ValueError(sch["jenis"])

    def make_optimizer(model, lr=1e-3, weight_decay=0.1):
        params = [p for p in model.parameters() if p.requires_grad]
        grup = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
                {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
        return torch.optim.AdamW(grup, lr=lr, betas=(0.9, 0.95), fused=True)

    # ── Presisi: nama → (mode matmul fp32, pakai autocast bf16?) ──
    #   fp32 : matmul fp32 penuh, tanpa Tensor Core
    #   tf32 : tensor tetap fp32, matmul di Tensor Core dengan mantissa 10 bit
    #   bf16 : autocast bf16, setting semua modul sebelumnya; weight dan state optimizer tetap fp32
    PRESISI = {"fp32": ("highest", False), "tf32": ("high", False), "bf16": ("highest", True)}

    BYTE_PER_TOKEN_VAL = meta["n_byte_val"] / meta["n_token_val"]     # 3,31

    @torch.no_grad()
    def evaluate(model, n_batch=None, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
        """val loss + bpb pada chunk val yang tetap (tidak acak), selalu dengan autocast bf16."""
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

    def ke_cpu(x):                                                       # salin tensor (juga di dalam dict/list) ke CPU
        if torch.is_tensor(x):
            return x.detach().to("cpu", copy=True)
        if isinstance(x, dict):
            return {k: ke_cpu(v) for k, v in x.items()}
        if isinstance(x, list):
            return [ke_cpu(v) for v in x]
        return x

    def train_model(cfg, nama, sch=None, max_steps=None, presisi="bf16", compile=False, ukur=None,
                    eval_every=250, log_every=50, print_every=500, seed=42, snapshot_at=(), resume=None):
        """Training GPT, mengembalikan (model, riwayat, hasil).
        sch         : jadwal dari make_schedule(); bawaan cosine 1e-3 → 1e-4, warmup 200, 3.000 step
        max_steps   : jumlah step; bawaan sch["total"]
        presisi     : "fp32", "tf32", atau "bf16"
        compile     : True → model dibungkus torch.compile
        ukur        : (step_a, step_b) → speed juga diukur khusus untuk step_a sampai step_b − 1
        eval_every  : val loss (20 batch) setiap sekian step; 0 = hanya di akhir
        snapshot_at : step tempat salinan weight, state optimizer, dan state RNG disimpan di riwayat["snapshot"]
        resume      : (snapshot, step_mulai) → lanjut dari snapshot, bukan dari weight acak
        """
        sch = sch or make_schedule()
        max_steps = max_steps or sch["total"]
        mode_matmul, pakai_autocast = PRESISI[presisi]
        torch.set_float32_matmul_precision(mode_matmul)
        set_seed(seed)
        model = GPT(cfg).to(device)
        opt = make_optimizer(model)
        step_mulai = 0
        if resume is not None:
            snap, step_mulai = resume
            model.load_state_dict(snap["model"])
            opt.load_state_dict(copy.deepcopy(snap["opt"]))
            torch.set_rng_state(snap["rng"])                             # urutan batch sama dengan run asal
        model_run = torch.compile(model) if compile else model
        riwayat = {"step": [], "train_loss": [], "grad_norm": [], "lr": [], "val_step": [], "val_loss": [],
                   "snapshot": {}, "jam_ukur": None}
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t_mulai = time.perf_counter()
        t_step0 = t_a = t_b = jam_a = None
        try:
            for step in range(step_mulai, max_steps):
                if step in snapshot_at:                                   # salinan di RAM CPU, tidak menambah memori GPU
                    riwayat["snapshot"][step] = {"model": ke_cpu(model.state_dict()), "opt": ke_cpu(opt.state_dict()),
                                                 "rng": torch.get_rng_state()}
                if ukur and step == ukur[0]:
                    torch.cuda.synchronize(); t_a = time.perf_counter(); jam_a = time.time()
                if ukur and step == ukur[1]:
                    torch.cuda.synchronize(); t_b = time.perf_counter(); riwayat["jam_ukur"] = (jam_a, time.time())
                lr = get_lr(step, sch)
                for g in opt.param_groups:
                    g["lr"] = lr
                xb, yb = get_batch("train")
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=pakai_autocast):
                    _, loss = model_run(xb, yb)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step == step_mulai:                                    # waktu step pertama (termasuk compile)
                    torch.cuda.synchronize(); t_step0 = time.perf_counter() - t_mulai
                if step % log_every == 0 or step == max_steps - 1:
                    riwayat["step"].append(step); riwayat["train_loss"].append(loss.item())
                    riwayat["grad_norm"].append(norm.item()); riwayat["lr"].append(lr)
                    if step % print_every == 0 or step == max_steps - 1:
                        print(f"step {step:5} | loss {loss.item():.3f} | lr {lr:.1e} | grad_norm {norm:.2f}"
                              f" | {time.perf_counter() - t_mulai:5.0f} s")
                if (eval_every and step > 0 and step % eval_every == 0) or step == max_steps - 1:
                    vl, _ = evaluate(model, n_batch=20)
                    riwayat["val_step"].append(step); riwayat["val_loss"].append(vl)
            torch.cuda.synchronize()
            durasi = time.perf_counter() - t_mulai
            vl, bpb = evaluate(model)
        finally:
            torch.set_float32_matmul_precision("highest")                # kembalikan ke bawaan
        token_per_step = BATCH_SIZE * BLOCK_SIZE                          # 32 × 256 = 8.192
        hasil = {"nama": nama, "n_embd": cfg.n_embd, "n_layer": cfg.n_layer, "jadwal": sch["jenis"],
                 "lr_max": sch["lr_max"], "steps": max_steps, "presisi": presisi, "compile": compile,
                 "val_loss": round(vl, 4), "bpb": round(bpb, 4),
                 "tok_per_s": round((max_steps - step_mulai) * token_per_step / durasi),
                 "tok_per_s_ukur": round((ukur[1] - ukur[0]) * token_per_step / (t_b - t_a)) if ukur else None,
                 "detik_step0": round(t_step0, 2), "peak_mb": round(peak_mb()), "menit": round(durasi / 60, 1),
                 "seed": seed}
        ukur_txt = f" | {hasil['tok_per_s_ukur']:,} tok/s (step {ukur[0]}–{ukur[1] - 1})" if ukur else ""
        print(f"SELESAI {nama}: val_loss {vl:.4f} | bpb {bpb:.4f} | {hasil['tok_per_s']:,} tok/s (seluruh run){ukur_txt}"
              f" | peak {hasil['peak_mb']} MB | {hasil['menit']} menit")
        return model, riwayat, hasil

    def save_ckpt(model, path):
        torch.save({"cfg": model.cfg.__dict__, "state": model.state_dict()}, path)

    def load_ckpt(path):
        """Load checkpoint dari save_ckpt() → model siap dipakai."""
        ck = torch.load(path, map_location=device)
        model = GPT(GPTConfig(**ck["cfg"])).to(device)
        model.load_state_dict(ck["state"])
        return model
    print("alat training siap")
    ```

??? example "Setup code 5: check of the Module 2B checkpoint"

    ```python
    # ═══ Setup 5: cek checkpoint RoPE dari Modul 2B harus menghasilkan angka yang sama ═══
    model_rope = load_ckpt("ckpt/modul2_rope.pt")
    vl, bpb = evaluate(model_rope)
    print(f"rope (dari ckpt): val_loss {vl:.4f} | bpb {bpb:.4f}   ← Modul 2B: 2.9034 | 1.2636")
    del model_rope; torch.cuda.empty_cache()                             # supaya peak memory di langkah berikutnya bersih
    ```

## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 1 | How many FLOPs does training the lab model need, and what share of the GPU's capability is used? | 80,027,136 FLOPs per token, 1.967 × 10¹⁵ FLOPs for 3,000 steps (Formula); MFU 35.0–38.1% |
| 2 | How much do fp32, tf32, and bf16 matter? | bf16 is 2.21 times faster than fp32, peak memory 646 MB lower, same val loss (+0.0005) |
| 3 | Does `torch.compile` speed up training on this laptop? | 1.41 times faster after a 21.4-second compile; pays off after about 967 steps |
| 4 | Which peak learning rate is best among 3e-4, 1e-3, and 3e-3? | 3e-3 (val loss 3.1629 at 1,500 steps); the "too large" side was not reached |
| 5 | How do the cosine and WSD schedules differ? | WSD 2.8639, cosine 2.9034; a 300-step decay branch from a WSD snapshot 3.1352, cosine at 1,500 steps 3.2668 |
| 6 | At equal compute, a small model with many tokens or a large model with few tokens? | the smallest model wins: 2.8183 (5.7 million parameters), 2.9034 (12.2 million), 3.0585 (20.9 million) |
| 7 | Which recipe is recommended, and what are the limits? | results table, recommendations, and limits |

!!! note "Number labels"
    Every number carries a label for where it comes from: **Measured** (output of the notebook), **Formula** (computed, with the arithmetic shown), **Estimate** (a rough figure or a suspected cause that was not measured), and **Literature** (from a paper, official document, or product specification). The definitions are on the [home page](../index.md).

## Glossary

| Term | Meaning | Example in this module |
|---|---|---|
| FLOP (floating point operation) | One arithmetic operation on a decimal number: one addition or one multiplication. The plural is written FLOPs. | multiplying [1 × 384] by [384 × 1,152] takes 2 × 384 × 1,152 FLOPs |
| FLOP/s, TFLOPS | Compute speed: FLOPs per second. 1 TFLOPS = 10¹² FLOPs per second. | bf16 peak of the RTX 4050 Laptop about 24 TFLOPS |
| N | Number of model parameters. | 12,158,208 |
| D | Number of tokens used for training. | 3,000 steps × 8,192 tokens = 24,576,000 |
| C (compute) | Total training FLOPs. The rough formula is C ≈ 6 × N × D. | Step 6 |
| Forward pass, backward pass | Forward: computing the output and loss from the input. Backward: computing the gradient of the loss with respect to every weight and activation. | |
| Matmul | Matrix multiplication. Almost all FLOPs in an LLM come from matmuls. | |
| Embedding, `wte` | A table of vectors: one row of 384 numbers for each token in the vocabulary. Looking up a row takes no FLOPs. | 4,001 × 384 = 1,536,384 parameters |
| `lm_head`, weight tying | `lm_head` is the last matmul, which turns a 384-number vector into 4,001 logits. With weight tying, `lm_head` uses the same weights as the embedding. | |
| Non-embedding parameters | Parameters other than the embedding. Kaplan et al. (2020) use this number as N. | 10,621,824 |
| Peak (theoretical peak) | The highest FLOP/s a GPU can reach according to its specification. | |
| MFU (Model FLOPs Utilization) | The FLOP/s the model needs (from the formula and measured tok/s) divided by the GPU's peak FLOP/s. | Step 1 |
| SM, Tensor Core | An SM (streaming multiprocessor) is one compute unit inside the GPU. Each Ada-generation SM has 4 Tensor Cores, special units for low-precision matmuls. | RTX 4050 Laptop: 20 SMs, 80 Tensor Cores |
| Clock | The GPU's operating frequency in MHz. Peak FLOP/s is proportional to the clock. | 1,605–2,370 MHz according to the specification |
| Power, TGP | Electrical power used by the GPU, in watts. Laptops cap GPU power (TGP, Total Graphics Power), so the clock differs between laptops. | 35–115 W for the RTX 4050 Laptop |
| fp32, tf32, bf16, fp16 | 32-bit floating point, the TensorFloat-32 matmul mode, bfloat16, and float16. | Step 2 |
| Sign, exponent, mantissa | The three bit fields of a floating point number: sign, range (power), and precision (digits). | bf16: 1 + 8 + 7 bits |
| eps | The gap between 1 and the next number a format can store. | bf16: 0.0078 |
| Autocast, mixed precision | Autocast makes PyTorch run matmuls in bf16 while weights stay stored in fp32. The technique is called mixed precision. | |
| Activation | The intermediate result of each layer in the forward pass, stored for the backward pass. This is what takes the most memory during training. | |
| Peak memory | The highest GPU memory use during training, in MB. | |
| Speed (tok/s) | Tokens per second during training. | |
| Kernel, kernel fusion | A kernel is one small program run on the GPU. Kernel fusion merges several operations into one kernel so intermediate results need not be written to memory and read back. | |
| `torch.compile`, Triton | `torch.compile` records the model as a graph and then builds new, fused kernels. Those kernels are written in Triton, a language for GPU kernels. | Step 3 |
| Learning rate (lr), peak lr | How much the weights change at each step. The peak lr is the highest value during training. | 1e-3 = 0.001 |
| Sweep | Running the same training several times with one setting varied, to find the best value. | lr 3e-4, 1e-3, 3e-3 |
| Schedule | The rule for the learning rate value at each step. | |
| Warmup | The first part of the schedule: lr rises linearly from almost 0 to the peak lr. | 200 steps |
| Cosine decay | After warmup, lr falls along half a cosine wave to the minimum lr at the last step. | 1e-3 to 1e-4 |
| WSD (warmup-stable-decay) | A three-phase schedule: warmup, stable (lr constant at the peak), then decay (lr falls quickly to the minimum at the end). | decay over the last 20% of steps |
| Snapshot, branch | Snapshot: a copy of the weights, optimizer state, and RNG state at one step. Branch: a new training run continued from a snapshot with another schedule. | branch from step 1,200 |
| Optimizer state | The values AdamW keeps for each parameter (the running average of the gradient and of its square). | |
| RNG state | The position of the random number generator. Saved so the batch order after resuming matches the original run. | |
| AdamW, weight decay | AdamW is the standard optimizer for LLMs. Weight decay pulls the weights slightly towards 0 at each step. | betas (0.9; 0.95), weight decay 0.1 |
| grad_norm, gradient clipping | grad_norm: the total length of the gradient vector. Gradient clipping cuts the gradient so its length is at most 1.0. | |
| Loss, val loss | Loss measures how wrong the next-token guesses are; lower is better. Val loss is the loss on validation data not used for training. | 2.9034 for the baseline |
| bpb (bits per byte) | Val loss in bits per byte of text: val loss / ln 2 / bytes per token. | 1.2636 for the baseline |
| Baseline | The reference run that other runs are compared with. | RoPE from Module 2B, 3,000 steps |
| Scaling law | An empirical formula linking loss with N, D, and C. | |
| Compute-optimal, Chinchilla | The split of N and D that gives the lowest loss for a given C. Chinchilla (Hoffmann et al., 2022) found that N and D should grow together, at about 20 tokens per parameter. | Step 6 |
| Tokens per parameter | D / N. | baseline: 24,576,000 / 12,158,208 = 2.02 |
| Epoch | One pass over the whole training data. | training data: 84,984,943 tokens |
| Seed | The starting number of the random number generator. The same seed gives the same initial weights and data order. | 42 in all training runs |

## Step 1: computing training cost and MFU

Almost all computation in an LLM is matmul. For one token passing through a linear layer, every weight is used in exactly one multiplication and one addition, so the forward pass takes 2 FLOPs per weight per token. The backward pass takes twice the forward, because each linear layer has two matmuls in the backward pass: one for the gradient with respect to the input (sent back to the previous layer) and one for the gradient with respect to the weights (used by the optimizer). Each costs 2 FLOPs per weight per token.

The total is 2 (forward) + 4 (backward) = 6 FLOPs per parameter per token. For a model with N parameters trained on D tokens (Formula):

$$C \approx 6 \times N \times D$$

This formula ignores computation that is not multiplication by a weight. The largest such part is attention: q · k for all token pairs and weights × v. Per token and per layer, the two matmuls each take 2 × T × `n_embd` FLOPs in the forward pass; times 3 for forward and backward, the attention term per token is 12 × `n_layer` × `n_embd` × T (Formula). This way of counting is used in the Chinchilla paper (Appendix F), the PaLM paper (Appendix B), and the `estimate_mfu` function in nanoGPT (Literature). The formula counts the full T × T score table; with the causal mask, FlashAttention skips future blocks ([Module 3](modul3.md)), so the actual attention work is about half (Estimate).

**Which N?** Kaplan et al. (2020) use non-embedding parameters, because looking up an embedding row takes no FLOPs. Chinchilla and this module use all parameters, because with weight tying the embedding weights are still used in the `lm_head` matmul (4,001 × 384 per token).

**Example count for one layer (Formula, d = 384):**

| Weight | Size | Count |
|---|---|---|
| `c_attn` (q, k, v) | 384 × 1,152 | 3d² = 442,368 |
| `c_proj` attention | 384 × 384 | d² = 147,456 |
| `c_fc` MLP | 384 × 1,536 | 4d² = 589,824 |
| `c_proj` MLP | 1,536 × 384 | 4d² = 589,824 |
| total | | 12d² = 1,769,472 |

??? example "Code for step 1: FLOPs per token from the config"

    ```python
    # ── FLOPs training per token dari config ──
    #   N_total  : semua parameter (embedding dihitung sekali karena weight tying)
    #   N_emb    : embedding wte = vocab × n_embd = 4.001 × 384
    #   N_nonemb : N_total − N_emb (semua weight di block + LayerNorm)
    #   matmul per token memakai weight block (N_nonemb) + lm_head (weight yang sama dengan wte) → ≈ N_total
    #   FLOP per token ≈ 6 × N  +  12 × n_layer × n_embd × T   (suku kedua: attention q·k dan bobot × v)
    def flops_info(cfg, T=BLOCK_SIZE):
        m = GPT(cfg)
        n_total = count_params(m)
        n_emb = m.wte.weight.numel()
        f_attn = 12 * cfg.n_layer * cfg.n_embd * T
        return {"N_total": n_total, "N_emb": n_emb, "N_nonemb": n_total - n_emb,
                "f_6N": 6 * n_total, "f_attn": f_attn, "f_token": 6 * n_total + f_attn}

    cfg0 = GPTConfig()
    fi = flops_info(cfg0)
    TOKEN_PER_STEP = BATCH_SIZE * BLOCK_SIZE                               # 8.192
    print(f"N_total  (semua parameter)      : {fi['N_total']:>14,}")
    print(f"N_emb    (wte, 4.001 × 384)     : {fi['N_emb']:>14,}")
    print(f"N_nonemb (tanpa embedding)      : {fi['N_nonemb']:>14,}")
    print(f"  per layer 12 × 384²           : {12 * 384**2:>14,}  × 6 layer = {6 * 12 * 384**2:,}")
    print()
    print("FLOP per token                  :")
    print(f"  forward  2N                   : {2 * fi['N_total']:>14,}")
    print(f"  backward 4N                   : {4 * fi['N_total']:>14,}")
    print(f"  6N                            : {fi['f_6N']:>14,}")
    print(f"  attention 12 × 6 × 384 × 256  : {fi['f_attn']:>14,}  ({fi['f_attn'] / fi['f_token']:.1%} dari total)")
    print(f"  total                         : {fi['f_token']:>14,}")
    print(f"  (6 × N_nonemb, cara Kaplan    : {6 * fi['N_nonemb']:>14,})")
    print()
    f_step = fi["f_token"] * TOKEN_PER_STEP
    print(f"FLOP per step (× {TOKEN_PER_STEP:,} token)   : {f_step:.3e}")
    print(f"FLOP 3.000 step                 : {f_step * 3000:.3e}")
    ```

**Result from the config (Formula):**

| Quantity | Value |
|---|---|
| N_total (all parameters) | 12,158,208 |
| N_emb (`wte`, 4,001 × 384) | 1,536,384 |
| N_nonemb | 10,621,824 = 6 layers × 1,769,472 + 4,992 LayerNorm weights |
| Forward, 2N per token | 24,316,416 FLOPs |
| Backward, 4N per token | 48,632,832 FLOPs |
| 6N per token | 72,949,248 FLOPs |
| Attention, 12 × 6 × 384 × 256 per token | 7,077,888 FLOPs (8.8% of the total) |
| Total per token | 80,027,136 FLOPs |
| Per step (× 8,192 tokens) | 6.556 × 10¹¹ FLOPs |
| 3,000 steps | 1.967 × 10¹⁵ FLOPs |

**How to read the count:**

- The backward pass takes two thirds of the computation (4N of 6N). That is why inference (forward only) needs about a third of the training FLOPs per token.
- The attention term is only 8.8% in the lab model, because T = 256 is small relative to `n_embd` = 384. The ratio of the attention term to 6N is roughly T / (6 × `n_embd`) = 256 / 2,304 = 0.11 (Formula, without the embedding). At T = 4,096 with the same model, the attention term becomes 12 × 6 × 384 × 4,096 = 113,246,208 FLOPs per token, larger than 6N (Formula).
- With N excluding the embedding (the Kaplan way), 6N becomes 63,730,944, about 13% smaller. The gap is the `lm_head` matmul, which the GPU still does for every token.

**MFU.** MFU (Model FLOPs Utilization) is the FLOP/s the model needs divided by the GPU's peak FLOP/s (Formula):

$$\text{MFU} = \frac{\text{tok/s} \times \text{FLOP per token}}{\text{peak FLOP/s}}$$

MFU does not count extra work that is not in the formula, so it measures how efficiently training uses the GPU for the computation the model actually needs.

**Peak bf16 of the RTX 4050 Laptop.** NVIDIA does not publish a bf16 TFLOPS figure for this laptop GPU, so we derive it from two official sources:

| Fact | Value | Source |
|---|---|---|
| RTX 4090: Tensor Cores, boost clock | 512 Tensor Cores, 2,520 MHz | NVIDIA Ada GPU Architecture whitepaper, Appendix A, Table 2 (Literature) |
| RTX 4090: bf16 Tensor TFLOPS, fp32 accumulate, dense | 165.2 | same whitepaper (Literature) |
| RTX 4090: FP8 Tensor TFLOPS, fp16 accumulate, sparse | 1,321.2 (8 times the bf16 figure) | same whitepaper (Literature) |
| RTX 4050 Laptop: CUDA cores, boost clock, AI TOPS | 2,560 CUDA cores, 1,605–2,370 MHz, 194 AI TOPS | GeForce Laptop comparison page on nvidia.com (Literature) |

From these numbers (Formula):

- One Ada-generation Tensor Core does 165.2 × 10¹² / (512 × 2,520 × 10⁶) = 128 bf16 FLOPs per clock.
- The RTX 4050 Laptop has 2,560 / 128 = 20 SMs, × 4 Tensor Cores per SM = 80 Tensor Cores.
- The peak is 80 × 128 × clock. At 2,370 MHz: 24.3 TFLOPS. At 1,605 MHz: 16.4 TFLOPS.
- Cross-check: on the RTX 4090, the AI TOPS figure equals the FP8 sparse figure, 8 times bf16 dense. For the RTX 4050 Laptop: 194 / 8 = 24.25 TFLOPS, matching the clock calculation at 2,370 MHz.

**Experiment.** The notebook runs bf16 training for 110 steps and measures speed over steps 40–99 (60 steps), while `nvidia-smi` in a separate process records the GPU clock and power every 200 ms. MFU is computed against four peak figures: the specification at 2,370 MHz, the specification at 1,605 MHz, the measured clock, and the bf16 4,096 × 4,096 matmul measured in [Module 0](modul0.md) (21.2 TFLOPS, the practical limit of a large matmul on this laptop).

??? example "Code for step 1: measure speed and clock, then compute MFU"

    ```python
    # ── Ukur speed training bf16 di 60 step (step 40–99), sambil membaca clock GPU dengan nvidia-smi ──
    #   nvidia-smi berjalan di proses terpisah, mencatat waktu, clock SM (MHz), dan daya (W) setiap 200 ms
    STEPS_MFU, UKUR_MFU = 110, (40, 100)
    smi = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,clocks.sm,power.draw",
                            "--format=csv,noheader,nounits", "-lms", "200"], stdout=subprocess.PIPE, text=True)
    try:
        m, riw_mfu, h_mfu = train_model(cfg0, "mfu_bf16", sch=make_schedule(total=STEPS_MFU), ukur=UKUR_MFU,
                                         eval_every=0, print_every=1000)
    finally:
        smi.terminate()
        smi_baris = smi.communicate()[0].strip().splitlines()
    del m; torch.cuda.empty_cache()

    # ── clock dan daya selama jendela ukur ──
    jam_a, jam_b = riw_mfu["jam_ukur"]
    clock, daya = [], []
    for baris in smi_baris:
        try:
            ts, c, p = [s.strip() for s in baris.split(",")]
            t = datetime.datetime.strptime(ts, "%Y/%m/%d %H:%M:%S.%f").timestamp()
        except ValueError:
            continue
        if jam_a <= t <= jam_b:
            clock.append(float(c)); daya.append(float(p))
    clock_med = float(np.median(clock)) if clock else None
    print(f"\nsampel nvidia-smi di jendela ukur: {len(clock)} | clock SM median {clock_med} MHz"
          f" | daya median {np.median(daya) if daya else float('nan'):.1f} W")

    # ── MFU = FLOP/s terukur / FLOP/s puncak ──
    #   puncak bf16 Tensor Core (akumulasi fp32) = 80 Tensor Core × 128 FLOP per clock × clock
    FLOP_PER_CLOCK = 80 * 128                                               # 10.240 FLOP per clock untuk seluruh GPU
    flop_s = h_mfu["tok_per_s_ukur"] * fi["f_token"]
    flop_s_6n = h_mfu["tok_per_s_ukur"] * fi["f_6N"]
    puncak = [("spesifikasi NVIDIA, boost 2.370 MHz", FLOP_PER_CLOCK * 2370e6),
              ("spesifikasi NVIDIA, base 1.605 MHz", FLOP_PER_CLOCK * 1605e6)]
    if clock_med:
        puncak.append((f"clock terukur {clock_med:.0f} MHz", FLOP_PER_CLOCK * clock_med * 1e6))
    puncak.append(("matmul bf16 terukur di Modul 0", 21.2e12))
    print(f"speed (step {UKUR_MFU[0]}–{UKUR_MFU[1] - 1}): {h_mfu['tok_per_s_ukur']:,} tok/s → {flop_s / 1e12:.2f} TFLOP/s (6N + attention)"
          f" | {flop_s_6n / 1e12:.2f} TFLOP/s (6N saja)\n")
    print(f"{'puncak yang dipakai':38} | puncak TFLOPS | MFU (6N + attn) | MFU (6N)")
    for nama_p, p in puncak:
        print(f"{nama_p:38} | {p / 1e12:13.2f} | {flop_s / p:15.1%} | {flop_s_6n / p:8.1%}")
    ```

**Result (Measured):**

| Quantity | Value |
|---|---|
| bf16 training speed, steps 40–99 | 106,030 tok/s |
| FLOP/s the model needs (106,030 × 80,027,136) | 8.49 TFLOP/s (6N only: 7.73 TFLOP/s) |
| Median SM clock during the measurement (23 `nvidia-smi` samples) | 2,175 MHz |
| Median GPU power | 59.0 W |

| Peak used | Peak | MFU (6N + attention) | MFU (6N only) |
|---|---|---|---|
| NVIDIA specification, 2,370 MHz (Literature + Formula) | 24.27 TFLOPS | 35.0% | 31.9% |
| NVIDIA specification, 1,605 MHz (Literature + Formula) | 16.44 TFLOPS | 51.6% | 47.1% |
| measured clock 2,175 MHz (Formula) | 22.27 TFLOPS | 38.1% | 34.7% |
| bf16 matmul 4,096 × 4,096, Module 0 (Measured) | 21.20 TFLOPS | 40.0% | 36.5% |

!!! warning "This peak figure is derived, not published"
    The bf16 peak of the RTX 4050 Laptop in the table is computed from the RTX 4090 whitepaper and the AI TOPS figure on NVIDIA's specification page, because NVIDIA does not publish a bf16 TFLOPS figure for this GPU. The clock also differs between laptops. That is why MFU is shown against four peak figures, not one.

**How to read the result:**

- **The lab model's MFU is about 35–40%**, depending on the peak used. The most honest figure for this laptop is 38.1%, against the peak at the clock the GPU actually ran at during the measurement. The GPU ran at 2,175 MHz with 59 W of power, below the maximum boost of 2,370 MHz. The GPU power limit on this laptop is 65 W (read with `nvidia-smi` outside the notebook), while NVIDIA gives a range of 35–115 W for this GPU. Other laptops will run at other clocks.
- **The 1,605 MHz row (51.6%) does not apply to this laptop**, because the GPU was measured running faster than that. The row shows how much MFU can shift when the wrong peak is used.
- **Why so far from 100%?** The large 4,096 × 4,096 matmul in Module 0 reaches 21.2 TFLOPS. The lab model is much smaller: its matmuls are [8,192 × 384] by [384 × 1,152], and between matmuls there are many small operations (LayerNorm, GELU, RoPE, cross entropy over 4,001 tokens) that each become their own kernel and are limited by memory speed, not compute speed (Estimate). Step 3 tests this guess.
- **Planning check:** at the 24.27 TFLOPS peak, 1.967 × 10¹⁵ FLOPs take 81 seconds. With an MFU of 35.0%, 3,000 steps take 81 / 0.350 = 231 seconds = 3.9 minutes (Formula). The baseline training in Step 5 takes 4.0 minutes, including evaluation every 250 steps.

## Step 2: fp32, tf32, and bf16 precision

A floating point number is stored in three bit fields: sign, exponent (range), and mantissa (precision). Module 0 covers them with examples. In short (Formula, eps = 2^−mantissa):

| Format | Total bits | Sign | Exponent | Mantissa | eps | Largest number | Bytes per number in memory |
|---|---|---|---|---|---|---|---|
| fp32 | 32 | 1 | 8 | 23 | 1.2 × 10⁻⁷ | 3.4 × 10³⁸ | 4 |
| tf32 | 19 | 1 | 8 | 10 | 9.8 × 10⁻⁴ | 3.4 × 10³⁸ | 4 (compute mode only) |
| bf16 | 16 | 1 | 8 | 7 | 7.8 × 10⁻³ | 3.4 × 10³⁸ | 2 |
| fp16 | 16 | 1 | 5 | 10 | 9.8 × 10⁻⁴ | 65,504 | 2 |

The three training modes compared:

| Mode | Weights stored as | Matmul format | Activations for backward | How to enable |
|---|---|---|---|---|
| fp32 | fp32 | full fp32, no Tensor Cores | fp32 | PyTorch default |
| tf32 | fp32 | Tensor Cores, input mantissa cut to 10 bits | fp32 | `torch.set_float32_matmul_precision("high")` |
| bf16 autocast | fp32 | bf16 Tensor Cores | mostly bf16 | `torch.autocast("cuda", dtype=torch.bfloat16)` |

With autocast, the master weights and AdamW states stay in fp32, so small updates are not lost to rounding. Sensitive operations, such as the softmax inside cross entropy and LayerNorm, are run by autocast in fp32. fp16 is not tried, because its range only reaches 65,504, so fp16 training needs an extra technique called loss scaling. Reference from Module 0 (Measured, 4,096 × 4,096 matmul): fp32 5.6 TFLOPS, tf32 10.7 TFLOPS, bf16 21.2 TFLOPS.

**Experiment.** Three 300-step runs (warmup 100, cosine 1e-3 to 1e-4), seed 42, identical except for precision. Speed is measured over steps 100–159, peak memory over the whole run, and val loss is computed at the end the same way for all three (always with bf16 autocast).

??? example "Code for step 2: three precisions"

    ```python
    # ── 3 presisi, setting lain sama: 300 step (warmup 100, cosine 1e-3 → 1e-4), seed 42 ──
    #   speed: step 100–159 (60 step) | peak memory: seluruh run | val loss: evaluate() penuh (bf16) setelah 300 step
    STEPS_PENDEK, UKUR = 300, (100, 160)
    sch_pendek = make_schedule(warmup=100, total=STEPS_PENDEK)
    hasil_presisi = {}
    for p in ["fp32", "tf32", "bf16"]:
        print(f"=== {p} ===")
        m, riw, h = train_model(cfg0, f"presisi_{p}", sch=sch_pendek, presisi=p, ukur=UKUR,
                                eval_every=0, print_every=100)
        log_result(h, path="results/modul6_presisi.csv")
        hasil_presisi[p] = (h, riw)
        del m; torch.cuda.empty_cache()
        print()

    # ── Tabel ──
    puncak_spek = FLOP_PER_CLOCK * 2370e6
    f32 = hasil_presisi["fp32"][0]
    print(f"presisi | tok/s (60 step) | vs fp32 | peak MB | MFU (spek) | train loss akhir | val loss | bpb")
    for p, (h, riw) in hasil_presisi.items():
        print(f"{p:7} | {h['tok_per_s_ukur']:15,} | {h['tok_per_s_ukur'] / f32['tok_per_s_ukur']:6.2f}× | {h['peak_mb']:7,} |"
              f" {h['tok_per_s_ukur'] * fi['f_token'] / puncak_spek:10.1%} | {riw['train_loss'][-1]:16.4f} |"
              f" {h['val_loss']:8.4f} | {h['bpb']:.4f}")
    ```

**Result (Measured):**

| Precision | Speed (steps 100–159) | Versus fp32 | Peak memory | MFU (against 24.27 TFLOPS) | Train loss step 299 | val loss | bpb |
|---|---|---|---|---|---|---|---|
| fp32 | 49,005 tok/s | 1.00× | 1,987 MB | 16.2% | 3.9085 | 4.3180 | 1.8792 |
| tf32 | 69,192 tok/s | 1.41× | 1,987 MB | 22.8% | 3.9085 | 4.3180 | 1.8792 |
| bf16 autocast | 108,099 tok/s | 2.21× | 1,341 MB | 35.6% | 3.9092 | 4.3185 | 1.8795 |

![Training speed per precision](../assets/charts/modul6_presisi.svg)

**How to read the result:**

- **bf16 does not hurt the loss.** The val loss gap between bf16 and fp32 is only +0.0005 (4.3185 − 4.3180), far below the ±0.02 tie threshold used in this lab. With the same seed and batch order, the three runs follow almost the same path. This is a 300-step result; all 3,000-step training in earlier modules also used bf16.
- **bf16 is 2.21 times faster than fp32, tf32 1.41 times.** On the large Module 0 matmul, the ratios are 3.8 times and 1.9 times. In lab-model training the ratios are smaller, because part of the time goes to operations other than matmul that Tensor Cores do not speed up (Estimate, the same reason as for MFU in Step 1).
- **bf16 saves 646 MB of peak memory (1,987 − 1,341), 32.5% less.** What shrinks is the activations: matmul results under autocast are stored in bf16 (2 bytes), not fp32 (4 bytes). Weights, gradients, and AdamW states stay in fp32: 12,158,208 × (4 + 4 + 8) bytes = 194,531,328 bytes ≈ 186 MB in all three runs (Formula).
- **tf32 saves no memory**, because tf32 is only a compute mode inside the matmul; tensors are still stored in 32 bits.
- **bf16 autocast is the right default** for GPUs that support it. tf32 gives a speed-up with one line of code when bf16 cannot be used yet.

## Step 3: `torch.compile`

Without compile, PyTorch runs the model one operation at a time (eager mode). Each small operation, for example the residual addition, GELU, or the RoPE multiplication, becomes its own GPU kernel that reads its input from GPU memory and writes its result back. For small operations, the time goes to reading and writing memory and launching kernels, not to computing.

`torch.compile(model)` records the forward and backward pass as a graph, then its built-in compiler (TorchInductor) builds new kernels in Triton. Several consecutive operations are merged into one kernel (kernel fusion), so intermediate results do not need to travel back and forth to memory. Large matmuls still use cuBLAS. The cost: compiling takes time at the first step, and can happen again every time the input shape or model mode changes.

**Experiment.** Exactly the same setting as the bf16 run in Step 2 (300 steps, seed 42, speed over steps 100–159), with the model wrapped in `torch.compile` and an empty compile cache.

??? example "Code for step 3: training with torch.compile"

    ```python
    # ── torch.compile: setting sama persis dengan run bf16 di Langkah 2 (300 step), model dibungkus torch.compile ──
    #   detik_step0 : waktu step pertama; untuk compile, termasuk waktu kompilasi forward dan backward
    #   kalau compile gagal di setup ini, error dicetak singkat dan notebook tetap lanjut
    #   cache compile diarahkan ke folder baru yang kosong, supaya waktu yang terukur adalah compile "dingin"
    #   (tanpa ini, kernel hasil run sebelumnya bisa dipakai ulang dan compile terlihat lebih cepat)
    import tempfile
    folder_cache = tempfile.mkdtemp(prefix="modul6_compile_")
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(folder_cache, "inductor")
    os.environ["TRITON_CACHE_DIR"] = os.path.join(folder_cache, "triton")
    hasil_compile = None
    try:
        m, riw, h = train_model(cfg0, "compile_bf16", sch=sch_pendek, presisi="bf16", compile=True, ukur=UKUR,
                                eval_every=0, print_every=100)
        hasil_compile = h
        log_result(hasil_presisi["bf16"][0], path="results/modul6_compile.csv")
        log_result(h, path="results/modul6_compile.csv")
        del m
    except Exception as e:
        pesan = str(e).strip().splitlines()
        print(f"torch.compile GAGAL: {type(e).__name__}: {pesan[0][:300] if pesan else ''}")
    torch._dynamo.reset(); torch.cuda.empty_cache()

    # ── Tabel: tanpa compile (bf16 dari Langkah 2) vs dengan compile ──
    h0 = hasil_presisi["bf16"][0]
    print(f"\n{'varian':14} | step pertama | tok/s (60 step) | peak MB | val loss")
    print(f"{'tanpa compile':14} | {h0['detik_step0']:10.2f} s | {h0['tok_per_s_ukur']:15,} | {h0['peak_mb']:7,} | {h0['val_loss']:.4f}")
    if hasil_compile:
        h = hasil_compile
        print(f"{'torch.compile':14} | {h['detik_step0']:10.2f} s | {h['tok_per_s_ukur']:15,} | {h['peak_mb']:7,} | {h['val_loss']:.4f}")
        print(f"\nwaktu compile ≈ {h['detik_step0'] - h0['detik_step0']:.1f} s | speed {h['tok_per_s_ukur'] / h0['tok_per_s_ukur']:.2f}×"
              f" | balik modal setelah ≈ {(h['detik_step0'] - h0['detik_step0']) / (TOKEN_PER_STEP / h0['tok_per_s_ukur'] - TOKEN_PER_STEP / h['tok_per_s_ukur']):,.0f} step"
              if h['tok_per_s_ukur'] > h0['tok_per_s_ukur'] else "\ncompile tidak lebih cepat di sini")
    ```

**Result (Measured):** compile works on this setup (WSL2, PyTorch 2.14, Triton 3.8).

| Variant | First step time | Speed (steps 100–159) | Peak memory | val loss |
|---|---|---|---|---|
| without compile (bf16 from Step 2) | 0.13 s | 108,099 tok/s | 1,341 MB | 4.3185 |
| `torch.compile` | 21.49 s | 152,590 tok/s | 1,152 MB | 4.3184 |

The output also contains the warning `Not enough SMs to use max_autotune_gemm mode`. It appears because this GPU has only 20 SMs, too few for the most aggressive matmul autotune mode. That mode is not used, so the warning does not affect the result.

**How to read the result:**

- **Speed rises 1.41 times** (152,590 / 108,099), and MFU against 24.27 TFLOPS rises from 35.6% to 152,590 × 80,027,136 / 24.27 × 10¹² = 50.3% (Formula). The matmuls are the same (still cuBLAS), so the speed-up comes from merged small operations. This supports the guess in Step 1 that most of the lost time is in operations other than matmul.
- **Peak memory drops 189 MB** (1,341 − 1,152), because merged kernels do not need to keep every intermediate result.
- **The loss is the same** (4.3184 and 4.3185): compile changes how things are computed, not what is computed.
- **The compile cost is about 21.4 seconds** (21.49 − 0.13). Each step saves 8,192 / 108,099 − 8,192 / 152,590 = 75.8 − 53.7 = 22.1 ms (Formula), so the compile cost is recovered after about 21.4 / 0.0221 ≈ 967 steps. For a 3,000-step run, compile saves about 3,000 × 22.1 ms − 21.4 s = 45 seconds out of 4 minutes (Formula).
- **When not to use it:** for experiments under about 1,000 steps or code that changes often, compile does not pay off. The other runs in this module stay without compile, so their speed can be compared with earlier modules.

## Step 4: learning rate sweep

The learning rate decides how much the weights change at each step. The pattern is almost always the same:

| lr | What happens |
|---|---|
| too small | loss falls safely but slowly; at the end of the step budget, the model has not got as far as it could |
| right | loss falls fastest without trouble |
| too large | updates overshoot; loss falls slowly or jumps around, grad_norm is often large, and in bad cases the loss jumps (loss spike) or training fails |

The best lr differs for each model, batch size, and training length. The most common way to find it is a sweep: short training runs with several lrs about 3 times apart, then the one with the lowest val loss is chosen.

**Experiment.** Three runs with peak lr 3e-4, 1e-3, and 3e-3, each 1,500 steps with a 200-step warmup and cosine down to peak lr / 10. Other settings match the baseline (seed 42, bf16, batch 32 × 256 tokens).

??? example "Code for step 4: learning rate sweep"

    ```python
    # ── Sweep learning rate puncak: 3e-4, 1e-3, 3e-3; masing-masing 1.500 step, warmup 200, cosine ke puncak / 10 ──
    #   setting lain sama dengan baseline (seed 42, bf16, batch 32 × 256 token)
    STEPS_LR = 1500
    hasil_lr = {}
    for lr in [3e-4, 1e-3, 3e-3]:
        print(f"=== lr puncak {lr:g} ===")
        m, riw, h = train_model(cfg0, f"lr{lr:g}_{STEPS_LR}", sch=make_schedule(lr_max=lr, total=STEPS_LR), print_every=250)
        log_result(h)
        hasil_lr[lr] = (h, riw)
        del m; torch.cuda.empty_cache()
        print()
    ```

??? example "Code for step 4: sweep table and charts"

    ```python
    # ── Tabel + grafik sweep learning rate ──
    #   train loss di grafik dihaluskan: rata-rata bergerak 5 titik (5 × 50 = 250 step)
    def halus(s, y, k=5):
        k = min(k, len(y))
        ys = np.convolve(y, np.ones(k) / k, mode="valid")
        return s[len(s) - len(ys):], ys

    print("lr puncak | lr akhir | val loss (step 500) | val loss akhir | bpb    | selisih vs 1e-3 | grad_norm maks setelah warmup")
    ref = hasil_lr[1e-3][0]["val_loss"]
    for lr, (h, riw) in hasil_lr.items():
        v500 = riw["val_loss"][riw["val_step"].index(500)] if 500 in riw["val_step"] else float("nan")
        gn = max((g for s, g in zip(riw["step"], riw["grad_norm"]) if s >= 200), default=float("nan"))
        print(f"{lr:9g} | {lr / 10:8g} | {v500:19.4f} | {h['val_loss']:14.4f} | {h['bpb']:.4f} | {h['val_loss'] - ref:+15.4f} | {gn:6.2f}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    for lr, (h, riw) in hasil_lr.items():
        s = riw["step"]
        ax[0].plot([get_lr(t, make_schedule(lr_max=lr, total=STEPS_LR)) for t in range(STEPS_LR)], label=f"{lr:g}")
        ax[1].plot(*halus(s, riw["train_loss"]), label=f"{lr:g}")
        ax[2].plot(riw["val_step"], riw["val_loss"], "o-", label=f"{lr:g}")
    ax[0].set_yscale("log"); ax[0].set_title("learning rate"); ax[1].set_title("train loss (dihaluskan)")
    ax[2].set_title("val loss (20 batch)"); ax[1].set_ylim(2.8, 5); ax[2].set_ylim(2.9, 4.5)
    for a in ax:
        a.set_xlabel("step"); a.grid(alpha=0.3); a.legend(title="lr puncak")
    plt.tight_layout(); plt.show()
    ```

**Result (Measured):** all three runs finished without loss spikes, 2.0 minutes each.

| Peak lr | Final lr | val loss step 500 (20 batches) | Final val loss | bpb | Difference from 1e-3 | Max grad_norm after warmup |
|---|---|---|---|---|---|---|
| 3e-4 | 3e-5 | 4.4267 | 3.7206 | 1.6192 | +0.4538 | 1.92 |
| 1e-3 | 1e-4 | 4.1345 | 3.2668 | 1.4217 | 0 | 1.05 |
| 3e-3 | 3e-4 | 4.1333 | 3.1629 | 1.3765 | −0.1039 | 0.87 |

![Learning rate sweep, 1,500 steps](../assets/charts/modul6_lr.svg)

**How to read the result:**

- **3e-4 is too small.** Its val loss is 0.4538 higher than 1e-3. The model learns safely but too slowly for a 1,500-step budget.
- **3e-3 beats 1e-3 in this sweep**, by 0.1039, five times the ±0.02 tie threshold. So the lr of 1e-3 used since Module 2A is not the best for this model. At step 500 the two are equal (4.1345 and 4.1333); the gap appears midway, while lr 3e-3 is still high.
- **The "too large" side was not reached in this range.** There are no loss spikes, and the maximum grad_norm is actually smallest at lr 3e-3 (0.87). Evidence for that side is in [Module 3](modul3.md): a 1,000-step run without QK-norm at lr 3e-2 (30 times 1e-3) ended at val loss 5.9127 (Measured, Module 3). So the best lr for the lab model lies between 3e-3 and 3e-2. To find it, the sweep needs to continue with 1e-2.
- **A short sweep has limits.** This sweep is 1,500 steps with one seed, and the best lr for 1,500 steps is not necessarily the best lr for 3,000 steps or more (Estimate). That is why Steps 5 and 6 keep 1e-3, so their results can be compared with the baseline and the other modules.

## Step 5: cosine and WSD schedules

The two schedules compared:

| Phase | Cosine | WSD (warmup-stable-decay) |
|---|---|---|
| warmup | lr rises linearly from almost 0 to the peak | same |
| after warmup | lr starts falling right away along a cosine curve, reaching the minimum exactly at the last step | lr constant at the peak (stable phase) |
| end | | lr falls quickly to the minimum (decay phase), in this module linearly over the last 20% of steps |

<div class="viz" data-viz="lrschedule"></div>

The practical problem with cosine: the shape of the curve is set by the total number of steps. If after 3,000 steps we want to continue to 6,000 steps, the 3,000-step cosine curve has already fallen to the minimum, and training must start over with a 6,000-step curve. During the WSD stable phase, the lr does not depend on the training length. From any snapshot in the stable phase, we can run a short decay branch to get a finished model while the main run continues. MiniCPM (Hu et al., 2024) introduced WSD and used it to continue training without starting over. Hägele et al. (2024) showed that WSD with a decay over about the last 20% of steps matches cosine (Literature).

??? example "Code for step 5: two learning rate schedules"

    ```python
    # ── Dua jadwal untuk 3.000 step, puncak 1e-3 ──
    #   cosine : warmup 200 → cosine ke 1e-4 (baseline Modul 2B)
    #   wsd    : warmup 200 → konstan 1e-3 sampai step 2.400 → turun linear ke 1e-4 di 600 step terakhir (20%)
    STEPS_JADWAL = 3000
    sch_cos = make_schedule("cosine", total=STEPS_JADWAL)
    sch_wsd = make_schedule("wsd", lr_min=1e-4, total=STEPS_JADWAL, decay_frac=0.2)
    titik = [0, 199, 1000, 1500, 2399, 2400, 2700, STEPS_JADWAL - 1]
    print("  step | cosine   | wsd")
    for t in titik:
        print(f"{t:6} | {get_lr(t, sch_cos):.2e} | {get_lr(t, sch_wsd):.2e}")
    print(f"\nrata-rata lr: cosine {np.mean([get_lr(t, sch_cos) for t in range(STEPS_JADWAL)]):.2e}"
          f" | wsd {np.mean([get_lr(t, sch_wsd) for t in range(STEPS_JADWAL)]):.2e}")

    plt.figure(figsize=(7, 3.2))
    plt.plot([get_lr(t, sch_cos) for t in range(STEPS_JADWAL)], label="cosine")
    plt.plot([get_lr(t, sch_wsd) for t in range(STEPS_JADWAL)], label="WSD")
    plt.xlabel("step"); plt.ylabel("learning rate"); plt.grid(alpha=0.3); plt.legend(); plt.title("jadwal learning rate")
    plt.show()
    ```

**Two schedules for 3,000 steps, peak 1e-3 (Formula):**

| Step | Cosine | WSD |
|---|---|---|
| 0 | 5.00 × 10⁻⁶ | 5.00 × 10⁻⁶ |
| 199 (end of warmup) | 1.00 × 10⁻³ | 1.00 × 10⁻³ |
| 1,000 | 8.31 × 10⁻⁴ | 1.00 × 10⁻³ |
| 1,500 | 6.00 × 10⁻⁴ | 1.00 × 10⁻³ |
| 2,399 | 1.98 × 10⁻⁴ | 1.00 × 10⁻³ |
| 2,400 (start of WSD decay) | 1.98 × 10⁻⁴ | 9.99 × 10⁻⁴ |
| 2,700 | 1.25 × 10⁻⁴ | 5.48 × 10⁻⁴ |
| 2,999 (last step) | 1.00 × 10⁻⁴ | 1.00 × 10⁻⁴ |

Average lr over 3,000 steps: cosine 5.47 × 10⁻⁴, WSD 8.77 × 10⁻⁴, 1.6 times higher.

**Experiment.** Two 3,000-step runs with seed 42, so their initial weights and batch order are the same; only the lr schedule differs. The cosine run is a repeat of the Module 2B baseline with the new training function. The WSD run saves a snapshot (weights, AdamW state, and RNG state) at the start of step 1,200. From that snapshot, the notebook runs a 300-step branch with lr falling linearly from 1e-3 to 1e-4. The result is a 1,500-step model with a WSD schedule (decay over the last 20% = 300 steps). The fair comparison for this branch is the 1,500-step cosine run with peak lr 1e-3 from Step 4, which uses the same number of tokens.

??? example "Code for step 5: training cosine and WSD"

    ```python
    # ── Training 3.000 step: cosine (ulang baseline Modul 2B) dan WSD ──
    #   run WSD menyimpan snapshot di step 1.200 (fase stable) untuk cabang di 5c
    STEP_CABANG = 1200
    m, riw_cos, h_cos = train_model(cfg0, "cosine_3000", sch=sch_cos)
    log_result(h_cos); save_ckpt(m, "ckpt/modul6_cosine.pt"); del m
    print(f"cek baseline: val_loss {h_cos['val_loss']:.4f} ← Modul 2B: 2.9034 (selisih {h_cos['val_loss'] - 2.9034:+.4f})\n")

    m, riw_wsd, h_wsd = train_model(cfg0, "wsd_3000", sch=sch_wsd, snapshot_at=(STEP_CABANG,))
    log_result(h_wsd); save_ckpt(m, "ckpt/modul6_wsd.pt"); del m
    torch.cuda.empty_cache()
    print("tersimpan: ckpt/modul6_cosine.pt, ckpt/modul6_wsd.pt")
    ```

??? example "Code for step 5: decay branch from the step 1,200 snapshot"

    ```python
    # ── Cabang decay dari snapshot WSD di step 1.200: decay 300 step (20% dari 1.500) → total 1.500 step ──
    #   dari step 1.200 sampai 1.499, lr turun linear 1e-3 → 1e-4; sebelum step 1.200 jadwalnya sama dengan run WSD 3.000
    #   pembanding yang adil: cosine 1.500 step dengan lr puncak 1e-3 dari Langkah 4 (jumlah token sama)
    STEPS_CABANG = 1500
    sch_cabang = make_schedule("wsd", lr_min=1e-4, total=STEPS_CABANG, decay_frac=0.2)
    print(f"lr di step {STEP_CABANG - 1} / {STEP_CABANG} / {STEPS_CABANG - 1}: {get_lr(STEP_CABANG - 1, sch_cabang):.1e} / {get_lr(STEP_CABANG, sch_cabang):.1e}"
          f" / {get_lr(STEPS_CABANG - 1, sch_cabang):.1e}")
    snap = riw_wsd["snapshot"][STEP_CABANG]
    m, riw_cab, h_cab = train_model(cfg0, f"wsd_cabang_{STEP_CABANG}_{STEPS_CABANG}", sch=sch_cabang,
                                    resume=(snap, STEP_CABANG), eval_every=100, print_every=100)
    log_result(h_cab); del m, snap; torch.cuda.empty_cache()

    # ── Tabel: val loss di jumlah step yang sama ──
    h_cos1500 = hasil_lr[1e-3][0]
    print(f"\n{'run':34} | step  | step training baru | val loss | bpb")
    print(f"{'cosine 1.500 (Langkah 4, lr 1e-3)':34} | {1500:5} | {1500:17,} | {h_cos1500['val_loss']:.4f} | {h_cos1500['bpb']:.4f}")
    print(f"{'WSD cabang dari step 1.200':34} | {1500:5} | {STEPS_CABANG - STEP_CABANG:17,} | {h_cab['val_loss']:.4f} | {h_cab['bpb']:.4f}")
    print(f"{'cosine 3.000':34} | {3000:5} | {3000:17,} | {h_cos['val_loss']:.4f} | {h_cos['bpb']:.4f}")
    print(f"{'WSD 3.000':34} | {3000:5} | {3000:17,} | {h_wsd['val_loss']:.4f} | {h_wsd['bpb']:.4f}")
    ```

??? example "Code for step 5: val loss chart of cosine and WSD"

    ```python
    # ── Grafik: val loss (20 batch) cosine vs WSD, plus cabang ──
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].plot(riw_cos["val_step"], riw_cos["val_loss"], "o-", label="cosine 3.000")
    ax[0].plot(riw_wsd["val_step"], riw_wsd["val_loss"], "o-", label="WSD 3.000")
    ax[0].plot(riw_cab["val_step"], riw_cab["val_loss"], "s-", label="WSD cabang 1.200 → 1.500")
    ax[0].plot(hasil_lr[1e-3][1]["val_step"], hasil_lr[1e-3][1]["val_loss"], "x--", label="cosine 1.500 (Langkah 4)")
    ax[0].set_ylim(2.85, 3.6); ax[0].set_title("val loss (20 batch)")
    ax[1].plot([get_lr(t, sch_cos) for t in range(STEPS_JADWAL)], label="cosine 3.000")
    ax[1].plot([get_lr(t, sch_wsd) for t in range(STEPS_JADWAL)], label="WSD 3.000")
    ax[1].plot(range(STEP_CABANG, STEPS_CABANG), [get_lr(t, sch_cabang) for t in range(STEP_CABANG, STEPS_CABANG)], label="WSD cabang")
    ax[1].set_title("learning rate")
    for a in ax:
        a.set_xlabel("step"); a.grid(alpha=0.3); a.legend()
    plt.tight_layout(); plt.show()

    print("step | val cosine | val WSD | selisih (WSD − cosine)")
    for s, vc, vw in zip(riw_cos["val_step"], riw_cos["val_loss"], riw_wsd["val_loss"]):
        print(f"{s:4} | {vc:10.4f} | {vw:7.4f} | {vw - vc:+.4f}")
    ```

**Result (Measured):**

| Run | Total steps | Steps actually run | val loss | bpb |
|---|---|---|---|---|
| cosine 1,500 (Step 4, lr 1e-3) | 1,500 | 1,500 | 3.2668 | 1.4217 |
| WSD branch from step 1,200 | 1,500 | 300 (from the snapshot) | 3.1352 | 1.3645 |
| cosine 3,000 (baseline repeat) | 3,000 | 3,000 | 2.9034 | 1.2636 |
| WSD 3,000 | 3,000 | 3,000 | 2.8639 | 1.2464 |

The two 3,000-step runs take 4.0 minutes each, at 103,555 tok/s (cosine) and 102,975 tok/s (WSD); the branch runs in 0.4 minutes. Val loss over 20 batches during training:

| Step | cosine | WSD | Difference (WSD − cosine) |
|---|---|---|---|
| 500 | 4.1458 | 4.1495 | +0.0037 |
| 1,000 | 3.5873 | 3.5948 | +0.0075 |
| 1,500 | 3.2555 | 3.3012 | +0.0458 |
| 2,000 | 3.0959 | 3.1752 | +0.0793 |
| 2,250 | 3.0293 | 3.1239 | +0.0946 |
| 2,500 | 2.9875 | 3.0670 | +0.0795 |
| 2,750 | 2.9590 | 2.9765 | +0.0175 |
| 2,999 | 2.9422 | 2.9000 | −0.0421 |

![Cosine and WSD, 3,000 steps](../assets/charts/modul6_schedule.svg)

**How to read the result:**

- **The baseline repeat gives 2.9034, exactly the same as Module 2B** (difference +0.0000). The new training function runs identical training, and training in this lab can be repeated to four decimal places.
- **WSD is better by 0.0395** (2.8639 − 2.9034), above the ±0.02 tie threshold. This is a one-seed result, so WSD is better in this lab but not yet shown to be better in general.
- **Why does WSD win here?** Our guess (Estimate): Step 4 shows that the peak lr of 1e-3 is below the best lr for this model. Cosine lowers the lr from step 200, while WSD holds the lr at the peak until step 2,400, so the average WSD lr is 1.6 times higher. If the peak lr were already optimal, this lead would probably shrink; Hägele et al. (2024) report that WSD matches cosine, not that it always beats it (Literature).
- **During the stable phase, WSD lags behind**, by up to +0.0946 at step 2,250. In the decay phase, WSD val loss falls by 0.2239 in the last 600 steps (3.1239 to 2.9000), while cosine falls only 0.0871 over the same range. This sharp drop when the lr is lowered is also reported by MiniCPM (Literature). As a result, the loss midway through the stable phase does not reflect the model's final quality; to judge a model midway through WSD training, run a short decay branch.
- **The 1,500-step WSD branch beats 1,500-step cosine by 0.1316** (3.1352 − 3.2668), with the same number of training tokens, and needs only 300 new steps, because the first 1,200 steps were already done by the 3,000-step WSD run. From one WSD run we can get finished models for several training lengths. With cosine, each training length needs a new run from step 0.
- **The condition:** the snapshot must contain the optimizer state and the RNG state, not only the weights. Without the optimizer state, AdamW starts again from zero and the first few branch steps become unstable (Estimate); without the RNG state, the batch order changes.

## Step 6: model size for a fixed compute budget

With a fixed compute C, we can choose a large model with few tokens or a small model with many tokens, because C ≈ 6 × N × D. Kaplan et al. (2020) concluded that most extra compute should go into making the model larger. Hoffmann et al. (2022), in the Chinchilla paper, trained more than 400 models and concluded that N and D should grow at the same rate, often summarised as about 20 tokens per parameter (Literature). Most of the difference between the two conclusions comes from how N is counted: Kaplan used non-embedding parameters and small models, Chinchilla used all parameters (Pearce and Song, 2024, Literature). That is why this module uses all parameters.

The lab baseline uses 24,576,000 tokens for 12,158,208 parameters, which is 2.02 tokens per parameter (Formula), far below 20. By the Chinchilla rule, the lab model is too large for its compute.

**Plan (Formula).** C = 6 × 12,158,208 × 24,576,000 = 1.793 × 10¹⁵ FLOPs. For each `n_embd` (6 layers, `n_head` = `n_embd` / 64 so the length per head stays 64), D = C / (6 × N_total), and the number of steps = D / 8,192:

??? example "Code for step 6: plan of N, D, and number of steps"

    ```python
    # ── Budget compute tetap: C = 6 × N × D dari baseline (n_embd 384, 3.000 step) ──
    #   N = N_total (semua parameter, embedding dihitung sekali karena weight tying)
    #   untuk n_embd lain: D = C / (6 N), steps = D / 8.192 token per step
    #   n_head = n_embd / 64 supaya head_dim tetap 64
    STEPS_BASE = 3000
    C = 6 * fi["N_total"] * STEPS_BASE * TOKEN_PER_STEP
    print(f"C = 6 × {fi['N_total']:,} × {STEPS_BASE * TOKEN_PER_STEP:,} = {C:.3e} FLOP\n")
    rencana = {}
    print("n_embd | n_head | N_total     | N_nonemb    | D (token)    | steps  | token/param | epoch data train | FLOP nyata (6N + attn)")
    for d in [192, 256, 384, 512]:
        cfg_d = GPTConfig(n_embd=d, n_head=d // 64)
        f_d = flops_info(cfg_d)
        steps = round(C / (6 * f_d["N_total"]) / TOKEN_PER_STEP)
        D = steps * TOKEN_PER_STEP
        rencana[d] = {"cfg": cfg_d, "steps": steps, "D": D, **f_d}
        print(f"{d:6} | {d // 64:6} | {f_d['N_total']:11,} | {f_d['N_nonemb']:11,} | {D:12,} | {steps:6,} | {D / f_d['N_total']:11.2f} |"
              f" {D / len(train_data):16.2f} | {f_d['f_token'] * D:.3e}")

    N_opt = math.sqrt(C / 120)                    # Chinchilla: D = 20 N  →  C = 6 × N × 20 N = 120 N²
    print(f"\nChinchilla (20 token/param): N_opt = √(C / 120) = {N_opt:,.0f} parameter, D_opt = {20 * N_opt:,.0f} token")
    ```

| `n_embd` | `n_head` | N_total | N_nonemb | D (tokens) | Steps | Tokens per parameter | Epochs of training data | Actual FLOPs (6N + attention) |
|---|---|---|---|---|---|---|---|---|
| 192 | 3 | 3,424,896 | 2,656,704 | 87,244,800 | 10,650 | 25.47 | 1.03 | 2.102 × 10¹⁵ |
| 256 | 4 | 5,746,176 | 4,721,920 | 52,002,816 | 6,348 | 9.05 | 0.61 | 2.038 × 10¹⁵ |
| 384 | 6 | 12,158,208 | 10,621,824 | 24,576,000 | 3,000 | 2.02 | 0.29 | 1.967 × 10¹⁵ |
| 512 | 8 | 20,929,536 | 18,881,024 | 14,278,656 | 1,743 | 0.68 | 0.17 | 1.928 × 10¹⁵ |

By the 20-tokens-per-parameter rule: if D = 20N, then C = 120N², so N_opt = √(1.793 × 10¹⁵ / 120) = 3,865,230 parameters and D_opt = 77,304,608 tokens.

- **The compute-optimal model by Chinchilla has only 3.9 million parameters**, a third of the lab model. The `n_embd` 256 model (5.7 million parameters, 9.05 tokens per parameter) is the closest to that point among the trained models.
- **The `n_embd` 192 model is not trained because we do not have enough data.** It needs 87,244,800 tokens, 1.03 times the whole training data (84,984,943 tokens), so it would have to repeat part of the data, while the other models see each token at most once. With 85 million tokens, the 20-tokens-per-parameter ratio can only be reached by models under 4.2 million parameters (84,984,943 / 20, Formula).
- **The actual FLOPs are not exactly equal.** The attention term is relatively larger in small models: the 256 model uses 3.6% more actual FLOPs than the 384 model (2.038 / 1.967), and the 512 model 2.0% fewer.

**Experiment.** The `n_embd` 256 and 512 models are trained for the number of steps in the plan table, with warmup 200 and cosine 1e-3 to 1e-4 over each model's own steps. The peak lr of 1e-3 is used for all three sizes without a new sweep. The 384 model is not trained again; its result comes from the 3,000-step cosine run in Step 5.

??? example "Code for step 6: training the two new sizes"

    ```python
    # ── Training n_embd 256 dan 512 dengan steps dari 6a; n_embd 384 = run cosine 3.000 dari Langkah 5 ──
    #   jadwal: warmup 200, cosine 1e-3 → 1e-4 sampai step terakhir masing-masing model
    hasil_ukuran = {384: (h_cos, riw_cos)}
    for d in [256, 512]:
        r = rencana[d]
        print(f"=== n_embd {d}, {r['steps']:,} step ===")
        m, riw, h = train_model(r["cfg"], f"chinchilla_d{d}", sch=make_schedule(total=r["steps"]), print_every=1000)
        log_result(h)
        hasil_ukuran[d] = (h, riw)
        del m; torch.cuda.empty_cache()
        print()
    ```

??? example "Code for step 6: table and charts comparing sizes"

    ```python
    # ── Tabel + grafik: val loss pada compute yang sama ──
    print("n_embd | N_total     | steps | token/param | val loss | bpb    | tok/s   | menit")
    for d in [256, 384, 512]:
        h, _ = hasil_ukuran[d]; r = rencana[d]
        print(f"{d:6} | {r['N_total']:11,} | {r['steps']:5,} | {r['D'] / r['N_total']:11.2f} | {h['val_loss']:8.4f} | {h['bpb']:.4f} |"
              f" {h['tok_per_s']:7,} | {h['menit']}")
        log_result({"n_embd": d, "N_total": r["N_total"], "N_nonemb": r["N_nonemb"], "steps": r["steps"], "D": r["D"],
                    "token_per_param": round(r["D"] / r["N_total"], 2), "flop_6ND": 6 * r["N_total"] * r["D"],
                    "flop_nyata": r["f_token"] * r["D"], "val_loss": h["val_loss"], "bpb": h["bpb"], "menit": h["menit"]},
                   path="results/modul6_chinchilla.csv")

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    Ns = [rencana[d]["N_total"] / 1e6 for d in [256, 384, 512]]
    ax[0].plot(Ns, [hasil_ukuran[d][0]["val_loss"] for d in [256, 384, 512]], "o-")
    for d, n in zip([256, 384, 512], Ns):
        ax[0].annotate(f"n_embd {d}", (n, hasil_ukuran[d][0]["val_loss"]), textcoords="offset points", xytext=(5, 5))
    ax[0].axvline(N_opt / 1e6, ls="--", c="gray", label="N_opt Chinchilla (20 token/param)")
    ax[0].set_xlabel("parameter (juta)"); ax[0].set_ylabel("val loss"); ax[0].set_title(f"compute sama: C = {C:.2e} FLOP")
    ax[0].legend()
    for d in [256, 384, 512]:
        _, riw = hasil_ukuran[d]
        flop = [s * TOKEN_PER_STEP * 6 * rencana[d]["N_total"] for s in riw["val_step"]]
        ax[1].plot(flop, riw["val_loss"], "o-", ms=3, label=f"n_embd {d}")
    ax[1].set_xlabel("compute terpakai, 6ND (FLOP)"); ax[1].set_ylabel("val loss (20 batch)"); ax[1].set_ylim(2.85, 3.8)
    ax[1].set_title("val loss vs compute"); ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout(); plt.show()
    ```

**Result (Measured):** both new runs finished without loss spikes.

| `n_embd` | N_total | Steps | Tokens per parameter | val loss | bpb | Difference from 384 | Speed | Peak memory | Duration |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 5,746,176 | 6,348 | 9.05 | 2.8183 | 1.2266 | −0.0851 | 174,240 tok/s | 993 MB | 5.0 minutes |
| 384 (baseline) | 12,158,208 | 3,000 | 2.02 | 2.9034 | 1.2636 | 0 | 103,555 tok/s | 1,341 MB | 4.0 minutes |
| 512 | 20,929,536 | 1,743 | 0.68 | 3.0585 | 1.3311 | +0.1551 | 68,484 tok/s | 1,744 MB | 3.5 minutes |

![Same compute, different model sizes](../assets/charts/modul6_chinchilla.svg)

**How to read the result:**

- **At equal compute, the smallest model is best.** The 256 model is 0.0851 better than the baseline, and the 512 model 0.1551 worse, both far above the ±0.02 threshold. The direction matches Chinchilla: at 2.02 tokens per parameter, the lab model is too large for its compute, and moving compute from model size to token count lowers the loss. The val loss curve of the 256 model also lies below the other two along the whole compute axis, not only at the end point.
- **The optimum has not been found.** The loss still falls from 384 to 256, so the best size is at 5.7 million parameters or smaller. Chinchilla predicts about 3.9 million. A model of 192 or smaller cannot be tested fairly because there is not enough data.
- **The number 20 cannot be read literally at this scale.** There are four limits: (1) only three points and one seed; (2) lr 1e-3 is used for all sizes without a new sweep, although Step 4 shows that 1e-3 is not yet optimal for the 384 model, and the best lr usually changes with model size (Estimate); (3) the 20-tokens-per-parameter rule comes from models of 70 million to 16 billion parameters in the Chinchilla paper (Literature); (4) in a model this small the embedding is a large part of N (17.8% for the 256 model: 1,024,256 / 5,746,176), so the result is sensitive to how N is counted.
- **Compute-optimal in FLOPs is not necessarily fastest on a laptop.** The FLOPs are equal, but the 256 model takes 5.0 minutes and the 512 model only 3.5 minutes. From the measured speed, the FLOP/s of the 256 model is 174,240 × 39,195,648 = 6.83 TFLOP/s, the 384 model 103,555 × 80,027,136 = 8.29 TFLOP/s, and the 512 model 68,484 × 135,014,400 = 9.25 TFLOP/s (Formula). Larger models use the GPU more efficiently because their matmuls are larger. If the limit is time rather than FLOPs, the best point shifts a little towards larger models.
- **Modern LLMs are deliberately trained far above 20 tokens per parameter.** The Chinchilla rule only optimises training cost. A model that will be used millions of times is cheaper to run if it is small. Llama 3 8B, for example, was trained on about 15 trillion tokens, almost 1,900 tokens per parameter (Literature).

## Step 7: recommendations and limits

All results in this module come from the lab model (12.2 million parameters except in Step 6, RoPE, context length 256, batch 32 × 256 tokens), one seed.

| Decision | Recommendation | Reason |
|---|---|---|
| Planning | count FLOPs with 6N + 12 × `n_layer` × `n_embd` × T per token, then estimate time with an MFU of 30–50% | matches the measured baseline time (Step 1) |
| Precision | bf16 autocast, with weights and optimizer kept in fp32 | 2.21 times faster, 32.5% less peak memory, same loss (Step 2) |
| `torch.compile` | use it for long training (more than about 1,000 steps); turn it off while the code still changes often | 1.41 times faster, but compiling takes about 21 seconds every run (Step 3) |
| Learning rate | sweep with a spacing of about 3 times (for example 3e-4, 1e-3, 3e-3, 1e-2) in short runs, before long training | the default lr of 1e-3 is not yet optimal for the lab model (Step 4) |
| Schedule | WSD with a decay over about the last 20%; save full snapshots (weights, optimizer, RNG) in the stable phase | equal to or better than cosine, and training can be extended or branched without starting over (Step 5) |
| Model size | for a given compute budget, start from about 20 tokens per parameter; raise tokens per parameter if the model will be used often | the model that was too large for its compute lost (Step 6) |

**Limits:**

| Limit | Effect |
|---|---|
| One seed for every run | differences below ±0.02 count as ties; larger differences (WSD, lr sweep, model size) still need checking with other seeds before they count as general |
| The lr sweep stops at 3e-3 | the "too large" side has not been seen; the best lr for the lab model has not been found |
| Small model, context length 256, 85 million tokens of data | the 20-tokens-per-parameter ratio cannot be reached by models above 4.2 million parameters; the Step 6 result only shows the direction |
| lr 1e-3 is used in Steps 5 and 6 | this lr is not yet optimal; the WSD lead and the model size ranking may change with an lr swept for each setting |
| The bf16 peak of the RTX 4050 Laptop is derived from the RTX 4090 whitepaper and the AI TOPS figure | NVIDIA does not publish a bf16 TFLOPS figure for this laptop GPU, and clocks differ between laptops; MFU is shown against four peak figures |
| Speed is only compared within the same session | speed between modules can differ by a few percent because of laptop GPU conditions |

## Summary

1. **Training the lab model costs 80,027,136 FLOPs per token** (6N = 72,949,248, attention 8.8%), or 1.967 × 10¹⁵ FLOPs for 3,000 steps (Formula). Its MFU is 35.0% against the 24.27 TFLOPS specification peak and 38.1% against the peak at the measured clock of 2,175 MHz.
2. **bf16 autocast is 2.21 times faster than fp32** (108,099 and 49,005 tok/s), with 646 MB less peak memory and the same val loss (4.3185 and 4.3180). tf32 is 1.41 times faster without saving memory.
3. **`torch.compile` is 1.41 times faster** (152,590 tok/s, MFU 50.3%) and saves 189 MB, with a compile cost of 21.4 seconds that is recovered after about 967 steps.
4. **The 1,500-step lr sweep:** 3e-4 is too small (3.7206), 1e-3 gives 3.2668, and 3e-3 is best (3.1629). The "too large" side was not reached in this range.
5. **WSD over 3,000 steps gives 2.8639, cosine 2.9034.** A 300-step decay branch from a WSD snapshot gives 3.1352, better than 1,500-step cosine (3.2668) with the same number of tokens.
6. **At equal compute, the 5.7-million-parameter model is best** (2.8183), ahead of the 12.2 million (2.9034) and 20.9 million (3.0585) models. The direction matches Chinchilla; the optimum was not found because data is limited.

The next module, [Module 7](modul7.md), combines the findings of all modules into one model.

## Exercises

**1.** Compute the FLOPs per token and the total training FLOPs for the `n_embd` 512 model (6 layers, T = 256, N_total = 20,929,536) trained for 1,743 steps × 8,192 tokens.

<details markdown="1"><summary>Answer</summary>

6 × 20,929,536 = 125,577,216; attention term 12 × 6 × 512 × 256 = 9,437,184; total 135,014,400 FLOPs per token. D = 1,743 × 8,192 = 14,278,656 tokens, so the total is 135,014,400 × 14,278,656 ≈ 1.928 × 10¹⁵ FLOPs, the same as the actual-FLOPs column in the Step 6 plan table.

</details>

**2.** With an MFU of 35% against the 24.27 TFLOPS peak, how long would training a 124-million-parameter model on 10 billion tokens take on this laptop? Ignore the attention term.

<details markdown="1"><summary>Answer</summary>

C = 6 × 124 × 10⁶ × 10 × 10⁹ = 7.44 × 10¹⁸ FLOPs. Effective FLOP/s = 0.35 × 24.27 × 10¹² = 8.49 × 10¹² FLOP/s. Time = 7.44 × 10¹⁸ / 8.49 × 10¹² ≈ 876,000 seconds ≈ 243 hours ≈ 10.1 days.

</details>

**3.** Why does bf16 autocast lower peak memory while tf32 does not?

<details markdown="1"><summary>Answer</summary>

Under autocast, matmul results (the activations stored for the backward pass) are stored in bf16, 2 bytes per number instead of 4 bytes. tf32 only changes how Tensor Cores multiply; all tensors are still stored in fp32, so memory is the same as fp32 (1,987 MB in both).

</details>

**4.** In Step 3, compiling takes 21.4 seconds and saves 22.1 ms per step. How much time is saved (or lost) for a 500-step and a 6,000-step run?

<details markdown="1"><summary>Answer</summary>

500 steps: saves 500 × 22.1 ms = 11.1 seconds, minus the 21.4-second compile, so a loss of 10.4 seconds. 6,000 steps: saves 6,000 × 22.1 ms = 132.6 seconds, minus 21.4 seconds, so a gain of 111.2 seconds (about 1.9 minutes).

</details>

**5.** From a 3,000-step WSD run, we want a finished model for a total of 2,000 steps with a 20% decay. At which step must the snapshot be taken, and how many steps is the decay branch?

<details markdown="1"><summary>Answer</summary>

A 20% decay of 2,000 steps = 400 steps, so the snapshot is taken at the start of step 1,600. That step is still in the stable phase of the 3,000-step run, which only starts decaying at step 2,400. The branch runs from step 1,600 to 1,999 with lr falling linearly to 1e-4.

</details>

## Further reading

The books and sources at the top of the table explain this module's topic in plain language. The papers below them are the original sources of the formulas and techniques.

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Chapter 5, *Pretraining on unlabeled data* (training loop and loss evaluation); Appendix D, *Adding bells and whistles to the training loop* (warmup, cosine decay, gradient clipping) | builds the training loop and schedule step by step in PyTorch |
| Jacob Austin et al. (Google DeepMind), *How to Scale Your Model*, 2025, free at [jax-ml.github.io/scaling-book](https://jax-ml.github.io/scaling-book/) | the sections *All About Rooflines* and *All the Transformer Math You Need to Know* | how to count training FLOPs (including 6ND and attention) and the speed limits of hardware, explained from the ground up |
| Stas Bekman, *Machine Learning Engineering Open Book*, free at [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | the accelerator section (TFLOPS and MFU) and the training section (performance, precision, stability) | practical notes from experience training large LLMs |
| Andrej Karpathy, video *Let's reproduce GPT-2 (124M)*, 2024, on YouTube, and the [nanoGPT](https://github.com/karpathy/nanoGPT) repo | the parts on TF32, bf16 autocast, `torch.compile`, and the learning rate schedule; the `estimate_mfu` function in nanoGPT | shows how each trick in Steps 1–4 raises GPT-2 training speed |
| PyTorch documentation, [Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html) and the [`torch.compile` tutorial](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) | the list of operations autocast runs in bf16 and fp32; how compile works and its limits | official source for Steps 2 and 3 |
| NVIDIA, *NVIDIA Ada GPU Architecture* (whitepaper), [PDF](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), and the [GeForce Laptop comparison page](https://www.nvidia.com/en-us/geforce/laptops/compare/) | Appendix A, Table 2 (RTX 4090 Tensor Core TFLOPS); RTX 4050 Laptop specifications | source of the peak figures in Step 1 |
| Jared Kaplan et al., *Scaling Laws for Neural Language Models*, 2020, [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | Section 2.1 and Table 1 (counting parameters and FLOPs per token) | origin of the C ≈ 6ND formula and of counting N without the embedding |
| Jordan Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla), 2022, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | the table of compute-optimal model sizes and Appendix F (counting FLOPs including attention) | source of the rule that N and D grow together in Step 6 |
| Tim Pearce and Jinyeop Song, *Reconciling Kaplan and Chinchilla Scaling Laws*, 2024, [arXiv:2406.12907](https://arxiv.org/abs/2406.12907) | explanation of the difference between the Kaplan and Chinchilla results | the reason this module uses all parameters as N |
| Aakanksha Chowdhery et al., *PaLM: Scaling Language Modeling with Pathways*, 2022, [arXiv:2204.02311](https://arxiv.org/abs/2204.02311) | Appendix B, the definition of MFU | source of the MFU definition and the FLOP formula with the attention term |
| Shengding Hu et al., *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*, 2024, [arXiv:2404.06395](https://arxiv.org/abs/2404.06395) | the WSD learning rate scheduler section | source of the WSD schedule and the sharp loss drop during decay |
| Alexander Hägele et al., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, 2024, [arXiv:2405.18392](https://arxiv.org/abs/2405.18392) | comparison of WSD (with cooldown) and cosine | shows that WSD matches cosine and can be reused for several training lengths |
| Paulius Micikevicius et al., *Mixed Precision Training*, 2018, [arXiv:1710.03740](https://arxiv.org/abs/1710.03740) | fp32 master weights and loss scaling | original source of mixed precision |
| Dhiraj Kalamkar et al., *A Study of BFLOAT16 for Deep Learning Training*, 2019, [arXiv:1905.12322](https://arxiv.org/abs/1905.12322) | comparison of bf16 and fp32 training | evidence that bf16 can replace fp32 without loss scaling |
| Ilya Loshchilov and Frank Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts*, 2016, [arXiv:1608.03983](https://arxiv.org/abs/1608.03983) | the cosine annealing formula | origin of the cosine schedule |

## Download

- [Module 6 notebook (.ipynb)](../downloads/modul6.ipynb), without outputs.
- Prerequisites: run [Module 1](modul1.md), [Module 2A](modul2a.md), and [Module 2B](modul2b.md) first. This notebook uses `tokenizer/bpe_idwiki_4000.json`, `data/*.bin`, `data/meta.json`, and `ckpt/modul2_rope.pt`. Step 0 of the notebook loads all tools and checks that the Module 2B checkpoint gives val loss 2.9034.
- Packages: `torch` with CUDA (this lab uses 2.14.0, with `triton` 3.8 for `torch.compile`), `numpy`, `pandas`, `matplotlib`, `regex`. Step 1 uses the `nvidia-smi` program to read the GPU clock.
- Time on the RTX 4050 Laptop: 1,634 seconds in total ≈ 27.2 minutes (Measured), with 13 training runs of 110 to 6,348 steps. Step 2 about 2.1 minutes, Step 3 0.7 minutes, Step 4 6.3 minutes, Step 5 8.8 minutes, Step 6 8.9 minutes.
- Run the cells from top to bottom. Steps 5 and 6 use the training results of Steps 4 and 5. If the kernel restarts, start again from Step 0.
- Results are logged to `results/modul6.csv`, `results/modul6_presisi.csv`, `results/modul6_compile.csv`, and `results/modul6_chinchilla.csv`; checkpoints to `ckpt/modul6_cosine.pt` and `ckpt/modul6_wsd.pt`.

Author: M Farhan Tandia · Licence CC BY 4.0
