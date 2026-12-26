# Module 4 · Normalization

[Module 3](modul3.md) tested attention mechanisms and found that adding normalization to queries and keys (QK-norm) kept training stable at 30 times the normal learning rate. Module 4 moves on to the next stabilizing component inside every transformer block: the main **normalization** layers.

**Normalization** is an operation that brings a vector back to a fixed scale. In a GPT model, every token is represented by one vector of 384 numbers (in the lab model). This vector passes through 6 Blocks in a row, and every Block adds the output of attention and of the MLP (multilayer perceptron, the two-layer neural network inside the Block) to it. Without a safeguard, the size of the numbers in the vector can keep changing from layer to layer. A normalization layer measures the size of the vector and divides by it, so the next layer always receives input at a similar scale.

A small example: the vectors [1, 2, 3, 4] and [100, 200, 300, 400] have the same pattern, but their scale differs by 100 times. After LayerNorm, both become the same vector: [−1.3416, −0.4472, 0.4472, 1.3416] (Formula, computed in Step 1).

Module 4 answers two design questions about the norm layers inside every Block:

| Question | Options tested | Used by (Literature) |
|---|---|---|
| Which normalization formula? | LayerNorm (subtract the mean, divide by the standard deviation) or RMSNorm (only divide by the root mean square) | GPT-2 uses LayerNorm; Llama, Qwen, and OLMo 2 use RMSNorm |
| Where does the norm go inside the Block? | post-LN (after the residual addition), pre-LN (at the input of attention and the MLP), or reordered (at the output of attention and the MLP) | the original 2017 Transformer: post-LN; GPT-2 and Llama: pre-LN; OLMo 2: reordered |

All experiments use the same lab model as Module 2B and Module 3: a small GPT with about 12.2 million parameters, 6 layers, 6 heads, RoPE positions, a context length of 256 tokens, trained for 3,000 steps on Indonesian Wikipedia. The RoPE model from [Module 2B](modul2b.md) uses pre-LN with LayerNorm, and its result, val loss 2.9034, is the baseline. All Measured numbers come from a laptop with an NVIDIA RTX 4050 Laptop GPU (6 GB).

## Goals

After this module we can:

1. Compute LayerNorm and RMSNorm by hand for a small vector, and explain the roles of the mean, variance, eps, gamma, and beta.
2. Explain why activations in the residual stream change scale from layer to layer, with measured numbers from a trained model.
3. Measure the speed of LayerNorm and RMSNorm on the GPU, and compute the parameter count of every norm layer.
4. Write down the formulas for post-LN, pre-LN, and reordered norm, and explain what happens to the final norm before `lm_head` in each layout.
5. Measure the gradient per Block at initialization, and compare the 3,000-step training results of the four variants.
6. Run a high learning rate stress test and count loss spikes with a clear definition.

## Why it matters

The norm layers hold only 4,992 of the lab model's 12,158,208 parameters (0.04%), but where they sit decides whether training runs stably.

| Topic | The problem | Real example | Covered in |
|---|---|---|---|
| Activation scale | without norm, the size of activations changes from layer to layer, so the next layer receives input at an unpredictable scale | | Step 1 |
| Cost | the norm runs 13 times in every forward pass of the lab model; hundreds of times in a large model | Llama and Qwen chose RMSNorm partly because it is simpler (Literature) | Step 2 |
| Training stability | post-LN, the layout of the original Transformer, is known to be hard to train without warmup and in deep models | GPT-2 and Llama moved to pre-LN; OLMo 2 uses reordered norm together with QK-norm (Literature) | Steps 3, 4, and 5 |

## Prerequisites

- **Knowledge:** [Module 0](modul0.md) (the measuring tools `bench`, `peak_mb`, `set_seed`, `log_result`), [Module 2A](modul2a.md) (how a small GPT and its training work), and [Module 2B](modul2b.md) (RoPE). [Module 3](modul3.md) Step 6 on QK-norm helps but is not required. The theory of pre-norm and RMSNorm is in [Transformer foundations](../teori/fondasi.md), in the section on the components replaced in modern LLMs. All terms are explained in the Glossary.
- **Files from earlier modules:** `tokenizer/bpe_idwiki_4000.json` (Module 1), `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Module 2A), and `ckpt/modul2_rope.pt` (Module 2B).
- **Hardware:** an NVIDIA GPU that supports bf16, that is Ampere (RTX 30xx, A100) or newer. Peak memory during training is about 1.4 GB.
- **Time:** 4 training runs of 3,000 steps and 6 short runs of 1,000 steps, about 28 minutes on our laptop. The breakdown is in the Download section.

Step 0 of the notebook reloads the code from Module 0 through Module 2B, with two new fields in `GPTConfig`:

| Field | Value | Meaning |
|---|---|---|
| `norm_type` | `"layer"` (default) | `nn.LayerNorm(384, bias=False)`: LayerNorm with gamma only, no beta, as in Module 2B |
| | `"rms"` | `nn.RMSNorm(384)` |
| `norm_pos` | `"pre"` (default) | x ← x + f(Norm(x)), the Module 2B layout |
| | `"post"` | x ← Norm(x + f(x)) |
| | `"reordered"` | x ← x + Norm(f(x)) |

Here f is attention or the MLP. Both kinds of norm use the same eps, `NORM_EPS = 1e-5`. The order in which modules are created in `Block` is unchanged, so with the same seed every variant starts from exactly the same weights. In post-LN, the final norm `ln_f` is replaced with `nn.Identity()`; Step 3 explains why. `train_model` records the loss and grad norm of every step to count loss spikes in Step 5. The checkpoint `ckpt/modul2_rope.pt` loaded with the new class gives val loss 2.9034 and bpb 1.2636, exactly as in Module 2B (Measured).

| Variant | Norm | Position | Parameters | Norm parameters | Norm layers |
|---|---|---|---|---|---|
| `pre_ln` | layer | pre | 12,158,208 | 4,992 | 13 |
| `post_ln` | layer | post | 12,157,824 | 4,608 | 12 |
| `pre_rms` | rms | pre | 12,158,208 | 4,992 | 13 |
| `reordered_rms` | rms | reordered | 12,158,208 | 4,992 | 13 |

Every norm layer has 384 gammas. Three variants have 2 × 6 + 1 = 13 norm layers, so 13 × 384 = 4,992 norm parameters (Formula). `post_ln` has no `ln_f`, so 12 × 384 = 4,608. `pre_ln` and `pre_rms` have the same parameter count because the LayerNorm in the lab model has no beta.

??? example "Setup code 1: measuring tools, tokenizer, and data"

    ```python
    # ═══ Setup 1: alat ukur (dari Modul 0) ═══
    import sys, os, time, json, math, random, csv, datetime
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import matplotlib.pyplot as plt
    import pandas as pd

    device = "cuda"

    # ── bench(fn): waktu median (detik) dari `iters` kali panggil, setelah `warmup` kali, dengan synchronize ──
    def bench(fn, warmup=3, iters=10):
        for _ in range(warmup): fn()
        times = []
        for _ in range(iters):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize(); times.append(time.perf_counter() - t0)
        return sorted(times)[len(times) // 2]

    def mem_mb():  return torch.cuda.memory_allocated() / 2**20       # MB terpakai sekarang
    def peak_mb(): return torch.cuda.max_memory_allocated() / 2**20   # MB puncak sejak reset

    def set_seed(seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # ── log_result(row): tambah 1 baris ke CSV; semua hasil training Modul 4 dicatat di sini ──
    LOG = "results/modul4.csv"
    def log_result(row, path=LOG):
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru: w.writeheader()
            w.writerow(row)

    print(sys.executable, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))

    # ═══ Setup 2: tokenizer + data (dari Modul 2A langkah 1–2) ═══
    import regex as re

    # ── tokenizer: encode (BPE + cache) dan decode ──
    #   merges : {(a, b): id baru}, misal {(97, 110): 256, ...};  vocab : {id: bytes}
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
    #   get_batch("train") → x, y : [32, 256] int64 di GPU; y = x digeser 1 token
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

    # ── val_batch(n): n chunk PERTAMA data val (selalu sama, tidak acak), untuk pengukuran di Langkah 1 dan 3 ──
    def val_batch(n=BATCH_SIZE, block_size=BLOCK_SIZE):
        v = torch.from_numpy(val_data[:n * block_size + 1].astype(np.int64))
        return v[:-1].view(n, block_size).to(device), v[1:].view(n, block_size).to(device)

    print("encode:", [decode([i]) for i in encode("Pembangkit listrik tenaga uap")])
    print(f"train {len(train_data):,} token | val {len(val_data):,} token | VOCAB_SIZE {VOCAB_SIZE}")
    ```


??? example "Setup code 2: GPT model with norm_type and norm_pos"

    ```python
    # ═══ Setup 3: RoPE + model GPT dengan 2 pilihan baru: norm_type dan norm_pos ═══
    # Sama dengan model RoPE Modul 2B/3. Bedanya hanya di Block (posisi norm) dan GPT.ln_f (norm akhir).
    from dataclasses import dataclass

    # ── 1. RoPE (Modul 2B langkah 7b): rope_cos_sin → cos, sin [T, 32]; apply_rope memutar q atau k [..., T, 64] ──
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

    def attention_core(attn, q, k, v):                     # q, k, v [B, 6, T, 64] → [B, 6, T, 64]
        cos, sin = rope_cos_sin(q.shape[-2], q.shape[-1], q.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # ── 2. Config: dua field baru ──
    #   norm_type : "layer" = nn.LayerNorm tanpa bias (hanya gamma, seperti Modul 2B) | "rms" = nn.RMSNorm
    #   norm_pos  : "pre"       = x + f(norm(x))     (GPT-2, Llama; bawaan Modul 2B)
    #               "post"      = norm(x + f(x))     (Transformer asli 2017)
    #               "reordered" = x + norm(f(x))     (OLMo 2)
    @dataclass
    class GPTConfig:
        vocab_size: int = VOCAB_SIZE    # 4001
        block_size: int = BLOCK_SIZE    # 256
        n_layer: int = 6
        n_head: int = 6
        n_embd: int = 384
        pos: str = "rope"
        norm_type: str = "layer"
        norm_pos: str = "pre"

    NORM_EPS = 1e-5                     # eps sama untuk LayerNorm dan RMSNorm, supaya bedanya hanya rumus
    def make_norm(cfg):
        if cfg.norm_type == "layer":
            return nn.LayerNorm(cfg.n_embd, eps=NORM_EPS, bias=False)   # 384 gamma
        if cfg.norm_type == "rms":
            return nn.RMSNorm(cfg.n_embd, eps=NORM_EPS)                 # 384 gamma
        raise ValueError(cfg.norm_type)

    class CausalSelfAttention(nn.Module):
        def __init__(self, n_embd, n_head, block_size, pos="rope"):
            super().__init__()
            self.n_head, self.pos = n_head, pos
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))   # tidak dipakai, ada di ckpt Modul 2B

        def forward(self, x):
            B, T, C = x.shape
            q, k, v = self.c_attn(x).split(C, dim=2)
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # [B, 6, T, 64]
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            y = attention_core(self, q, k, v)
            return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

    class MLP(nn.Module):
        def __init__(self, n_embd):
            super().__init__()
            self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
            self.gelu = nn.GELU()
            self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)
        def forward(self, x):
            return self.c_proj(self.gelu(self.c_fc(x)))

    # ── 3. Block: tiga posisi norm. Urutan pembuatan modul sama dengan Modul 2B → weight awal sama persis ──
    class Block(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.norm_pos = cfg.norm_pos
            self.ln_1 = make_norm(cfg)
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.pos)
            self.ln_2 = make_norm(cfg)
            self.mlp = MLP(cfg.n_embd)
        def forward(self, x):
            if self.norm_pos == "pre":                 # norm di INPUT sublayer; residual stream x tidak pernah dinormalisasi
                x = x + self.attn(self.ln_1(x))
                x = x + self.mlp(self.ln_2(x))
            elif self.norm_pos == "post":              # norm SESUDAH penjumlahan; residual stream ikut dinormalisasi
                x = self.ln_1(x + self.attn(x))
                x = self.ln_2(x + self.mlp(x))
            elif self.norm_pos == "reordered":         # norm di OUTPUT sublayer; residual stream x tidak pernah dinormalisasi
                x = x + self.ln_1(self.attn(x))
                x = x + self.ln_2(self.mlp(x))
            else:
                raise ValueError(self.norm_pos)
            return x

    # ── 4. GPT: norm akhir ln_f sebelum lm_head ──
    #   pre, reordered : residual stream tidak pernah dinormalisasi → ln_f perlu
    #   post           : output block terakhir sudah keluar dari ln_2 → ln_f = Identity (tidak ada norm akhir)
    class GPT(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
            self.ln_f = nn.Identity() if cfg.norm_pos == "post" else make_norm(cfg)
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
            x = self.wte(idx)                                             # [B, T, 384]
            for block in self.h:
                x = block(x)
            logits = self.lm_head(self.ln_f(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    count_params = lambda m: sum(p.numel() for p in m.parameters())

    # ── 5. Empat varian yang di-train di Langkah 4 ──
    VARIAN = {
        "pre_ln":        GPTConfig(norm_type="layer", norm_pos="pre"),        # = model RoPE Modul 2B
        "post_ln":       GPTConfig(norm_type="layer", norm_pos="post"),
        "pre_rms":       GPTConfig(norm_type="rms",   norm_pos="pre"),
        "reordered_rms": GPTConfig(norm_type="rms",   norm_pos="reordered"),
    }
    print("varian        | norm  | posisi    | parameter  | parameter norm | jumlah lapisan norm")
    for nama, cfg in VARIAN.items():
        m = GPT(cfg)
        n_norm = sum(1 for mod in m.modules() if isinstance(mod, (nn.LayerNorm, nn.RMSNorm)))
        p_norm = sum(p.numel() for mod in m.modules() if isinstance(mod, (nn.LayerNorm, nn.RMSNorm)) for p in mod.parameters())
        print(f"{nama:13} | {cfg.norm_type:5} | {cfg.norm_pos:9} | {count_params(m):10,} | {p_norm:14,} | {n_norm}")
    del m
    ```


??? example "Setup code 3: training, evaluation, generation, and the Module 2B checkpoint check"

    ```python
    # ═══ Setup 4: training, evaluate, generate (dari Modul 2A langkah 5) ═══
    # Tambahan Modul 4: train_model mencatat loss dan grad_norm SETIAP step (untuk menghitung loss spike di Langkah 5).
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

    # ── train_model(cfg, nama) → model, riwayat, hasil ──
    #   riwayat["loss_per_step"], riwayat["grad_norm_per_step"] : list 3.000 angka (grad_norm SEBELUM clipping)
    #   keduanya disimpan sebagai tensor GPU dan dibaca sekali di akhir, supaya tidak menambah synchronize tiap step
    def train_model(cfg, nama, max_steps=MAX_STEPS, eval_every=250, log_every=100, seed=42):
        set_seed(seed)
        model = GPT(cfg).to(device)
        opt = make_optimizer(model)
        riwayat = {"step": [], "train_loss": [], "val_step": [], "val_loss": []}
        loss_gpu, norm_gpu = [], []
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
            loss_gpu.append(loss.detach()); norm_gpu.append(norm.detach())
            if step % log_every == 0 or step == max_steps - 1:
                riwayat["step"].append(step); riwayat["train_loss"].append(loss.item())
                print(f"step {step:5} | loss {loss.item():.3f} | lr {lr:.1e} | grad_norm {norm:.2f}"
                      f" | {time.perf_counter() - t_mulai:5.0f} s")
            if (step > 0 and step % eval_every == 0) or step == max_steps - 1:
                vl, _ = evaluate(model, n_batch=20)
                riwayat["val_step"].append(step); riwayat["val_loss"].append(vl)
                print(f"           val_loss {vl:.3f}")
        durasi = time.perf_counter() - t_mulai
        riwayat["loss_per_step"] = torch.stack(loss_gpu).float().cpu().tolist()
        riwayat["grad_norm_per_step"] = torch.stack(norm_gpu).float().cpu().tolist()
        vl, bpb = evaluate(model)
        hasil = {"nama": nama, "norm_type": cfg.norm_type, "norm_pos": cfg.norm_pos, "steps": max_steps,
                 "val_loss": round(vl, 4), "bpb": round(bpb, 4),
                 "tok_per_s": round(max_steps * BATCH_SIZE * BLOCK_SIZE / durasi),
                 "peak_mb": round(peak_mb()), "menit": round(durasi / 60, 1), "params": count_params(model), "seed": seed}
        print(f"\nSELESAI {nama}: val_loss {vl:.3f} | bpb {bpb:.3f} | {hasil['tok_per_s']:,} tok/s"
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

    def load_ckpt(path):
        """Load checkpoint dari train_model() → model siap dipakai. Config lama tanpa norm_* memakai bawaan (layer, pre)."""
        ck = torch.load(path, map_location=device)
        model = GPT(GPTConfig(**ck["cfg"])).to(device)
        model.load_state_dict(ck["state"])
        return model
    print("alat training siap")

    # ═══ Setup 5: cek: checkpoint RoPE Modul 2B dengan kelas baru (norm_type="layer", norm_pos="pre") ═══
    model_rope = load_ckpt("ckpt/modul2_rope.pt")
    vl, bpb = evaluate(model_rope)
    print(f"rope (dari ckpt): val_loss {vl:.4f} | bpb {bpb:.4f}   ← Modul 2B: 2.9034 | 1.2636")
    print("config:", model_rope.cfg)
    ```


## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 1 | What do LayerNorm and RMSNorm compute, and why do activations need normalizing? | [1, 2, 3, 4] becomes [−1.3416, −0.4472, 0.4472, 1.3416] and [0.3651, 0.7303, 1.0954, 1.4606]; the residual stream rms grows 2.3 times from Block 0 to Block 5 |
| 2 | How fast is LayerNorm compared with RMSNorm, and how many parameters do they have? | equally fast: 1,574.7 µs and 1,584.9 µs for forward + backward; a hand-written RMSNorm is 1.55 times slower |
| 3 | How does norm placement change the gradient of each Block at initialization? | pre-LN largest in the early Blocks, post-LN in the late Blocks; at 6 layers the imbalance is under 2.5 times |
| 4 | Which variant gives the best val loss after 3,000 steps? | `post_ln` 2.8815, `pre_rms` 2.9006 (tie), `pre_ln` 2.9034, `reordered_rms` 3.2492 |
| 5 | Which variant keeps learning at 3 and 10 times the normal learning rate? | only pre-LN; post-LN gets stuck at a loss of about 6.9 |

!!! note "Number labels"
    Every number carries a label: **Measured** (comes out of the notebook), **Formula** (computed, with the arithmetic shown), **Estimate** (a guess or explanation not measured directly), or **Literature** (from a paper or a technical report of another model). They are explained on the [home page](../index.md). All training runs use one seed (42); val loss differences under ±0.02 count as a tie, because a change of seed alone can produce a difference that large.

## Glossary

| Term | Meaning | Example in this module |
|---|---|---|
| Normalization (norm) | An operation that changes the scale of a vector to a fixed size by dividing it by its own size. | `nn.LayerNorm(384)` |
| Activation | An intermediate result inside the model: the vector coming out of each layer. | a 384-number vector per token |
| Residual connection, residual stream | Residual connection: a sublayer's output is added to its input (x + f(x)). Residual stream: the vector x that keeps being summed from Block to Block. | `x = x + self.attn(...)` |
| Sublayer | A part of the Block wrapped in a residual connection: attention and the MLP. | `self.attn`, `self.mlp` |
| Block | One Transformer layer: attention and the MLP, each with a residual connection and a norm. | `model.h[0]` to `model.h[5]` |
| MLP (multilayer perceptron) | The two-layer neural network in every Block: 384 → 1,536 → 384 numbers, with GELU in the middle. | `self.mlp` |
| d | The number of values in the vector being normalized. | d = 384 in the lab model; d = 4 in the hand example |
| Mean, variance, standard deviation | Mean: the sum of all numbers divided by d. Variance: the mean of the squared differences from the mean (divided by d). Standard deviation: the root of the variance. | for [1, 2, 3, 4]: 2.5, 1.25, 1.1180 |
| RMS (root mean square) | √(mean of x²): the size of a vector without subtracting the mean. | RMS [1, 2, 3, 4] = √7.5 = 2.7386 |
| eps (epsilon) | A small number added before the root to avoid dividing by 0. | `NORM_EPS = 1e-5` |
| x_hat | The vector after normalization, before multiplying by gamma. | |
| Gamma, beta | Gamma (`weight`): a per-position multiplier trained with the model, initially 1. Beta (`bias`): a per-position offset, initially 0. RMSNorm only has gamma. | 384 gammas per norm layer |
| LayerNorm | Subtract the mean, divide by the standard deviation, multiply by gamma, add beta. | `nn.LayerNorm(384, bias=False)` |
| RMSNorm | Divide by the RMS, multiply by gamma; no mean subtraction and no beta. | `nn.RMSNorm(384)` |
| Invariant | Unchanged even when the input is changed in a certain way. | LayerNorm is invariant to scaling and shifting |
| Post-LN, pre-LN, reordered norm | Post-LN: x ← Norm(x + f(x)). Pre-LN: x ← x + f(Norm(x)). Reordered: x ← x + Norm(f(x)). | `norm_pos="post"`, `"pre"`, `"reordered"` |
| Final norm (`ln_f`), `lm_head`, logits | `ln_f`: the norm after the last Block. `lm_head`: the last layer, which turns the 384-number vector into 4,001 logits, a score for every token in the vocabulary. | `nn.Identity()` in post-LN |
| Weight tying | `lm_head` uses the same weights as the token embedding. | `self.lm_head.weight = self.wte.weight` |
| Initialization | Giving the weights random starting values before training. | a normal distribution with standard deviation 0.02 |
| Gradient, grad norm | Gradient: the direction and size of the change to each weight that lowers the loss. Grad norm: √(sum of squares of all gradients). | grad norm per Block in Step 3 |
| Vanishing gradient, exploding gradient | Gradients that shrink or grow excessively as they flow back through many layers. | |
| Gradient clipping | If the grad norm is above 1.0, all gradients are scaled down so the grad norm becomes 1.0. The printed grad norm is the value before clipping. | `clip_grad_norm_(..., 1.0)` |
| Learning rate (lr), warmup, cosine | Learning rate: how much the weights change per step. Warmup: lr rises slowly from almost 0. Cosine: after warmup, lr falls along a cosine curve. | max lr 1e-3, warmup 200 steps |
| Loss spike, diverge, nan | Loss spike: a sudden jump in the loss (defined in Step 5). Diverge: the loss keeps rising. nan: a broken computation result. | |
| Stress test | An experiment made deliberately hard to provoke stability problems. | lr 3e-3 and 1e-2 in Step 5 |
| Microbenchmark | Measuring the speed of one small operation separately from the whole model. | one norm layer in Step 2 |
| Forward pass, backward pass | Forward: computes the output and loss. Backward: computes the gradients. | |
| Autocast, bf16, fp32 | Autocast: PyTorch picks the number format per operation. Matmuls run in bf16 (16 bits); LayerNorm and RMSNorm in fp32 (32 bits). | `torch.autocast("cuda", dtype=torch.bfloat16)` |
| Kernel, fused kernel | Kernel: one small program on the GPU. Fused kernel: several operations merged into one kernel. | `nn.RMSNorm` against a hand-written RMSNorm |
| Memory-bound | An operation whose time goes into reading and writing memory. Norm is this kind. | |
| µs, GB/s | µs: microseconds. GB/s: gigabytes per second, the speed of reading and writing memory. | |
| tok/s, peak memory | Tokens per second (training speed) and the highest GPU memory use. | |
| Val loss, bpb | The loss on validation data; bpb (bits per byte) is val loss / ln 2 / bytes per token. | 2.9034 and 1.2636 for the RoPE model |
| Seed, checkpoint | Seed: the starting number of the random number generator. Checkpoint: a file with a model's config and weights. | seed 42; `ckpt/modul4_pre_ln.pt` |
| Forward hook | A function called automatically every time a PyTorch module finishes computing its output. | records the residual stream rms in Step 3 |
| Moving average | The mean of the last w numbers, shifted one at a time, to make a loss curve easier to read. | w = 50 steps |
| QK-norm | RMSNorm on q and k before the attention score is computed (Module 3 Step 6). | used by OLMo 2 together with reordered norm |

## Step 1: what normalization is

Every token is represented by a vector x of d = 384 numbers. Every Block adds something to this vector through a residual connection: x ← x + attention(...), then x ← x + MLP(...). Because every Block adds rather than replaces, the size of x tends to change from Block to Block, and the weights that change during training also shift the scale of each layer's output. A norm layer divides the vector by its own size, so the input of every sublayer always has a similar scale. Normalization in LLMs is computed per token: every 384-number vector is normalized on its own, not mixed with other tokens.

**LayerNorm** (Ba, Kiros, and Hinton, 2016) and **RMSNorm** (Zhang and Sennrich, 2019), for a vector x of d numbers:

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \text{mean}}{\sqrt{\text{var} + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

There are two differences: RMSNorm does not subtract the mean and has no beta. Gamma starts at 1 and beta at 0, so at the start of training y = x_hat; both give the model a way to restore a particular scale or offset. eps prevents division by 0: for [5, 5, 5, 5] the variance is 0. The lab model uses eps = 1e-5 = 0.00001. Zhang and Sennrich (2019) argue that the main benefit of LayerNorm comes from dividing by the size of the vector, not from subtracting the mean, and that dropping one reduction makes the computation cheaper (Literature). Step 2 measures whether this shows on a laptop GPU.

<div class="viz" data-viz="norm"></div>

The illustration also shows the three norm positions compared in Step 3.

**Hand example for x = [1, 2, 3, 4] (Formula, eps ignored).**

LayerNorm: mean = 10 / 4 = 2.5; differences from the mean [−1.5, −0.5, 0.5, 1.5]; var = (2.25 + 0.25 + 0.25 + 2.25) / 4 = 1.25; standard deviation √1.25 = 1.1180; x_hat = [−1.3416, −0.4472, 0.4472, 1.3416].

RMSNorm: mean of x² = (1 + 4 + 9 + 16) / 4 = 7.5; rms = √7.5 = 2.7386; x_hat = [0.3651, 0.7303, 1.0954, 1.4606].

**Experiment 1.** Both norms are computed step by step with plain tensor operations and with `nn.LayerNorm(4)` and `nn.RMSNorm(4)`, then x, x × 100, and x + 10 are normalized to test invariance.

??? example "Code for step 1: LayerNorm and RMSNorm hand example"

    ```python
    # ── 1. Contoh tangan: satu vektor x = [1, 2, 3, 4] (4 angka, jadi d = 4) ──
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    eps = 1e-5

    # ── 2. LayerNorm langkah demi langkah ──
    #   mean  = (1 + 2 + 3 + 4) / 4 = 2,5
    #   var   = rata-rata (x − mean)² = (2,25 + 0,25 + 0,25 + 2,25) / 4 = 1,25   (dibagi d, bukan d − 1)
    #   x_hat = (x − mean) / √(var + eps)
    mean = x.mean(-1, keepdim=True)
    var = ((x - mean) ** 2).mean(-1, keepdim=True)
    ln_manual = (x - mean) / torch.sqrt(var + eps)

    # ── 3. RMSNorm langkah demi langkah ──
    #   ms    = rata-rata x² = (1 + 4 + 9 + 16) / 4 = 7,5;  rms = √7,5 = 2,7386
    #   x_hat = x / √(ms + eps)
    ms = (x ** 2).mean(-1, keepdim=True)
    rms_manual = x / torch.sqrt(ms + eps)

    # ── 4. Bandingkan dengan modul PyTorch (gamma awal = 1, beta awal = 0) ──
    ln_torch = nn.LayerNorm(4, eps=eps)                   # punya weight (gamma) dan bias (beta)
    rms_torch = nn.RMSNorm(4, eps=eps)                    # hanya weight (gamma)
    fmt = lambda t: "[" + ", ".join(f"{v:8.4f}" for v in t.flatten().tolist()) + "]"
    print(f"mean = {mean.item():.4f} | var = {var.item():.4f} | √(var+eps) = {torch.sqrt(var + eps).item():.4f}")
    print(f"rata-rata x² = {ms.item():.4f} | rms = √(rata-rata x² + eps) = {torch.sqrt(ms + eps).item():.4f}\n")
    print(f"LayerNorm manual    : {fmt(ln_manual)}")
    print(f"nn.LayerNorm        : {fmt(ln_torch(x))}   beda maks {(ln_manual - ln_torch(x)).abs().max().item():.1e}")
    print(f"RMSNorm manual      : {fmt(rms_manual)}")
    print(f"nn.RMSNorm          : {fmt(rms_torch(x))}   beda maks {(rms_manual - rms_torch(x)).abs().max().item():.1e}")

    # ── 5. Statistik output: LayerNorm → mean 0, var 1;  RMSNorm → rata-rata kuadrat 1 ──
    y_ln, y_rms = ln_torch(x), rms_torch(x)
    print(f"\noutput LayerNorm: mean {y_ln.mean().item():.4f}, var {y_ln.var(unbiased=False).item():.4f}")
    print(f"output RMSNorm  : mean {y_rms.mean().item():.4f}, rata-rata kuadrat {y_rms.pow(2).mean().item():.4f}")

    # ── 6. gamma dan beta: y = gamma × x_hat + beta (contoh gamma = 2, beta = 1) ──
    with torch.no_grad():
        ln_torch.weight.fill_(2.0); ln_torch.bias.fill_(1.0)
    print(f"\nLayerNorm, gamma=2, beta=1: {fmt(ln_torch(x))}   = 2 × x_hat + 1")

    # ── 7. Invarian: dikali 100 atau digeser +10, output berubah atau tidak? ──
    ln1, rms1 = nn.LayerNorm(4, eps=eps), nn.RMSNorm(4, eps=eps)
    print("\ninput        | LayerNorm(input)                       | RMSNorm(input)")
    for nama, xx in [("x", x), ("x × 100", x * 100), ("x + 10", x + 10)]:
        print(f"{nama:12} | {fmt(ln1(xx))} | {fmt(rms1(xx))}")
    ```


**Result (Measured):**

| Computation | Result |
|---|---|
| mean, var, √(var + eps) | 2.5000, 1.2500, 1.1180 |
| mean of x², rms | 7.5000, 2.7386 |
| manual LayerNorm and `nn.LayerNorm` | [−1.3416, −0.4472, 0.4472, 1.3416], largest difference 0 |
| manual RMSNorm and `nn.RMSNorm` | [0.3651, 0.7303, 1.0954, 1.4606], largest difference 0 |
| LayerNorm output | mean 0.0000, variance 1.0000 |
| RMSNorm output | mean 0.9129, mean square 1.0000 |
| LayerNorm with gamma = 2, beta = 1 | [−1.6833, 0.1056, 1.8944, 3.6833] |

| Input | LayerNorm(input) | RMSNorm(input) |
|---|---|---|
| x = [1, 2, 3, 4] | [−1.3416, −0.4472, 0.4472, 1.3416] | [0.3651, 0.7303, 1.0954, 1.4606] |
| x × 100 | [−1.3416, −0.4472, 0.4472, 1.3416] | [0.3651, 0.7303, 1.0954, 1.4606] |
| x + 10 | [−1.3416, −0.4472, 0.4472, 1.3416] | [0.8765, 0.9562, 1.0359, 1.1155] |

**How to read the result:**

- The hand calculation, the manual code, and the PyTorch modules give the same numbers. `nn.LayerNorm` and `nn.RMSNorm` compute exactly the LayerNorm and RMSNorm formulas at the start of Step 1.
- LayerNorm output always has mean 0 and variance 1. RMSNorm output is only guaranteed to have mean square 1; its mean need not be 0 (here 0.9129).
- With gamma = 2 and beta = 1, the first number becomes 2 × (−1.3416) + 1 = −1.6832, the same as −1.6833 apart from rounding (Formula).
- Both norms are invariant to scaling: x × 100 gives the same output as x.
- Only LayerNorm is invariant to shifting. For x + 10 = [11, 12, 13, 14], the mean square is 157.5 and the rms is √157.5 = 12.55, so the first number becomes 11 / 12.55 = 0.8765 (Formula): the +10 shift dominates the rms. Experience with large models shows that losing this property does no harm (Literature: Zhang and Sennrich, 2019; used by Llama and OLMo 2).

**Experiment 2: residual stream activations change scale.** The lab model uses pre-LN: every sublayer receives Norm(x), but the residual stream x itself is never normalized. The function `rms_per_block` runs the model on the first 8 chunks of the validation data and records rms(x) = √(mean of x²) over all 786,432 numbers in x (8 × 256 × 384) after the embedding, after every Block, and after `ln_f`. It runs on a new untrained model with seed 42 and on the Module 2B RoPE model.

??? example "Code for step 1: residual stream rms after every Block"

    ```python
    # ── Activation yang melebar: ukuran residual stream setelah setiap Block ──
    #   rms(x) = √(rata-rata x²) dari tensor x [8, 256, 384] (8 chunk val pertama)
    #   model_rope : model pre-LN yang sudah di-train (Modul 2B, val loss 2,9034)
    #   model_awal : model yang sama tetapi baru diinisialisasi (seed 42, belum di-train)
    @torch.no_grad()
    def rms_per_block(model, n=8):
        xb, _ = val_batch(n)
        model.eval()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = model.wte(xb)
            hasil = [("embedding", x.float().pow(2).mean().sqrt().item(), x.float().abs().max().item())]
            for i, blk in enumerate(model.h):
                x = blk(x)
                hasil.append((f"setelah Block {i}", x.float().pow(2).mean().sqrt().item(), x.float().abs().max().item()))
            x = model.ln_f(x)
            hasil.append(("setelah ln_f", x.float().pow(2).mean().sqrt().item(), x.float().abs().max().item()))
        model.train()
        return hasil

    set_seed(42)
    model_awal = GPT(GPTConfig()).to(device)
    r_awal, r_latih = rms_per_block(model_awal), rms_per_block(model_rope)
    print("titik            | rms (awal) | rms (sudah di-train) | |x| maks (sudah di-train)")
    for (nama, a, _), (_, b, mx) in zip(r_awal, r_latih):
        print(f"{nama:16} | {a:10.4f} | {b:20.4f} | {mx:12.1f}")
    del model_awal
    ```


**Result (Measured):**

| Point | rms, initial model | rms, trained | Largest absolute value, trained |
|---|---|---|---|
| embedding | 0.0201 | 0.0460 | 0.2 |
| after Block 0 | 0.0527 | 0.8034 | 10.4 |
| after Block 1 | 0.0751 | 0.9543 | 12.5 |
| after Block 2 | 0.0926 | 1.0856 | 19.6 |
| after Block 3 | 0.1087 | 1.2721 | 19.1 |
| after Block 4 | 0.1227 | 1.4263 | 22.0 |
| after Block 5 | 0.1355 | 1.8345 | 26.3 |
| after `ln_f` | 0.9997 | 1.6483 | 14.0 |

**How to read the result:**

- **Initial model.** The embedding rms of 0.0201 matches the initialization (standard deviation 0.02). Every Block adds a little, so the rms rises slowly to 0.1355 after Block 5, 6.7 times the embedding (Formula). `ln_f` brings it back to 0.9997.
- **Trained model.** Block 0 lifts the rms from 0.0460 to 0.8034, 17 times. From Block 0 to Block 5 the rms grows another 1.8345 / 0.8034 = 2.3 times, and the largest absolute value rises from 10.4 to 26.3 (Formula).
- Pre-LN does not stop this growth, because the residual stream itself is not normalized. What it protects is the input of every sublayer and the input of `lm_head` (through `ln_f`). The rms after `ln_f` in the trained model is 1.6483, not 1, because the gamma of `ln_f` is trained too.

## Step 2: speed and parameter count

A norm computes almost nothing: for every number there are a few additions and multiplications, plus one root per vector. Most of the time goes into reading the input from GPU memory and writing the output, so the norm is memory-bound. RMSNorm saves one reduction but still reads and writes the same number of bytes, so the saving on a GPU can be small.

**Parameters per norm layer (Formula, d = 384):**

| Layer | Parameters | Arithmetic |
|---|---|---|
| LayerNorm with gamma and beta | 768 | 384 gamma + 384 beta |
| LayerNorm without bias (lab model, `bias=False`) | 384 | 384 gamma |
| RMSNorm | 384 | 384 gamma |

Because the lab model uses LayerNorm without bias, the difference between `pre_ln` and `pre_rms` in this module is only the formula: whether the mean is subtracted.

**Experiment.** The input `x` has shape `[32, 256, 384]` in bf16, that is 32 × 256 × 384 = 3,145,728 numbers × 2 bytes = 6 MB (Formula), the same as one activation during training. Four norm layers are measured with `bench` (median of 100 runs after 10 warmup runs), forward only and forward + backward, inside bf16 autocast. `RMSNormManual` writes the RMSNorm formula with plain PyTorch operations, as a reference to see the benefit of a fused kernel. Read-write speed is (bytes of `x` + bytes of output) / forward time.

??? example "Code for step 2: norm layer microbenchmark"

    ```python
    # ── Microbenchmark: satu lapisan norm, forward + backward, input x [32, 256, 384] bf16 ──
    #   x : 32 × 256 × 384 = 3.145.728 angka = 6 MB (bf16); bentuk yang sama dengan activation saat training
    #   g : gradient dari "atas" (acak), bentuk sama dengan output
    #   Semua dijalankan di dalam autocast bf16, sama seperti saat training.
    set_seed(0)
    x = torch.randn(32, 256, 384, device=device, dtype=torch.bfloat16, requires_grad=True)
    g = torch.randn(32, 256, 384, device=device, dtype=torch.bfloat16)

    # ── RMSNorm "manual": rumus ditulis dengan operasi PyTorch biasa (pow, mean, rsqrt, kali), tanpa kernel khusus ──
    class RMSNormManual(nn.Module):
        def __init__(self, d, eps=NORM_EPS):
            super().__init__()
            self.eps, self.weight = eps, nn.Parameter(torch.ones(d))
        def forward(self, x):
            xf = x.float()
            return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)

    kandidat = [
        ("LayerNorm (gamma + beta)",   nn.LayerNorm(384, eps=NORM_EPS)),
        ("LayerNorm tanpa bias",       nn.LayerNorm(384, eps=NORM_EPS, bias=False)),
        ("RMSNorm (nn.RMSNorm)",       nn.RMSNorm(384, eps=NORM_EPS)),
        ("RMSNorm manual",             RMSNormManual(384)),
    ]
    hasil_bench = []
    print("norm                       | parameter | dtype output | forward µs | fwd+bwd µs | forward GB/s")
    for nama, norm in kandidat:
        norm = norm.to(device)
        def maju():
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return norm(x)
        def maju_mundur():
            x.grad = None; norm.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = norm(x)
            y.backward(g)
        y = maju()
        t_f = bench(maju, warmup=10, iters=100)
        t_fb = bench(maju_mundur, warmup=10, iters=100)
        gbs = (x.numel() * x.element_size() + y.numel() * y.element_size()) / t_f / 1e9   # baca x + tulis y
        n_par = sum(p.numel() for p in norm.parameters())
        print(f"{nama:26} | {n_par:9} | {str(y.dtype):12} | {t_f * 1e6:10.1f} | {t_fb * 1e6:10.1f} | {gbs:8.1f}")
        row = {"norm": nama, "params": n_par, "dtype_out": str(y.dtype), "fwd_us": round(t_f * 1e6, 1),
               "fwd_bwd_us": round(t_fb * 1e6, 1), "fwd_gbs": round(gbs, 1)}
        hasil_bench.append(row); log_result(row, path="results/modul4_bench.csv")

    # ── Perbandingan dengan seluruh step training: berapa banyak lapisan norm per model? ──
    n_norm_model = 2 * 6 + 1                                # 2 per Block × 6 Block + ln_f
    print(f"\nlapisan norm per model (pre-LN): {n_norm_model} | parameter norm per model: {n_norm_model * 384:,}"
          f" dari {count_params(GPT(GPTConfig())):,}")
    del x, g; torch.cuda.empty_cache()
    ```


**Result (Measured):**

| Norm layer | Parameters | Output format | Forward | Forward + backward | Forward read-write speed |
|---|---|---|---|---|---|
| LayerNorm (gamma + beta) | 768 | fp32 | 298.7 µs | 1,652.4 µs | 63.2 GB/s |
| LayerNorm without bias | 384 | fp32 | 356.4 µs | 1,574.7 µs | 53.0 GB/s |
| RMSNorm (`nn.RMSNorm`) | 384 | fp32 | 377.1 µs | 1,584.9 µs | 50.0 GB/s |
| hand-written RMSNorm | 384 | bf16 | 443.6 µs | 2,455.2 µs | 28.4 GB/s |

**How to read the result:**

- **LayerNorm and RMSNorm are practically equally fast.** For forward + backward, RMSNorm takes 1,584.9 µs and LayerNorm without bias 1,574.7 µs, a 0.6% difference. In the forward pass alone, LayerNorm with beta is actually the fastest (298.7 µs). In a smoke test before this run, LayerNorm without bias recorded 1,483.4 µs and RMSNorm 1,589.2 µs, so run-to-run variation of about ±10% is already larger than the difference between the two norms. On this GPU, with PyTorch's built-in kernels, saving one reduction does not make the norm noticeably faster.
- **Why?** The measured read-write speed is only 50–63 GB/s, while the memory bandwidth of the RTX 4050 Laptop is about 192 GB/s (Literature, NVIDIA specification: GDDR6 96 bit). The time goes into moving data and launching kernels. Inside autocast, PyTorch runs LayerNorm and RMSNorm in fp32: the bf16 input is converted to fp32 and the output is written in fp32 (4 bytes per number), so more bytes move than the GB/s column counts (Estimate).
- **Fused kernels matter.** The hand-written RMSNorm (5 separate operations) takes 2,455.2 µs, 1.55 times `nn.RMSNorm` (Formula), because every operation reads and writes a tensor of 3.1 million numbers. If you write RMSNorm yourself, use `nn.RMSNorm` or `F.rms_norm`.
- **Parameters.** Beta doubles the LayerNorm parameters (768 against 384), but norm parameters are only 0.04% of the model. Modern models choose RMSNorm more for simplicity and empirical results in large models (Literature).

## Step 3: norm position and gradients at initialization

For one sublayer f (attention or the MLP), with x_l the residual stream before the sublayer, well-known models use three layouts:

| Layout | Formula | Used by (Literature) |
|---|---|---|
| Post-LN | x_(l+1) = Norm(x_l + f(x_l)) | the original Transformer (Vaswani et al., 2017), BERT |
| Pre-LN | x_(l+1) = x_l + f(Norm(x_l)) | GPT-2, GPT-3, Llama, Qwen |
| Reordered norm | x_(l+1) = x_l + Norm(f(x_l)) | OLMo 2 (Team OLMo, 2025) |

```mermaid
flowchart LR
  subgraph post["Post-LN"]
    A1[x] --> F1[f] --> P1((+)) --> N1[Norm] --> O1[next x]
    A1 --> P1
  end
  subgraph pre["Pre-LN"]
    A2[x] --> N2[Norm] --> F2[f] --> P2((+)) --> O2[next x]
    A2 --> P2
  end
  subgraph reo["Reordered"]
    A3[x] --> F3[f] --> N3[Norm] --> P3((+)) --> O3[next x]
    A3 --> P3
  end
```

- **Post-LN** normalizes the residual stream itself after every sublayer, so the gradient from the loss to the early Blocks has to pass through 2 norm layers per Block. Xiong et al. (2020) show that at initialization the post-LN gradient is large in the layers near the output, so training needs a careful warmup (Literature).
- **Pre-LN** only normalizes the sublayer input. The residual stream is never touched by a norm, so there is a direct path from the loss to the embedding. According to Xiong et al. (2020), pre-LN gradients at initialization are more even and training can run without warmup (Literature).
- **Reordered norm** normalizes the sublayer output before it is added. The residual stream is still not normalized, but every Block adds a vector whose scale is locked (rms ≈ gamma). The OLMo 2 team chose this layout together with QK-norm because training their 7 and 13 billion parameter models was more stable (Literature).

**The final norm `ln_f` before `lm_head`:**

| Layout | `ln_f` in the lab model | Reason |
|---|---|---|
| Post-LN | none (`nn.Identity()`) | the output of the last Block has just come out of `ln_2`, so it is already normalized; the original Transformer has no final norm either |
| Pre-LN | present | the residual stream is never normalized and its scale changes from Block to Block (Step 1); GPT-2 added the final norm for this reason |
| Reordered | present | as in pre-LN, the residual stream is summed without a norm; OLMo 2 also uses a final norm |

**Experiment 1: gradient per Block, 6-layer model.** `grad_per_block(cfg)` builds a new model with seed 42, runs one forward and one backward pass on the first 32 chunks of the validation data (the same batch for every variant), and computes the grad norm of all parameters in each Block. A forward hook records the residual stream rms after every Block. No weights are changed yet.

??? example "Code for step 3: grad norm per Block at initialization"

    ```python
    # ── grad_per_block(cfg): 1 forward + 1 backward pada model yang BARU diinisialisasi (seed 42) ──
    #   batch tetap: 32 chunk pertama data val, sehingga semua varian melihat data yang sama
    #   per Block : √(jumlah kuadrat gradient semua parameter di Block itu), satu angka per Block
    #   rms       : ukuran residual stream setelah setiap Block (untuk melihat skala activation)
    def grad_per_block(cfg, n=BATCH_SIZE, seed=42):
        set_seed(seed)
        model = GPT(cfg).to(device)
        xb, yb = val_batch(n)
        rms = []
        hooks = [blk.register_forward_hook(lambda mod, inp, out: rms.append(out.float().pow(2).mean().sqrt().item()))
                 for blk in model.h]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(xb, yb)
        loss.backward()
        for h in hooks: h.remove()
        blok = [math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in blk.parameters())) for blk in model.h]
        total = math.sqrt(sum(p.grad.float().pow(2).sum().item() for p in model.parameters()))
        emb = model.wte.weight.grad.float().norm().item()          # embedding + lm_head (weight tying)
        out = {"loss": loss.item(), "blok": blok, "rms": rms, "total": total, "emb": emb}
        del model; torch.cuda.empty_cache()
        return out

    g3 = {nama: grad_per_block(cfg) for nama, cfg in VARIAN.items()}

    print("grad norm per Block saat inisialisasi (1 batch, 32 chunk × 256 token)")
    print("Block          | " + " | ".join(f"{n:>13}" for n in g3))
    for i in range(6):
        print(f"Block {i}        | " + " | ".join(f"{g3[n]['blok'][i]:13.4f}" for n in g3))
    print(f"Block 5/Block 0 | " + " | ".join(f"{g3[n]['blok'][5] / g3[n]['blok'][0]:13.2f}" for n in g3))
    print(f"embedding+head | " + " | ".join(f"{g3[n]['emb']:13.4f}" for n in g3))
    print(f"total model    | " + " | ".join(f"{g3[n]['total']:13.4f}" for n in g3))
    print(f"loss awal      | " + " | ".join(f"{g3[n]['loss']:13.4f}" for n in g3))

    print("\nrms residual stream setelah setiap Block (saat inisialisasi)")
    for i in range(6):
        print(f"Block {i}        | " + " | ".join(f"{g3[n]['rms'][i]:13.4f}" for n in g3))
    for n in g3:
        log_result({"varian": n, "n_layer": 6, **{f"grad_blok{i}": round(v, 5) for i, v in enumerate(g3[n]["blok"])},
                    "grad_total": round(g3[n]["total"], 5)}, path="results/modul4_grad.csv")

    # ── grafik: grad norm per Block ──
    plt.figure(figsize=(6, 3.4))
    for n in g3:
        plt.plot(range(6), g3[n]["blok"], "o-", label=n)
    plt.yscale("log"); plt.xlabel("Block (0 = dekat input, 5 = dekat output)"); plt.ylabel("grad norm per Block")
    plt.title("gradient saat inisialisasi"); plt.grid(alpha=0.3); plt.legend(); plt.tight_layout(); plt.show()
    ```


**Result (Measured):**

| Block | `pre_ln` | `post_ln` | `pre_rms` | `reordered_rms` |
|---|---|---|---|---|
| Block 0 | 2.8349 | 0.1092 | 2.8186 | 3.4451 |
| Block 1 | 2.4203 | 0.1083 | 2.4120 | 2.9386 |
| Block 2 | 2.1507 | 0.1097 | 2.1547 | 2.1371 |
| Block 3 | 1.8409 | 0.1081 | 1.8437 | 1.7631 |
| Block 4 | 1.6972 | 0.1093 | 1.7012 | 1.6044 |
| Block 5 | 1.5237 | 0.1687 | 1.5312 | 1.4435 |
| Block 5 / Block 0 | 0.54 | 1.55 | 0.54 | 0.42 |
| embedding and `lm_head` | 1.1483 | 0.8388 | 1.1560 | 1.1432 |
| whole model | 5.3320 | 0.8896 | 5.3272 | 5.8433 |
| initial loss | 8.3755 | 8.6567 | 8.3769 | 8.3828 |

Residual stream rms after every Block at initialization:

| Block | `pre_ln` | `post_ln` | `pre_rms` | `reordered_rms` |
|---|---|---|---|---|
| Block 0 | 0.0527 | 1.0000 | 0.0527 | 0.5634 |
| Block 1 | 0.0749 | 1.0000 | 0.0749 | 1.5196 |
| Block 2 | 0.0928 | 1.0000 | 0.0929 | 2.0643 |
| Block 3 | 0.1091 | 1.0000 | 0.1090 | 2.5049 |
| Block 4 | 0.1233 | 1.0000 | 0.1232 | 2.8702 |
| Block 5 | 0.1360 | 1.0000 | 0.1361 | 3.1974 |

**How to read the result:**

- `pre_ln` and `pre_rms` are almost identical: at initialization gamma = 1, and a residual stream with almost no mean makes the two norms compute nearly the same thing.
- The residual stream scale differs greatly between layouts. Post-LN is always 1.0000. Pre-LN is small (0.05–0.14), because the embedding starts at rms 0.02. Reordered grows fast, from 0.56 after Block 0 to 3.20 after Block 5, because every sublayer adds an already normalized vector.
- The derivative of Norm(x) with respect to x is proportional to 1 / rms(x). In pre-LN the rms is about 0.05–0.14, so the gradient passing through the norm is amplified by about 7–20 times (Estimate, from the formula for the norm's derivative). That is why the pre-LN Block grad norms (1.5–2.8) are much larger than post-LN (0.11–0.17). The absolute size matters little, because gradient clipping cuts the whole model's grad norm to 1.0.
- What matters more is the comparison between Blocks, because one learning rate is used for all Blocks. In post-LN, Block 5 gets about 1.55 times Blocks 0–4, in the direction Xiong et al. (2020) describe (Literature). In pre-LN it is the other way round: Block 0 gets 1 / 0.54 = 1.9 times Block 5. With 6 layers, both imbalances are still under 2.5 times.
- The initial loss of the three variants with a final norm is about 8.38, close to ln 4,001 = 8.29 (Formula: the loss when every token is guessed with equal probability). `post_ln` is slightly higher (8.66).

**Experiment 2: the effect of depth.** According to Xiong et al. (2020), the post-LN problem gets worse as models get deeper (Literature). `grad_per_block` runs for `post_ln`, `pre_ln`, and `reordered_rms` with 6, 12, and 24 layers, with a batch of 8 chunks so that the 24-layer model fits in memory. The initialization of `c_proj` follows the number of layers (standard deviation 0.02 / √(2 × n_layer)), as in GPT-2.

??? example "Code for step 3: the effect of depth"

    ```python
    # ── Pengaruh kedalaman: model 6, 12, dan 24 layer, tetap saat inisialisasi ──
    #   batch lebih kecil (8 chunk) supaya model 24 layer muat di memori; hanya forward + backward 1 kali
    #   yang dicetak: grad norm Block pertama, Block terakhir, rasio terakhir/pertama, dan total model
    print("varian        | layer | Block pertama | Block terakhir | terakhir/pertama | total model")
    for L in [6, 12, 24]:
        for nama in ["post_ln", "pre_ln", "reordered_rms"]:
            cfg = GPTConfig(**{**VARIAN[nama].__dict__, "n_layer": L})
            r = grad_per_block(cfg, n=8)
            print(f"{nama:13} | {L:5} | {r['blok'][0]:13.4f} | {r['blok'][-1]:14.4f} | {r['blok'][-1] / r['blok'][0]:16.2f} | {r['total']:11.4f}")
            log_result({"varian": nama, "n_layer": L, "grad_first": round(r["blok"][0], 5), "grad_last": round(r["blok"][-1], 5),
                        "grad_total": round(r["total"], 5)}, path="results/modul4_depth.csv")
    ```


**Result (Measured):**

| Variant | Layers | Grad norm first Block | Grad norm last Block | Last / first | Grad norm whole model |
|---|---|---|---|---|---|
| `post_ln` | 6 | 0.1386 | 0.1930 | 1.39 | 1.1779 |
| `pre_ln` | 6 | 3.3312 | 1.5952 | 0.48 | 5.9898 |
| `reordered_rms` | 6 | 4.7745 | 1.6464 | 0.34 | 7.5850 |
| `post_ln` | 12 | 0.1387 | 0.1871 | 1.35 | 1.1985 |
| `pre_ln` | 12 | 4.2995 | 1.6904 | 0.39 | 9.1190 |
| `reordered_rms` | 12 | 6.4642 | 1.7097 | 0.26 | 11.3920 |
| `post_ln` | 24 | 0.1359 | 0.1877 | 1.38 | 1.2848 |
| `pre_ln` | 24 | 5.2944 | 1.6617 | 0.31 | 13.9052 |
| `reordered_rms` | 24 | 7.7532 | 1.6392 | 0.21 | 16.0858 |

**How to read the result:**

- Post-LN barely changes from 6 to 24 layers: the last / first ratio stays about 1.4, and the whole-model grad norm about 1.2.
- Pre-LN and reordered: the first Block gets a larger gradient as the model gets deeper (pre-LN 3.33 → 4.30 → 5.29), while the last Block stays around 1.6–1.7. The whole-model grad norm of pre-LN grows 13.91 / 5.99 = 2.3 times from 6 to 24 layers, close to √4 = 2 (Formula).
- This does not fully match Xiong et al. (2020), who predict that the pre-LN last-layer gradient shrinks and the post-LN problem grows as L increases (Literature). Two differences in setup may explain it (Estimate): the paper's analysis assumes inputs at a scale of about 1, while the lab model's embedding starts at rms 0.02; and here we measure the grad norm of a whole Block, not of one weight matrix.
- The gradient at the first step is not enough to predict which variant is stable. Steps 4 and 5 answer that with real training.

## Step 4: 3,000-step training

Gradients at initialization only describe the first step. This step trains the four variants with exactly the same settings as Module 2B: 3,000 steps, max lr 1e-3, warmup 200 steps, cosine to 1e-4, seed 42, batch 32 × 256 tokens.

| Variant | `norm_type` | `norm_pos` | Notes |
|---|---|---|---|
| `pre_ln` | layer | pre | the Module 2B RoPE model, retrained in this session |
| `post_ln` | layer | post | the original Transformer layout, no final norm |
| `pre_rms` | rms | pre | as `pre_ln`, with LayerNorm replaced by RMSNorm |
| `reordered_rms` | rms | reordered | the OLMo 2 layout, but without QK-norm |

`pre_ln` is retrained because speed and peak memory are only fair to compare within one session, and to test that this notebook's code reproduces Module 2B. The result is val loss 2.9034, a difference of +0.0000 from Module 2B (Measured).

??? example "Code for step 4: training the four variants"

    ```python
    # ── Training 4 varian, setting SAMA dengan Modul 2B (seed 42, 3.000 step, lr 1e-3) ──
    #   pre_ln = model RoPE Modul 2B (diulang supaya speed dan memori dibandingkan dalam satu sesi)
    hasil_4, riwayat_4 = {}, {}
    for nama, cfg in VARIAN.items():
        print(f"\n=== {nama} ===")
        m, riw, hasil = train_model(cfg, nama=nama)
        log_result(hasil)
        torch.save({"cfg": m.cfg.__dict__, "state": m.state_dict()}, f"ckpt/modul4_{nama}.pt")
        hasil_4[nama], riwayat_4[nama] = hasil, riw
        if nama == "pre_ln":
            print(f"pre_ln diulang: {hasil['val_loss']:.4f} | Modul 2B: 2.9034 | selisih {hasil['val_loss'] - 2.9034:+.4f}")
        del m; torch.cuda.empty_cache()
        print(f"tersimpan: ckpt/modul4_{nama}.pt")
    ```


??? example "Code for step 4: comparison table and loss curves"

    ```python
    # ── Tabel perbandingan + kurva loss ──
    #   selisih dihitung terhadap pre_ln dari sesi ini; |selisih| < 0,02 = seri (batas noise seed di lab ini)
    acuan = hasil_4["pre_ln"]
    print("varian        | val_loss | bpb    | selisih vs pre_ln | penilaian | tok/s   | peak MB | parameter  | menit")
    for nama, h in hasil_4.items():
        d = h["val_loss"] - acuan["val_loss"]
        nilai = "acuan" if nama == "pre_ln" else ("seri" if abs(d) < 0.02 else ("lebih baik" if d < 0 else "lebih buruk"))
        print(f"{nama:13} | {h['val_loss']:8.4f} | {h['bpb']:.4f} | {d:+17.4f} | {nilai:9} | {h['tok_per_s']:7,} | {h['peak_mb']:7} |"
              f" {h['params']:10,} | {h['menit']}")

    # ── grafik: kiri = train loss (rata-rata bergerak 50 step), kanan = val loss (20 batch, tiap 250 step) ──
    def rata_bergerak(v, w=50):
        v = np.asarray(v, dtype=float)
        return np.convolve(v, np.ones(w) / w, mode="valid")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for nama, riw in riwayat_4.items():
        s = rata_bergerak(riw["loss_per_step"])
        ax[0].plot(np.arange(len(s)) + 49, s, label=nama)
        ax[1].plot(riw["val_step"], riw["val_loss"], "o-", label=nama)
    ax[0].set_ylim(2.8, 4.5); ax[0].set_title("train loss (rata-rata 50 step)")
    ax[1].set_ylim(2.8, 3.6); ax[1].set_title("val loss (20 batch)")
    for a in ax:
        a.set_xlabel("step"); a.grid(alpha=0.3); a.legend()
    plt.tight_layout(); plt.show()

    # ── grad norm selama training (rata-rata bergerak 50 step) ──
    plt.figure(figsize=(6, 3.4))
    for nama, riw in riwayat_4.items():
        s = rata_bergerak(riw["grad_norm_per_step"])
        plt.plot(np.arange(len(s)) + 49, s, label=nama)
    plt.yscale("log"); plt.xlabel("step"); plt.ylabel("grad norm (sebelum clipping)")
    plt.title("grad norm selama training"); plt.grid(alpha=0.3); plt.legend(); plt.tight_layout(); plt.show()
    ```


**Result (Measured):**

| Variant | val loss | bpb | Difference from `pre_ln` | Verdict | Speed | Peak memory | Parameters | Duration |
|---|---|---|---|---|---|---|---|---|
| `pre_ln` | 2.9034 | 1.2636 | 0 | baseline | 104,959 tok/s | 1,399 MB | 12,158,208 | 3.9 minutes |
| `post_ln` | 2.8815 | 1.2540 | −0.0219 | better, narrowly | 99,598 tok/s | 1,388 MB | 12,157,824 | 4.1 minutes |
| `pre_rms` | 2.9006 | 1.2624 | −0.0028 | tie | 89,481 tok/s | 1,400 MB | 12,158,208 | 4.6 minutes |
| `reordered_rms` | 3.2492 | 1.4141 | +0.3458 | worse | 95,167 tok/s | 1,399 MB | 12,158,208 | 4.3 minutes |

![Val loss per normalization position, 3,000 steps](../assets/charts/modul4_val.svg)

val loss (20 batches) during training:

| Step | `pre_ln` | `post_ln` | `pre_rms` | `reordered_rms` |
|---|---|---|---|---|
| 250 | 4.604 | 4.611 | 4.596 | 5.236 |
| 1,000 | 3.587 | 3.428 | 3.575 | 4.150 |
| 2,000 | 3.096 | 3.058 | 3.093 | 3.537 |
| 2,999 | 2.942 | 2.921 | 2.941 | 3.304 |

The grad norm chart in the notebook (before clipping, 50-step moving average): `post_ln` lowest (about 0.5–0.6), `pre_ln` and `pre_rms` on top of each other (about 0.6–0.65), and `reordered_rms` highest (about 0.85, with a peak of about 2.2 around step 150).

**How to read the result:**

- **LayerNorm or RMSNorm: a tie.** `pre_rms` differs from `pre_ln` by −0.0028, far below ±0.02, and their curves overlap at every step.
- **Post-LN does not fail at normal settings.** With 6 layers, lr 1e-3, and a 200-step warmup, `post_ln` is actually the best: 2.8815, 0.0219 lower. That difference is only just above the tie threshold and comes from one seed, so the safe conclusion is "not worse, maybe slightly better". Its lead is largest early (−0.159 at step 1,000) and then narrows (−0.021 at step 2,999). This agrees with the literature: when post-LN training succeeds, the result is often on par with or slightly better than pre-LN (Literature: Liu et al., 2020).
- **Reordered without QK-norm falls far behind:** +0.3458, more than 17 times the tie threshold. It is behind from step 250 (5.236 against 4.604) and never catches up. The cause is not explained yet; see the diagnosis at the end of Step 4.
- **Speed.** The peak memory of the four variants is practically the same (1,388–1,400 MB). `pre_rms` is 15% slower than `pre_ln`, although the Step 2 microbenchmark showed no difference. Two notes: inside the model, the norm input is the fp32 residual stream, not a bf16 tensor as in the microbenchmark; and `pre_ln` ran first, while the GPU was still cool. In the Step 5 stress test, where the order alternates, the RMSNorm variant is only about 4% slower than `pre_ln`. In this lab RMSNorm is not faster than LayerNorm, and may be slightly slower; the exact cause has not been measured (Estimate).

**Diagnosis: why does `reordered_rms` fall behind?** At initialization (Step 3), the reordered residual stream grows fast, and attention receives the raw residual stream without a norm: in Block 5 its rms is about 3, in Block 0 it is the embedding with rms 0.02. The attention score q · k is proportional to the square of the input scale, so its scale can differ by up to (3.20 / 0.02)² ≈ 25,600 times between Blocks (Formula). OLMo 2 uses reordered norm together with QK-norm, which makes the score independent of the input scale (Literature); the lab model here does not use QK-norm. To test the guess that the activation scale gets out of control, the checkpoints from the Step 4 training are loaded, and the residual stream rms and the mean absolute gamma in `ln_1` and `ln_2` are printed. This cell ran after the main run in a separate kernel session; its result depends only on the checkpoints.

??? example "Code for step 4: diagnosis of residual stream scale and gamma"

    ```python
    # ── Diagnosa: skala residual stream dan gamma lapisan norm pada model yang sudah di-train (Langkah 4a) ──
    #   rms_per_block (Langkah 1b) : rms residual stream setelah embedding, setiap Block, dan ln_f (8 chunk val pertama)
    #   g1, g2 : rata-rata |gamma| di ln_1 dan ln_2 setiap Block; saat inisialisasi semuanya 1,0
    diag = {}
    for nama in ["pre_ln", "post_ln", "reordered_rms"]:
        m = load_ckpt(f"ckpt/modul4_{nama}.pt")
        diag[nama] = {"rms": rms_per_block(m),
                      "g1": [blk.ln_1.weight.abs().mean().item() for blk in m.h],
                      "g2": [blk.ln_2.weight.abs().mean().item() for blk in m.h]}
        del m
    torch.cuda.empty_cache()

    print("rms residual stream (model sudah di-train)")
    print("titik            | " + " | ".join(f"{n:>13}" for n in diag))
    for k in range(len(diag["pre_ln"]["rms"])):
        print(f"{diag['pre_ln']['rms'][k][0]:16} | " + " | ".join(f"{diag[n]['rms'][k][1]:13.4f}" for n in diag))

    print("\nrata-rata |gamma| per Block: ln_1 / ln_2 (awal: 1.00 / 1.00)")
    print("Block   | " + " | ".join(f"{n:>13}" for n in diag))
    for i in range(6):
        print(f"Block {i} | " + " | ".join(f"{diag[n]['g1'][i]:6.2f} /{diag[n]['g2'][i]:5.2f}" for n in diag))
    ```


**Result (Measured):**

| Point | `pre_ln` | `post_ln` | `reordered_rms` |
|---|---|---|---|
| embedding | 0.0460 | 0.0442 | 0.0424 |
| after Block 0 | 0.8034 | 0.9815 | 1.0337 |
| after Block 1 | 0.9543 | 1.0190 | 0.8444 |
| after Block 2 | 1.0856 | 0.9979 | 1.3710 |
| after Block 3 | 1.2721 | 0.9942 | 1.5992 |
| after Block 4 | 1.4263 | 0.9979 | 1.7417 |
| after Block 5 | 1.8345 | 1.6747 | 2.2338 |
| after `ln_f` | 1.6483 | 1.6747 (no `ln_f`) | 1.6584 |

Mean absolute gamma, `ln_1` / `ln_2` (initially 1.00 / 1.00):

| Block | `pre_ln` | `post_ln` | `reordered_rms` |
|---|---|---|---|
| Block 0 | 0.68 / 1.00 | 1.03 / 0.98 | 0.66 / 1.02 |
| Block 1 | 0.88 / 1.10 | 1.05 / 1.02 | 0.92 / 0.96 |
| Block 2 | 0.95 / 1.13 | 1.05 / 1.00 | 0.96 / 0.95 |
| Block 3 | 1.01 / 1.18 | 1.05 / 0.99 | 0.93 / 0.95 |
| Block 4 | 0.91 / 1.15 | 1.05 / 1.00 | 0.93 / 0.96 |
| Block 5 | 1.01 / 1.15 | 1.04 / 1.68 | 1.02 / 1.18 |

**How to read the result:**

- **After training, the residual stream scale of `reordered_rms` looks normal.** Its rms rises from 1.03 to 2.23, slightly above `pre_ln` (0.80 to 1.83), and its gammas stay close to 1. The guess that the activation scale gets out of control by the end of training is not supported.
- So we do not yet know why `reordered_rms` falls 0.35 behind. The remaining guess concerns early training: the model is already behind at step 250, and its grad norm peaks at about 2.2 around step 150, while the residual stream still has the scale seen in Step 3 and attention receives un-normalized input. This guess, and whether QK-norm fixes it, has not been tested in this module (Estimate; see Exercises).
- **Post-LN shows the role of the final norm.** The `post_ln` residual stream stays around 1.0 after Blocks 0–4. After Block 5 its rms is 1.6747 because the gamma of `ln_2` in Block 5 rose to 1.68: this layer acts as the final norm, and training makes it pick almost the same scale as `ln_f` in the other two variants (1.6483 and 1.6584). This supports the choice not to add `ln_f` to post-LN.
- In `pre_ln` and `reordered_rms`, the gamma of `ln_1` in Block 0 drops to about 0.67: training shrinks the contribution of the first attention layer.

## Step 5: high learning rate stress test

In Step 4, with a normal learning rate and a 6-layer model, post-LN worked well. Stability problems usually only appear in large models or long training runs, and a cheap way to provoke them on a laptop is to raise the learning rate, as in the QK-norm stress test of Module 3 Step 6. Here the max lr is raised to 3e-3 (3 times normal) and 1e-2 (10 times normal) for `post_ln`, `pre_ln`, and `reordered_rms`, all without QK-norm. Each run is 1,000 steps, warmup 100 steps, cosine down to lr / 10, seed 42.

**The definition of a loss spike in this module:**

> step t counts as a spike if loss[t] > (mean loss of the previous 20 steps) + 0.5

An example: the mean loss of steps t−20 to t−1 is 4.10. If the loss at step t is 4.70, step t counts as a spike because 4.70 > 4.10 + 0.5 = 4.60; if it is 4.50, it does not. The 0.5 threshold was chosen to sit well above the normal jaggedness of the training loss in this lab (Estimate); the end of Step 5 checks whether it is adequate. The median and maximum grad norm are computed from step 100 to the end, before clipping.

??? example "Code for step 5: train_stress, hitung_spike, and the six runs"

    ```python
    # ── train_stress(cfg, nama, lr): training pendek dengan learning rate maksimal lr ──
    #   warmup 100 step, lalu cosine turun ke lr / 10; LR_MAX dkk. diganti sementara lalu dikembalikan
    STRESS_STEPS = 1000
    def train_stress(cfg, nama, lr, steps=STRESS_STEPS):
        global LR_MAX, LR_MIN, WARMUP, MAX_STEPS
        simpan = (LR_MAX, LR_MIN, WARMUP, MAX_STEPS)
        LR_MAX, LR_MIN, WARMUP, MAX_STEPS = lr, lr / 10, 100, steps
        try:
            return train_model(cfg, nama=nama, max_steps=steps, eval_every=250, log_every=250)
        finally:
            LR_MAX, LR_MIN, WARMUP, MAX_STEPS = simpan

    # ── hitung_spike(losses): definisi loss spike di modul ini ──
    #   spike di step t  ⇔  loss[t] > rata-rata loss[t−20 … t−1] + 0,5
    #   contoh: 20 step terakhir rata-rata 4,10, lalu loss step ini 4,70 → spike (4,70 > 4,60)
    #   dihitung hanya sampai sebelum loss pertama yang nan/inf (kalau ada); nan dilaporkan terpisah
    def hitung_spike(losses, jendela=20, batas=0.5):
        losses = list(losses)
        nan_step = next((t for t, v in enumerate(losses) if not math.isfinite(v)), None)
        akhir = nan_step if nan_step is not None else len(losses)
        spikes = [t for t in range(jendela, akhir) if losses[t] > sum(losses[t - jendela:t]) / jendela + batas]
        return spikes, nan_step

    hasil_5, riwayat_5 = {}, {}
    for lr in [3e-3, 1e-2]:
        for nama in ["post_ln", "pre_ln", "reordered_rms"]:
            kunci = f"{nama}_lr{lr:g}"
            print(f"\n=== {kunci} ===")
            m, riw, h = train_stress(VARIAN[nama], kunci, lr)
            spikes, nan_step = hitung_spike(riw["loss_per_step"])
            gn = riw["grad_norm_per_step"]
            h.update({"varian": nama, "lr": lr, "n_spike": len(spikes), "spike_steps": " ".join(map(str, spikes[:10])),
                      "nan_step": nan_step, "max_grad_norm": round(max(v for v in gn[100:] if math.isfinite(v)), 2) if any(math.isfinite(v) for v in gn[100:]) else None,
                      "median_grad_norm": round(float(np.nanmedian(gn[100:])), 3)})
            log_result(h, path="results/modul4_stress.csv")
            hasil_5[kunci], riwayat_5[kunci] = h, riw
            del m; torch.cuda.empty_cache()
    ```


??? example "Code for step 5: stress test table and training loss chart"

    ```python
    # ── Tabel stress test + grafik train loss ──
    #   max/median grad norm dihitung dari step 100 sampai akhir (sesudah warmup), sebelum clipping
    print("lr     | varian        | val_loss | spike | step spike (maks 10)       | nan di step | grad norm median | grad norm maks")
    for kunci, h in hasil_5.items():
        print(f"{h['lr']:<6g} | {h['varian']:13} | {h['val_loss']:8.4f} | {h['n_spike']:5} |"
              f" {h['spike_steps']:26} | {str(h['nan_step']):11} | {h['median_grad_norm']:16.3f} | {h['max_grad_norm']}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, lr in zip(ax, [3e-3, 1e-2]):
        for nama in ["post_ln", "pre_ln", "reordered_rms"]:
            v = np.asarray(riwayat_5[f"{nama}_lr{lr:g}"]["loss_per_step"], dtype=float)
            a.plot(v, lw=0.6, alpha=0.8, label=nama)
        a.set_title(f"lr maks {lr:g} (normal: 1e-3), loss tiap step"); a.set_xlabel("step"); a.grid(alpha=0.3); a.legend()
    ax[0].set_ylabel("train loss"); ax[0].set_ylim(3.0, 8.5); plt.tight_layout(); plt.show()
    ```


**Result (Measured, seed 42, 1,000 steps):**

| Max lr | Variant | val loss | Spikes | Spike steps | nan | median grad norm | max grad norm |
|---|---|---|---|---|---|---|---|
| 3e-3 | `post_ln` | 6.9057 | 0 | | no | 0.204 | 0.47 |
| 3e-3 | `pre_ln` | 3.3917 | 3 | 134, 211, 521 | no | 0.422 | 2.75 |
| 3e-3 | `reordered_rms` | 5.2274 | 1 | 962 | no | 1.528 | 183.34 |
| 1e-2 | `post_ln` | 6.9049 | 0 | | no | 0.103 | 0.33 |
| 1e-2 | `pre_ln` | 4.9864 | 3 | 211, 521, 962 | no | 1.140 | 89.14 |
| 1e-2 | `reordered_rms` | 5.6075 | 0 | | no | 1.001 | 434.99 |

![High learning rate stress test, 1,000 steps](../assets/charts/modul4_stress.svg)

The speed of the six runs is 98,869–105,539 tok/s (mean per variant: `post_ln` about 104,600, `pre_ln` about 103,300, `reordered_rms` about 99,400 tok/s).

**How to read the result:**

- **Post-LN fails at both learning rates.** The `post_ln` loss drops to about 7 in the first few dozen steps and then stays there: val loss about 6.9 at both lrs. That is roughly the loss of a model that only knows how often each token occurs, without using context (Estimate). Its grad norm is actually very small (median 0.10–0.20), so this is not an exploding gradient: the model is stuck. The spike definition records 0 spikes for `post_ln`, because it only catches jumps. Spike counts must always be read together with the val loss.
- With lr 1e-3 and a 200-step warmup, `post_ln` is the best variant; with an lr 3 times larger and a 100-step warmup, `post_ln` fails completely. The safe learning rate range for post-LN is narrow, which agrees with Xiong et al. (2020) (Literature).
- **Pre-LN keeps learning**: 3.39 at lr 3e-3 and 4.99 at lr 1e-2. The value 4.9864 is exactly the same as the "without QK-norm, lr 0.01" run in Module 3 Step 6, because the config, seed, and learning rate schedule are identical. At lr 1e-2, the grad norm occasionally jumps up to 89.14 before clipping cuts it.
- **Reordered without QK-norm sits in between**: it does not get stuck, but stays far behind pre-LN (5.23 and 5.61), with the largest grad norm jumps (183.34 and 434.99). Gradient clipping cuts these jumps, and no run becomes nan.
- **Spikes appear at the same steps in different runs**: steps 211 and 521 in both `pre_ln` runs, step 962 in `pre_ln` lr 1e-2 and `reordered_rms` lr 3e-3. If the spikes came from instability, their positions should be random.

**Do the spikes come from the batch content?** All runs use seed 42, and building the model uses the same amount of randomness for every variant, so the batch at step t is exactly the same in every run. If the batches at the spike steps are also the hardest for a normally trained model, the spikes are caused by the batch content. The notebook rebuilds the batches of steps 0–999 with the same random order, checks that a new model gives a loss of 8.376 on the step 0 batch (as in the `pre_ln` log), then computes the loss of the normally trained `pre_ln` model (`ckpt/modul4_pre_ln.pt`) on every batch. As with the Step 4 diagnosis, this cell ran in a separate kernel session.

??? example "Code for step 5: do the spikes come from the batch content"

    ```python
    # ── Apakah spike di Langkah 5 disebabkan isi batch? ──
    #   Di train_model, set_seed(42) lalu GPT(cfg) memakai angka acak CPU dalam jumlah yang sama untuk semua varian,
    #   jadi batch di step t SAMA untuk semua run. Sel ini membuat ulang batch step 0–999 dengan urutan yang sama.
    #   Cek 1: model baru (pre_ln, seed 42) pada batch step 0 harus memberi loss 8,376 seperti log Langkah 5a.
    set_seed(42)
    m0 = GPT(VARIAN["pre_ln"]).to(device)
    xb0, yb0 = get_batch("train")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        print(f"cek urutan batch: loss model baru di step 0 = {m0(xb0, yb0)[1].item():.3f}   ← log pre_ln di Langkah 5a: 8.376")
    del m0
    batch_ulang = [(xb0, yb0)] + [get_batch("train") for _ in range(999)]

    #   Cek 2: loss model pre_ln yang sudah di-train NORMAL (lr 1e-3, 3.000 step) pada setiap batch step 0–999
    #   peringkat 1 = batch paling sulit dari 1.000 batch
    m = load_ckpt("ckpt/modul4_pre_ln.pt").eval()
    loss_b = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for xb, yb in batch_ulang:
            loss_b.append(m(xb, yb)[1].item())
    urut = sorted(range(1000), key=lambda t: -loss_b[t])
    print(f"\nloss model pre_ln (sudah di-train) per batch: median {np.median(loss_b):.3f} | min {min(loss_b):.3f} | maks {max(loss_b):.3f}")
    print("step spike (Langkah 5) | loss batch | peringkat dari 1.000")
    for t in [134, 211, 521, 962]:
        print(f"{t:22} | {loss_b[t]:10.3f} | {urut.index(t) + 1:8}")
    print("10 batch paling sulit (step):", urut[:10])

    #   Contoh isi: chunk dengan loss tertinggi di batch step 211 (150 karakter pertama)
    xb, yb = batch_ulang[211]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits, _ = m(xb)
    per_chunk = F.cross_entropy(logits.float().transpose(1, 2), yb, reduction="none").mean(dim=1)
    j = per_chunk.argmax().item()
    print(f"\nbatch step 211, chunk {j}: loss {per_chunk[j].item():.3f} (rata-rata batch {per_chunk.mean().item():.3f})")
    print(repr(decode(xb[j].tolist())[:150]))
    del m, batch_ulang; torch.cuda.empty_cache()
    ```


**Result (Measured):** the order check gives a loss of 8.376, the same as the `pre_ln` log. The normal model's loss over the 1,000 batches: median 2.834, lowest 2.334, highest 3.265.

| Spike step | Batch loss, normal model | Rank out of 1,000 |
|---|---|---|
| 134 | 3.135 | 23 |
| 211 | 3.183 | 10 |
| 521 | 3.265 | 1 |
| 962 | 3.124 | 27 |

The 10 hardest batches (step): 521, 151, 623, 256, 360, 312, 658, 639, 231, 211. The hardest chunk in the step 211 batch (chunk 25, loss 4.168, batch mean 3.183) starts with: *"eri Takeda dengan tembakan. Stockade berfungsi untuk menumpulkan kekuatan pengisian kavaleri. Dari pasukan Oda, diperkirakan 10,000 hinawajū Ashigaru"*.

**How to read the result:**

- All four spike steps are among the hardest 3% of batches (ranks 1, 10, 23, and 27 out of 1,000), and the step 521 batch is the hardest of all. If the four steps were picked at random, the chance that all of them land in the top 27 is roughly (27 / 1,000)⁴ ≈ 5 × 10⁻⁷ (Formula, a rough estimate assuming every step is independent).
- The spikes in Step 5 are mostly caused by the batch content: text that is hard to predict, such as a chunk full of Japanese names and terms. Even the normal model gives a loss 0.43 above the median on such a batch (3.265 against 2.834). At a high learning rate the model is not that good yet, and the gap exceeds the 0.5 threshold.
- The definition "more than 0.5 above the mean of 20 steps" is too sensitive for this lab. Spikes caused by instability usually appear at different steps in different runs, come with grad norm jumps, and the loss takes a long time to recover. Comparing spike steps across runs with the same data seed is a cheap way to tell the two apart.
- What separates the three layouts is the val loss (post-LN stuck, reordered behind, pre-LN still learning) and the size of the grad norm jumps, not the number of spikes.

## Summary

All results come from the 12.2 million parameter lab model, 6 layers, RoPE, context length 256, one seed.

1. **Formula.** `nn.LayerNorm` and `nn.RMSNorm` compute exactly the textbook formulas. [1, 2, 3, 4] becomes [−1.3416, −0.4472, 0.4472, 1.3416] and [0.3651, 0.7303, 1.0954, 1.4606]. Only LayerNorm is invariant to shifting.
2. **Activations.** In the trained pre-LN model, the residual stream rms grows 2.3 times from Block 0 to Block 5 (0.8034 → 1.8345), with a largest absolute value of 26.3.
3. **Speed.** One LayerNorm layer and one RMSNorm layer are equally fast (1,574.7 µs and 1,584.9 µs for forward + backward); a hand-written RMSNorm is 1.55 times slower (2,455.2 µs).
4. **Initial gradients.** Pre-LN gives the largest gradient in the early Blocks, post-LN in the late Blocks; the Block 5 / Block 0 ratio is 0.54 (pre), 1.55 (post), and 0.42 (reordered).
5. **Normal training.** `post_ln` 2.8815 (narrowly better), `pre_rms` 2.9006 (tie), baseline `pre_ln` 2.9034, `reordered_rms` without QK-norm 3.2492. Why reordered falls behind is not explained yet.
6. **High learning rate.** Post-LN gets stuck at a loss of about 6.9 at lr 3e-3 and 1e-2; pre-LN keeps learning (3.3917 at lr 3e-3); reordered sits in between (5.2274).
7. **Spikes.** The same spike steps appear in different runs and are among the hardest 3% of batches (ranks 1, 10, 23, 27 out of 1,000), so the spikes here are mostly caused by the batch content.

**Recommendations for building your own model:**

| Component | Recommendation | Reason |
|---|---|---|
| Norm position | pre-LN | the only layout that keeps learning at 3 and 10 times the normal lr (Step 5); at the normal lr only 0.02 behind post-LN (Step 4); used by GPT-2, Llama, Qwen (Literature) |
| Norm type | RMSNorm or LayerNorm without bias | a tie in this lab; RMSNorm is the modern choice and simpler, but do not expect a big speed-up (Step 2) |
| Implementation | `nn.RMSNorm` or `nn.LayerNorm`, not a hand-written formula | the hand-written formula is 1.55 times slower (Step 2) |
| Final norm | always use `ln_f` when the residual stream is not normalized (pre-LN, reordered) | the residual stream grows from Block to Block (Step 1) |
| Post-LN | avoid, unless with a long warmup, a small lr, and special initialization (for example DeepNet) | stuck at lr 3e-3 (Step 5) |
| Reordered norm | only together with QK-norm, as in OLMo 2 | without QK-norm it fell 0.35 behind in this lab (Step 4) |
| Extra stability | QK-norm | [Module 3](modul3.md) Step 6 |

!!! note "Limitations"
    The model has only 6 layers: the post-LN problem grows with depth (Literature: Xiong et al., 2020; Liu et al., 2020; Wang et al., 2022), and Step 3 does not reproduce the gradient pattern the paper predicts for deep models. One seed, so the `post_ln` difference (−0.0219) needs 2–3 more seeds. Reordered was tested without QK-norm, so the result does not judge the full OLMo 2 recipe. All variants use GPT-2 initialization and weight tying, which suit pre-LN. The stress test uses only two lrs with a 100-step warmup, and the spike definition turned out to be crossed by hard batches alone.

## Exercises

1. Compute LayerNorm and RMSNorm for x = [2, 4, 6, 8] by hand (ignore eps). Compare with the result for x = [1, 2, 3, 4] in Step 1.
2. Why does a pre-LN model need a final norm `ln_f`, while a post-LN model does not?
3. In Step 4, `post_ln` gives the best val loss. Why does this module still recommend pre-LN?
4. In Step 5, `post_ln` records 0 spikes. Does that mean post-LN is the most stable?
5. Design an experiment to test whether reordered norm becomes as good as pre-LN when QK-norm is added. What changes and what is compared?

<details>
<summary>Answer</summary>

1. x = [2, 4, 6, 8] is x = [1, 2, 3, 4] multiplied by 2. LayerNorm: mean 5, var (9 + 1 + 1 + 9) / 4 = 5, standard deviation √5 = 2.2361, result [−3, −1, 1, 3] / 2.2361 = [−1.3416, −0.4472, 0.4472, 1.3416]. RMSNorm: mean of x² = (4 + 16 + 36 + 64) / 4 = 30, rms √30 = 5.4772, result [0.3651, 0.7303, 1.0954, 1.4606]. Both match the result for x = [1, 2, 3, 4], because both norms are invariant to scaling.
2. In pre-LN, the residual stream is only summed and never normalized; its scale changes from Block to Block (in Step 1, the rms grows from 0.8034 to 1.8345). `ln_f` makes sure `lm_head` receives a vector at a fixed scale. In post-LN, the output of the last Block has just come out of `ln_2`, so it is already normalized.
3. The `post_ln` lead is only 0.0219, at the edge of seed noise, and only in one setting (lr 1e-3, warmup 200 steps, 6 layers). At lr 3e-3, `post_ln` gets stuck at a loss of about 6.9, while `pre_ln` keeps learning down to 3.39. The literature also shows that the post-LN problem gets worse in deeper models. For a model that will be scaled up, stability is worth more than a 0.02 difference.
4. No. The spike definition only records sudden jumps. Post-LN does not jump because it is already stuck at a loss of about 6.9 from the first few dozen steps, with a very small grad norm. A val loss of 6.9 means training failed.
5. Add a `qk_norm` field to `GPTConfig` and RMSNorm for q and k in `CausalSelfAttention`, as in Module 3 Step 6. Train `reordered_rms` with QK-norm and `pre_rms` with QK-norm, 3,000 steps, seed 42, then compare their val losses with each other and with the Step 4 results. To be fair, repeat with 2–3 seeds and also run the lr 3e-3 stress test.

</details>

## Further reading

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Chapter 4, *Implementing a GPT model from scratch to generate text*: layer normalization and shortcut (residual) connections | builds LayerNorm yourself and puts it into a GPT block with the pre-LN layout; the closest to this module's code |
| Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Chapter 3, *Looking Inside Large Language Models*: improvements to the Transformer block (pre-normalization and RMSNorm) | clear pictures of how the original Transformer block differs from a modern one |
| Simon J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023, free at [udlbook.github.io](https://udlbook.github.io/udlbook/) | Chapter 7 (gradients and initialization), Chapter 11 (residual networks and batch normalization), Chapter 12 (Transformers, including LayerNorm) | why gradients can shrink or grow in deep networks, and the role of residual connections and normalization |
| Stas Bekman, *Machine Learning Engineering Open Book*, free at [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | the part on training instabilities | practical notes on loss spikes and how to handle them in large training runs |
| PyTorch documentation, [`torch.nn.LayerNorm`](https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) and [`torch.nn.RMSNorm`](https://pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html) | the formula, and the arguments `eps`, `elementwise_affine`, and `bias` | the official source for the modules used throughout the notebook |
| Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton, *Layer Normalization*, 2016, [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) | the definition of LayerNorm | the original source of LayerNorm |
| Biao Zhang and Rico Sennrich, *Root Mean Square Layer Normalization*, 2019, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | the argument that scale invariance matters more than mean subtraction | the original source of RMSNorm |
| Ashish Vaswani et al., *Attention Is All You Need*, 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | the sublayer layout "LayerNorm(x + Sublayer(x))" and the warmup schedule | the source of the post-LN layout |
| Ruibin Xiong et al., *On Layer Normalization in the Transformer Architecture*, 2020, [arXiv:2002.04745](https://arxiv.org/abs/2002.04745) | post-LN and pre-LN gradients at initialization, and training pre-LN without warmup | the theory behind Steps 3 and 5 |
| Liyuan Liu et al., *Understanding the Difficulty of Training Transformers*, 2020, [arXiv:2004.08249](https://arxiv.org/abs/2004.08249) | why post-LN is unstable even though its gradient does not vanish, and why it can do better when training succeeds | explains the pattern in Steps 4 and 5 |
| Hongyu Wang et al., *DeepNet: Scaling Transformers to 1,000 Layers*, 2022, [arXiv:2203.00555](https://arxiv.org/abs/2203.00555) | DeepNorm: post-LN with an up-scaled residual and special initialization | an example of making post-LN stable in very deep models |
| Team OLMo, *2 OLMo 2 Furious*, 2025, [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | training stability: reordered norm, QK-norm, and initialization changes | the source of the reordered norm layout tested in this module |

## Download

- [Module 4 notebook (.ipynb)](../downloads/modul4.ipynb), without outputs.
- Prerequisites: run [Module 1](modul1.md), [Module 2A](modul2a.md), and [Module 2B](modul2b.md) first. This notebook uses `tokenizer/bpe_idwiki_4000.json`, `data/*.bin`, `data/meta.json`, and `ckpt/modul2_rope.pt`. Results are logged to `results/modul4.csv`, `results/modul4_bench.csv`, `results/modul4_grad.csv`, `results/modul4_depth.csv`, and `results/modul4_stress.csv`; checkpoints are saved as `ckpt/modul4_*.pt`.
- Packages: a CUDA build of `torch` that has `nn.RMSNorm` (available since PyTorch 2.4; this lab uses 2.14.0+cu130), `numpy`, `pandas`, `matplotlib`, `regex`.
- Time on the RTX 4050 Laptop (Measured): the Step 4 training cell takes 1,057.9 seconds (17.6 minutes) and the Step 5 stress test cell 514.9 seconds (8.6 minutes), including evaluation and saving checkpoints. All other cells together take under 2 minutes. About 28 minutes in total.
- Run the cells from top to bottom. Many cells use variables and functions defined in earlier steps; if the kernel restarts, start again from Step 0.

Author: M Farhan Tandia · Licence CC BY 4.0
