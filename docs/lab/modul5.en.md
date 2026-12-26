# Module 5 · Feed-forward network

[Module 3](modul3.md) and [Module 4](modul4.md) tested attention and normalization inside the transformer block. Module 5 moves on to the largest remaining component in every block: the **feed-forward network (FFN)**.

Every transformer block has two parts. The first, attention, lets each token pull information from the tokens before it. The second is the **feed-forward network (FFN)**, often also called the MLP (multi-layer perceptron). The FFN processes each token on its own. In our lab model, one token's vector holds 384 numbers. The FFN widens it to 1,536 numbers, applies an activation function to each number, then narrows it back to 384 numbers. No information moves between tokens inside the FFN.

It works in a simple way, but the FFN holds the largest share of parameters. One layer of the lab model has 589,824 attention parameters and 1,179,648 FFN parameters (Formula, computed in Step 1), so about two thirds of each layer's parameters sit in the FFN.

This module compares three generations of FFN design:

| Generation | What it contains | Example models (Literature) |
|---|---|---|
| Classic FFN | two matrices with a ReLU or GELU activation in between | original Transformer (ReLU), GPT-2 (GELU) |
| Gated FFN (GLU) | three matrices; one "gate" path controls another path. The SwiGLU version uses the SiLU activation | PaLM, Llama, Qwen, Mistral |
| Mixture of Experts (MoE) | several small FFNs (experts); each token uses only some of them | Switch Transformer, Mixtral, DeepSeek-V3, Qwen3-MoE |

**Place in the lab.** [Module 4](modul4.md) tested the other block component, normalization. Module 5 uses the RoPE model from [Module 2B](modul2b.md) and [Module 3](modul3.md) with its default layout (LayerNorm at the input of attention and FFN, or pre-LN): a small GPT with 12,158,208 parameters (about 12.2 million), 6 layers, 6 heads, context length 256 tokens, trained for 3,000 steps on Indonesian Wikipedia, with val loss 2.9034. Only the FFN changes. The question: with the same number of parameters used per token, do SwiGLU and MoE give a lower val loss than a GELU FFN, and what do they cost in speed and memory?

## Goals

After this module, we can:

1. Explain the role of the FFN in a transformer block, and compute the number of FFN and attention parameters from the model size.
2. Compare the ReLU, GELU, and SiLU activation functions by their values and gradients.
3. Explain the SwiGLU formula, why it uses three matrices, and how to choose the hidden width so its parameter count matches a classic FFN.
4. Compare training results of GELU, ReLU, and SwiGLU FFNs with the same parameter count.
5. Explain how Mixture of Experts works: router, experts, top-k, active parameters, and total parameters.
6. Explain the load-balancing loss, and what happens to the split of tokens across experts when that loss is removed.

## Why it matters

| Topic | The problem | Covered in |
|---|---|---|
| Parameters | about two thirds of each layer's parameters sit in the FFN, so FFN design decides where most of the model's memory goes | Step 1 |
| Quality | GPT-2 uses GELU, while Llama, Qwen, and Mistral use SwiGLU (Literature). We want to see whether the difference is measurable in a small model | Steps 2, 3, 4 |
| Large models with small compute | MoE adds total parameters without adding compute per token. Mixtral 8x7B stores about 47 billion parameters but uses only about 13 billion per token (Literature) | Step 5 |
| MoE stability | without an extra rule, the router can send almost all tokens to a few experts, so the other experts are rarely used | Step 6 |

## Prerequisites

- **Knowledge:** [Module 0](modul0.md) (measuring time, memory, and seeds), [Module 2A](modul2a.md) (how a small GPT works and how it is trained), and [Module 2B](modul2b.md) (RoPE). [Module 3](modul3.md) helps but is not required. Background on MoE is in [Theory: Foundations](../teori/fondasi.md), section Mixture of Experts (MoE).
- **Files from earlier modules:** the tokenizer vocabulary `tokenizer/bpe_idwiki_4000.json` (Module 1), the token data `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Module 2A), and the checkpoint `ckpt/modul2_rope.pt` (Module 2B).
- **To run the notebook:** an NVIDIA GPU with bf16 support (Ampere generation or newer) and about 28 minutes. Details are in the Download section.

**Setup code.** Step 0 of the notebook loads the measuring tools, tokenizer and data, model, and training functions from earlier modules, then checks the Module 2B checkpoint. The code is in the blocks below, closed by default.

??? example "Setup code 1: measuring tools"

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
    os.makedirs("results", exist_ok=True); os.makedirs("ckpt", exist_ok=True)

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

    # semua hasil training Modul 5 dicatat di sini
    LOG = "results/modul5.csv"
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

??? example "Setup code 3: GPT model with a selectable FFN"

    ```python
    # ═══ Setup 3: RoPE + model GPT dengan FFN yang bisa dipilih (dasar: Modul 2B) ═══
    # Attention sama persis dengan Modul 2B dan Modul 3. Yang baru hanya bagian FFN (MLP):
    #   ffn_type      : "gelu" (bawaan, = Modul 2B) | "relu" | "swiglu" | "moe"
    #   ffn_hidden    : lebar hidden FFN; None = 4 × n_embd = 1536
    #   n_expert, top_k, expert_hidden, aux_coef : setting MoE (dipakai mulai Langkah 5)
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

    # ── attention_core: q, k, v [B, h, T, 64] → y [B, h, T, 64] (RoPE + SDPA causal) ──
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
        ffn_type: str = "gelu"          # "gelu" | "relu" | "swiglu" | "moe"
        ffn_hidden: int = None          # None → 4 × n_embd = 1536
        n_expert: int = 4               # MoE: jumlah expert per layer
        top_k: int = 2                  # MoE: expert yang dipakai per token
        expert_hidden: int = 512        # MoE: hidden tiap expert (SwiGLU)
        aux_coef: float = 0.01          # MoE: koefisien load-balancing loss

    class CausalSelfAttention(nn.Module):
        def __init__(self, n_embd, n_head, block_size):
            super().__init__()
            self.n_head = n_head
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))   # tidak dipakai; ada agar ckpt lama cocok

        def forward(self, x):
            B, T, C = x.shape
            q, k, v = self.c_attn(x).split(C, dim=2)
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # [B, h, T, 64]
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            y = attention_core(self, q, k, v)
            return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

    # ── FFN klasik, 2 matrix: x [.., 384] → c_fc → [.., hidden] → aktivasi → c_proj → [.., 384] ──
    #   nama c_fc dan c_proj sama dengan Modul 2B → ckpt/modul2_rope.pt bisa dimuat
    class MLP(nn.Module):
        def __init__(self, n_embd, hidden, act="gelu"):
            super().__init__()
            self.c_fc = nn.Linear(n_embd, hidden, bias=False)          # up projection   384 → hidden
            self.act = nn.GELU() if act == "gelu" else nn.ReLU()
            self.c_proj = nn.Linear(hidden, n_embd, bias=False)        # down projection hidden → 384
        def forward(self, x):
            return self.c_proj(self.act(self.c_fc(x)))

    # ── SwiGLU, 3 matrix (Langkah 3): c_proj( SiLU(w1 x) * w3 x ) ──
    #   w1 : jalur gate (lewat SiLU) | w3 : jalur up (tanpa aktivasi) | c_proj : W2, down projection
    class SwiGLU(nn.Module):
        def __init__(self, n_embd, hidden):
            super().__init__()
            self.w1 = nn.Linear(n_embd, hidden, bias=False)
            self.w3 = nn.Linear(n_embd, hidden, bias=False)
            self.c_proj = nn.Linear(hidden, n_embd, bias=False)
        def forward(self, x):
            return self.c_proj(F.silu(self.w1(x)) * self.w3(x))

    def make_ffn(cfg):
        hidden = cfg.ffn_hidden or 4 * cfg.n_embd
        if cfg.ffn_type in ("gelu", "relu"):
            return MLP(cfg.n_embd, hidden, cfg.ffn_type)
        if cfg.ffn_type == "swiglu":
            return SwiGLU(cfg.n_embd, hidden)
        if cfg.ffn_type == "moe":
            return MoE(cfg)                                            # kelas MoE didefinisikan di Langkah 5a
        raise ValueError(f"ffn_type tidak dikenal: {cfg.ffn_type}")

    class Block(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=False)
            self.attn = CausalSelfAttention(cfg.n_embd, cfg.n_head, cfg.block_size)
            self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=False)
            self.mlp = make_ffn(cfg)
        def forward(self, x):
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x

    class GPT(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)          # tidak ada wpe: posisi dari RoPE
            self.h = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
            self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight                         # weight tying
            self.aux = None
            self.apply(self._init_weights)
            for nama, p in self.named_parameters():
                if nama.endswith("c_proj.weight"):                        # termasuk c_proj SwiGLU dan tiap expert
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
            # MoE: rata-rata load-balancing loss 6 layer (dipakai train_model); loss di atas tetap loss bahasa saja
            self.aux = torch.stack([b.mlp.aux_loss for b in self.h]).mean() if self.cfg.ffn_type == "moe" else None
            return logits, loss

    count_params = lambda m: sum(p.numel() for p in m.parameters())

    def count_active(m):
        """Parameter yang dipakai untuk 1 token. Dense: = total. MoE: hanya top_k dari n_expert expert."""
        total = count_params(m)
        if m.cfg.ffn_type != "moe":
            return total
        per_expert = count_params(m.h[0].mlp.experts[0])
        return total - m.cfg.n_layer * (m.cfg.n_expert - m.cfg.top_k) * per_expert

    print(f"GPT RoPE, FFN GELU (bawaan): {count_params(GPT(GPTConfig())):,} parameter")
    ```

??? example "Setup code 4: training, evaluation, and generate functions"

    ```python
    # ═══ Setup 4: training, evaluate, generate (dari Modul 2A langkah 5, + aux loss untuk MoE) ═══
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

    def routing_share(model):
        """MoE: [n_layer, n_expert] bagian penugasan token ke tiap expert (jumlah per layer = 1), dari forward terakhir."""
        c = torch.stack([b.mlp.last_counts for b in model.h]).float()
        return (c / c.sum(dim=1, keepdim=True)).cpu().numpy()

    def train_model(cfg, nama, max_steps=MAX_STEPS, eval_every=250, log_every=100, seed=42):
        set_seed(seed)
        model = GPT(cfg).to(device)
        opt = make_optimizer(model)
        moe = cfg.ffn_type == "moe"
        riwayat = {"step": [], "train_loss": [], "val_step": [], "val_loss": [], "aux": [], "usage": []}
        torch.cuda.reset_peak_memory_stats()
        t_mulai = time.perf_counter()
        for step in range(max_steps):
            lr = get_lr(step)
            for g in opt.param_groups:
                g["lr"] = lr
            xb, yb = get_batch("train")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(xb, yb)
                total = loss + cfg.aux_coef * model.aux if (moe and cfg.aux_coef > 0) else loss
            opt.zero_grad(set_to_none=True)
            total.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % log_every == 0 or step == max_steps - 1:
                riwayat["step"].append(step); riwayat["train_loss"].append(loss.item())
                extra = ""
                if moe:                                   # aux loss dan expert terbesar, dari batch training ini
                    share = routing_share(model)
                    riwayat["aux"].append(model.aux.item()); riwayat["usage"].append(share)
                    extra = f" | aux {model.aux.item():.3f} | expert terbesar {share.max():.0%}"
                print(f"step {step:5} | loss {loss.item():.3f} | lr {lr:.1e} | grad_norm {norm:.2f}{extra}"
                      f" | {time.perf_counter() - t_mulai:5.0f} s")
            if (step > 0 and step % eval_every == 0) or step == max_steps - 1:
                vl, _ = evaluate(model, n_batch=20)
                riwayat["val_step"].append(step); riwayat["val_loss"].append(vl)
                print(f"           val_loss {vl:.3f}")
        durasi = time.perf_counter() - t_mulai
        vl, bpb = evaluate(model)
        hasil = {"nama": nama, "ffn_type": cfg.ffn_type,
                 "ffn_hidden": cfg.expert_hidden if moe else (cfg.ffn_hidden or 4 * cfg.n_embd),
                 "n_expert": cfg.n_expert if moe else 0, "top_k": cfg.top_k if moe else 0,
                 "aux_coef": cfg.aux_coef if moe else 0, "params_total": count_params(model),
                 "params_active": count_active(model), "steps": max_steps, "val_loss": round(vl, 4),
                 "bpb": round(bpb, 4), "tok_per_s": round(max_steps * BATCH_SIZE * BLOCK_SIZE / durasi),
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

    def load_ckpt(path):
        """Load checkpoint dari train_model() → model siap dipakai."""
        ck = torch.load(path, map_location=device)
        model = GPT(GPTConfig(**ck["cfg"])).to(device)
        model.load_state_dict(ck["state"])
        return model
    print("alat training siap")
    ```

??? example "Setup code 5: check of the Module 2B checkpoint"

    ```python
    # ═══ Setup 5: cek: checkpoint RoPE dari Modul 2B dengan kelas baru harus memberi angka yang sama ═══
    model_rope = load_ckpt("ckpt/modul2_rope.pt")
    vl, bpb = evaluate(model_rope)
    print(f"rope (dari ckpt, kelas Modul 5): val_loss {vl:.4f} | bpb {bpb:.4f}   ← Modul 2B: 2.9034 | 1.2636")
    ```

## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 1 | What does the FFN do, and what share of the model's parameters sits in the FFN? | 58.21% of the model's parameters and 66.6% of each layer's parameters; changing one token changes the FFN output only at that token's position |
| 2 | How do ReLU, GELU, and SiLU differ? | at x = −1: ReLU 0, GELU −0.1587, SiLU −0.2689; the ReLU derivative is 0 over the whole negative side |
| 3 | What hidden width makes SwiGLU match the GELU FFN in parameters? | h = 1,024, so the model stays at 12,158,208 parameters |
| 4 | With equal parameters, which is best: GELU, ReLU, or SwiGLU? | val loss 2.9034 / 2.8966 / 2.8832; SwiGLU ahead by −0.0202, right at the tie threshold |
| 5 | How does MoE compare with dense SwiGLU at the same active parameters? | MoE 2.8271, better by 0.0561; speed 0.60 times, peak memory +459 MB |
| 6 | What happens without the load-balancing loss? | largest expert on average 40.7% (with the aux loss 30.4%); val loss 2.8424, a tie with the MoE that has the aux loss |
| 7 | How do the five runs compare, and what are the limits? | final table and charts of val loss and speed |

!!! note "Number labels"
    Every number carries a label for where it comes from: **Measured** (output of the notebook), **Formula** (computed, with the arithmetic shown), **Estimate** (a rough figure or a suspected cause that was not measured), and **Literature** (from a paper or technical report). The definitions are on the [home page](../index.md).

## Glossary

| Term | Meaning | Example in this module |
|---|---|---|
| Block, layer | One transformer block holds attention and an FFN, each preceded by LayerNorm and wrapped in a residual connection. "Layer" is used with the same meaning. | the lab model has 6 blocks |
| `n_embd`, d | Length of each token's vector inside the model (model dimension). | 384 |
| Residual connection | The output of attention or the FFN is added to its input: x = x + FFN(LayerNorm(x)). | |
| Linear layer, weight matrix | Multiplying a vector by a weight matrix: d input numbers become h output numbers, with d × h parameters. The lab model uses linear layers without bias. | `nn.Linear(384, 1536, bias=False)` |
| FFN (feed-forward network), MLP | The part of the block that processes each token on its own with two or three linear layers and one activation function. | classes `MLP`, `SwiGLU`, `MoE` |
| Hidden, h | Width of the FFN's middle layer: how many numbers the first linear layer produces. | 1,536 (GELU), 1,024 (SwiGLU) |
| Up projection, down projection | The linear layer that widens (d to h) and the one that narrows back (h to d). | `c_fc` (up), `c_proj` (down) |
| Activation function | A function applied to each number separately, so the FFN can compute more than a plain matrix product. | ReLU, GELU, SiLU |
| ReLU | max(0, x): negative numbers become 0, positive numbers stay. | ReLU(−1) = 0 |
| GELU | x × Φ(x). Similar to ReLU but smooth, and slightly negative for small negative x. | GELU(−1) = −0.1587 |
| Φ(x) | The probability that a random number from the standard normal distribution (mean 0, standard deviation 1) is below x. | Φ(0) = 0.5 |
| Sigmoid, σ(x) | 1 / (1 + e^(−x)): maps any number to a value between 0 and 1. | σ(0) = 0.5 |
| SiLU, Swish | x × σ(x). Shaped like GELU. | SiLU(−1) = −0.2689 |
| Gradient | The direction and size of the change in each weight that lowers the loss. The activation's derivative decides how much gradient passes through. | the ReLU derivative for x < 0 is 0 |
| Dead neuron | A ReLU neuron whose input is always negative, so its output and gradient are always 0 and its weights are never updated again. | Step 2 |
| GLU (gated linear unit) | An FFN with two paths from the same input: a gate path through an activation function and an up path without one. The two are multiplied element by element. | Step 3 |
| SwiGLU | A GLU with the SiLU activation: W2(SiLU(W1 x) ⊙ W3 x). | `ffn_type="swiglu"` |
| ⊙ | Element-by-element multiplication: [1, 2] ⊙ [3, 4] = [3, 8]. | |
| Parameter-matched | Two model variants built with the same parameter count, so a quality difference does not come from model size. | SwiGLU with h = 1,024 |
| MoE (Mixture of Experts) | The FFN is replaced by several small FFNs (experts) and a router; each token is processed by only some of the experts. | 4 experts, top-2 |
| Expert | One small FFN inside an MoE layer. In this module each expert is a SwiGLU with hidden 512. | |
| Router | A small linear layer that gives each token a score for each expert, then picks which experts to use. | `nn.Linear(384, 4)` |
| Softmax | Turns a list of scores into probabilities that are all positive and sum to 1. | |
| Top-k routing | Each token goes to the k experts with the highest router probability. The output is the weighted sum of those k experts' outputs. | k = 2 |
| Total parameters, active parameters | Total: all parameters stored in memory. Active: the parameters actually used to compute one token. In a dense model the two are equal. | lab MoE: 19.2 million total, 12.2 million active |
| Dense, sparse | Dense: every token uses all parameters. Sparse: each token uses only some. MoE is sparse. | |
| Load-balancing loss (aux loss) | An extra loss that grows when tokens pile up on a few experts: N × Σ fᵢ × Pᵢ. It equals 1 when the split is even. | Step 5 |
| fᵢ, Pᵢ | fᵢ: the share of token assignments that land on expert i. Pᵢ: the average router probability for expert i. | even: fᵢ = Pᵢ = 0.25 |
| `aux_coef` | The multiplier on the aux loss before it is added to the language loss. | 0.01 (Step 5), 0 (Step 6) |
| Collapse (routing collapse) | The router sends almost all tokens to a few experts; the other experts are rarely or never used. | Step 6 |
| Capacity factor | A cap on tokens per expert in large MoE implementations; tokens above the cap are dropped. The lab implementation has no such cap. | |
| Loss, val loss | Loss measures how wrong the next-token guesses are; lower is better. Val loss is the loss on validation data not used for training. | 2.9034 for the RoPE model |
| bpb (bits per byte) | Val loss in bits per byte of text: val loss / ln 2 / average bytes per token. | 1.2636 for the RoPE model |
| Step | One weight update during training. | 3,000 steps per run |
| Seed | The starting number of the random number generator. The same seed gives the same initial weights and data order. | 42 |
| bf16, autocast | bf16: a 16-bit number format. Autocast: PyTorch runs matmuls in bf16 while weights stay stored in fp32. | |
| Speed (tok/s) | Tokens per second during training. | |
| Peak memory | The highest GPU memory use during training, in MB. | |
| Kernel | One small program run on the GPU. Every kernel launch has a small fixed cost. | |

## Step 1: the role of the FFN and its parameter count

In every block, data flows like this:

```
x = x + attention(LayerNorm(x))     # a token pulls information from other tokens
x = x + FFN(LayerNorm(x))           # each token is processed on its own
```

The classic FFN in the lab model does three operations for each token:

| Operation | What it does | Size of one token's vector |
|---|---|---|
| up projection | multiply by the matrix `c_fc` of size 384 × 1,536 | 384 becomes 1,536 |
| activation | GELU applied to each number | stays 1,536 |
| down projection | multiply by the matrix `c_proj` of size 1,536 × 384 | 1,536 becomes 384 |

The division of labour is often described this way: attention moves information between tokens, and the FFN processes the information already gathered at each token. Interpretability research found that much of a model's knowledge, such as facts, is stored in FFN weights (Literature: Geva et al., 2021). This module does not test that claim.

**Parameters per layer (Formula).** Linear layers in the lab model have no bias, so their parameter count is exactly input × output:

- attention: `c_attn` 384 × (3 × 384) plus `c_proj` 384 × 384, that is 4 × 384 × 384 = 589,824;
- GELU FFN: `c_fc` 384 × 1,536 plus `c_proj` 1,536 × 384, that is 2 × 384 × 1,536 = 1,179,648;
- two LayerNorms, 384 weights each: 768.

One layer holds 589,824 + 1,179,648 + 768 = 1,770,240 parameters, and the FFN holds 1,179,648 / 1,770,240 = 66.6% of them.

**Experiment.** The notebook counts the parameters of each group in the whole model. Then, with the RoPE model already trained in Module 2B, it builds a random input for 8 tokens at layer 0, makes a copy that differs only at token position 3, and records the largest output difference of attention and of the FFN at each position.

??? example "Code for step 1: parameters per group and the per-token test"

    ```python
    # ── 1. Parameter per kelompok: embedding, attention, FFN, LayerNorm ──
    #   embedding dihitung sekali: lm_head memakai weight yang sama (weight tying)
    m = GPT(GPTConfig())
    kelompok = {"embedding (wte = lm_head)": 0, "attention (c_attn + c_proj)": 0, "FFN (c_fc + c_proj)": 0,
                "LayerNorm di block (ln_1, ln_2)": 0, "LayerNorm akhir (ln_f)": 0}
    for nama, p in m.named_parameters():
        if nama.startswith("wte"):    kelompok["embedding (wte = lm_head)"] += p.numel()
        elif ".attn." in nama:        kelompok["attention (c_attn + c_proj)"] += p.numel()
        elif ".mlp." in nama:         kelompok["FFN (c_fc + c_proj)"] += p.numel()
        elif nama.startswith("h."):   kelompok["LayerNorm di block (ln_1, ln_2)"] += p.numel()
        else:                         kelompok["LayerNorm akhir (ln_f)"] += p.numel()
    total = count_params(m)
    print(f"{'kelompok':31} | {'seluruh model':>13} | {'per layer':>10} | bagian model")
    for k, v in kelompok.items():
        per_layer = f"{v // 6:,}" if k.split()[0] in ("attention", "FFN") or "di block" in k else ""
        print(f"{k:31} | {v:13,} | {per_layer:>10} | {v / total:7.2%}")
    print(f"{'total':31} | {total:13,} |")
    ffn1, attn1 = 2 * 384 * 1536, 4 * 384 * 384
    print(f"\nRumus per layer: attention 4 × 384 × 384 = {attn1:,} | FFN 2 × 384 × 1536 = {ffn1:,}"
          f" | FFN / (attention + FFN + LayerNorm) = {ffn1 / (attn1 + ffn1 + 768):.1%}")
    del m

    # ── 2. FFN bekerja per token: ubah 1 token (posisi 3), lihat posisi mana yang output-nya berubah ──
    #   x, x2 : [1, 8, 384], sama persis kecuali token posisi 3
    blk = model_rope.h[0]
    set_seed(0)
    x = torch.randn(1, 8, 384, device=device)
    x2 = x.clone(); x2[0, 3] = torch.randn(384, device=device)
    with torch.no_grad():
        beda_attn = (blk.attn(blk.ln_1(x)) - blk.attn(blk.ln_1(x2))).abs().amax(dim=-1)[0]   # [8]
        beda_ffn = (blk.mlp(blk.ln_2(x)) - blk.mlp(blk.ln_2(x2))).abs().amax(dim=-1)[0]      # [8]
    print("\nposisi token        :", "  ".join(f"{i:7}" for i in range(8)))
    print("beda maks attention :", "  ".join(f"{v:7.4f}" for v in beda_attn.tolist()))
    print("beda maks FFN       :", "  ".join(f"{v:7.4f}" for v in beda_ffn.tolist()))
    ```

**Result (Measured):**

| Group | Whole model | Per layer | Share of model |
|---|---|---|---|
| embedding (`wte`, shared with `lm_head`) | 1,536,384 | | 12.64% |
| attention (`c_attn` + `c_proj`) | 3,538,944 | 589,824 | 29.11% |
| FFN (`c_fc` + `c_proj`) | 7,077,888 | 1,179,648 | 58.21% |
| LayerNorm in blocks (`ln_1`, `ln_2`) | 4,608 | 768 | 0.04% |
| final LayerNorm (`ln_f`) | 384 | | 0.00% |
| total | 12,158,208 | | |

Largest output difference after token position 3 is changed:

| Token position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| attention | 0 | 0 | 0 | 0.1170 | 0.0809 | 0.0606 | 0.0419 | 0.0444 |
| FFN | 0 | 0 | 0 | 4.1480 | 0 | 0 | 0 | 0 |

**How to read the result:**

- **The FFN is the largest parameter group.** 58.21% of the model's parameters are in the FFN, twice the attention share (29.11%). Almost all of the rest is the embedding (12.64%); LayerNorm is under 0.1%. In large models the embedding share is much smaller because the number of layers and `n_embd` are much larger relative to the vocabulary size, so the FFN share approaches two thirds of the whole model (Estimate, from the same formula).
- **The FFN works per token.** Changing token position 3 changes the FFN output only at position 3. The attention output changes at positions 3 to 7, because the later tokens look at token 3. Positions 0 to 2 do not change, because the causal mask stops them from looking ahead.
- **What this means for implementation:** the FFN for all tokens can be computed at once as one large matrix product, [B × T, 384] times [384, 1,536]. The same property lets the MoE in Step 5 send different tokens to different experts.

## Step 2: the ReLU, GELU, and SiLU activation functions

Without an activation function, two linear layers in a row are the same as one linear layer, because the product of two matrices is still one matrix. An activation function between them breaks that simplification. The three functions compared:

| Function | Formula | Behaviour |
|---|---|---|
| ReLU | max(0, x) | simple; every negative number becomes 0, and its gradient is also 0 there |
| GELU | x × Φ(x) | smooth; small negative numbers become slightly negative, large negative numbers approach 0 |
| SiLU (Swish) | x × σ(x), with σ(x) = 1 / (1 + e^(−x)) | shaped like GELU; used inside SwiGLU |

For large positive x, all three are close to x. They differ around 0 and on the negative side. Example for x = −1 (Formula):

- ReLU(−1) = max(0, −1) = 0;
- GELU(−1) = −1 × Φ(−1) = −1 × 0.1587 = −0.1587;
- SiLU(−1) = −1 × σ(−1) = −1 × 1 / (1 + e¹) = −1 × 0.2689 = −0.2689.

The gradient matters too. The ReLU derivative for negative x is 0, so a neuron whose input is always negative never gets a gradient and stops learning (dead neuron). GELU and SiLU still give a small gradient for negative x.

**Experiment.** The notebook computes the value and derivative of the three functions at nine points with `torch.autograd`, on the CPU, without a model.

??? example "Code for step 2: values and derivatives of ReLU, GELU, SiLU"

    ```python
    # ── Nilai dan gradient ReLU, GELU, SiLU di beberapa titik ──
    #   xs : 9 titik; requires_grad agar turunan bisa dihitung dengan autograd
    fungsi = {"ReLU": F.relu, "GELU": F.gelu, "SiLU": F.silu}
    xs = torch.tensor([-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3], dtype=torch.float64, requires_grad=True)
    nilai, turunan = {}, {}
    for nama, f in fungsi.items():
        y = f(xs)
        g, = torch.autograd.grad(y.sum(), xs)
        nilai[nama], turunan[nama] = y.detach(), g
    print("     x |   ReLU    GELU    SiLU | turunan: ReLU    GELU    SiLU")
    for i, x in enumerate(xs.tolist()):
        print(f"{x:6.1f} | " + " ".join(f"{nilai[n][i]:7.4f}" for n in fungsi) +
              " |          " + " ".join(f"{turunan[n][i]:7.4f}" for n in fungsi))

    # ── Grafik x dari −4 sampai 4 ──
    xg = torch.linspace(-4, 4, 401, requires_grad=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for nama, f in fungsi.items():
        y = f(xg)
        g, = torch.autograd.grad(y.sum(), xg)
        ax[0].plot(xg.detach(), y.detach(), label=nama)
        ax[1].plot(xg.detach(), g, label=nama)
    for a, judul in zip(ax, ["nilai f(x)", "turunan f'(x)"]):
        a.axhline(0, color="gray", lw=0.5); a.axvline(0, color="gray", lw=0.5)
        a.set_title(judul); a.set_xlabel("x"); a.grid(alpha=0.3); a.legend()
    plt.tight_layout(); plt.show()
    ```

**Result (Measured):**

| x | ReLU | GELU | SiLU | ReLU derivative | GELU derivative | SiLU derivative |
|---|---|---|---|---|---|---|
| −3 | 0 | −0.0040 | −0.1423 | 0 | −0.0119 | −0.0881 |
| −2 | 0 | −0.0455 | −0.2384 | 0 | −0.0852 | −0.0908 |
| −1 | 0 | −0.1587 | −0.2689 | 0 | −0.0833 | 0.0723 |
| −0.5 | 0 | −0.1543 | −0.1888 | 0 | 0.1325 | 0.2600 |
| 0 | 0 | 0 | 0 | 0 | 0.5000 | 0.5000 |
| 0.5 | 0.5000 | 0.3457 | 0.3112 | 1 | 0.8675 | 0.7400 |
| 1 | 1.0000 | 0.8413 | 0.7311 | 1 | 1.0833 | 0.9277 |
| 2 | 2.0000 | 1.9545 | 1.7616 | 1 | 1.0852 | 1.0908 |
| 3 | 3.0000 | 2.9960 | 2.8577 | 1 | 1.0119 | 1.0881 |

**How to read the result:**

- **For large positive x, the three are almost equal.** At x = 3: ReLU 3, GELU 2.996, SiLU 2.858.
- **They differ on the negative side.** ReLU cuts every negative number to 0. GELU and SiLU go slightly negative and then return towards 0. SiLU dips deeper and returns more slowly: at x = −3, SiLU is still −0.14, while GELU is already −0.004.
- **The GELU and SiLU derivatives on the negative side are small, but not 0.** They are exactly 0 only at the lowest point of the curve (for GELU, between x = −1 and x = −0.5, visible from the sign change of the derivative). So a neuron with a slightly negative input still gets a gradient. With ReLU, that neuron gets no gradient at all.
- The GELU and SiLU derivatives are slightly above 1 for x around 1 to 3 (for example 1.0852 at x = 2 for GELU), because the curve is a little steeper than the line y = x before it approaches it.

## Step 3: GLU and SwiGLU with the same parameter count

The classic FFN has one path: x is widened, passed through an activation, then narrowed. A GLU uses two parallel paths from the same input:

- the **gate** path: W1 x, then an activation function;
- the **up** path: W3 x, without activation.

The two results are multiplied element by element (⊙), then narrowed with W2. When the gate activation is SiLU, the result is called SwiGLU:

```
classic FFN : W2 · GELU(W1 x)
SwiGLU      : W2 · ( SiLU(W1 x) ⊙ W3 x )
```

**Example with hidden 2 (Formula).** Suppose W1 x = [2; −1] and W3 x = [0.5; 3]. SiLU(2) = 2 × σ(2) = 1.7616 and SiLU(−1) = −0.2689, so gate = [1.7616; −0.2689]. The product is [1.7616 × 0.5; −0.2689 × 3] = [0.8808; −0.8068]. The second number on the up path is fairly large (3), but its gate is small, so only part of it passes. Every number in the hidden layer has its own "tap", and the input sets how far it opens.

**Keeping the parameter count equal (Formula).** SwiGLU needs three matrices: W1 and W3 (each d × h) and W2 (h × d). If h stays at 1,536, the count is 3 × 384 × 1,536 = 1,769,472 per layer, 1.5 times the GELU FFN, and the comparison is no longer fair. To match:

$$3 \times 384 \times h = 1{,}179{,}648 \quad\Rightarrow\quad h = 1{,}179{,}648 / 1{,}152 = 1{,}024$$

In general h = 2/3 × 4d = 8/3 × d. Llama uses this rule and then rounds h up to a multiple of 256 so the size suits the GPU (Literature). For Llama 7B with d = 4,096: 8/3 × 4,096 = 10,922.7, rounded to 11,008.

Shazeer (2020) compared several GLU variants at equal parameter count and compute, and reported that SwiGLU and GEGLU gave the lowest perplexity (Literature). The author closes the paper by admitting he has no explanation for why these architectures work better.

**Experiment.** The notebook builds models for four FFN settings and counts their parameters, then checks that the `SwiGLU` class gives the same output as the formula written directly with its weights.

??? example "Code for step 3: parameters of four FFN settings and the SwiGLU check"

    ```python
    # ── 1. Parameter FFN per layer dan parameter model untuk 4 setting ──
    setting_ffn = [("gelu",   "gelu",   1536), ("relu",   "relu",   1536),
                   ("swiglu, h=1536 (tidak disamakan)", "swiglu", 1536), ("swiglu, h=1024 (disamakan)", "swiglu", 1024)]
    print(f"{'FFN':34} | hidden | matrix | FFN per layer | parameter model")
    for label, jenis, h in setting_ffn:
        m = GPT(GPTConfig(ffn_type=jenis, ffn_hidden=h))
        per_layer = count_params(m.h[0].mlp)
        n_mat = len(list(m.h[0].mlp.parameters()))
        print(f"{label:34} | {h:6} | {n_mat:6} | {per_layer:13,} | {count_params(m):15,}")
        del m

    # ── 2. Aturan hidden Llama: 8/3 × d, dibulatkan ke atas ke kelipatan 256 ──
    def hidden_llama(d, kelipatan=256):
        h = int(2 * (4 * d) / 3)
        return kelipatan * ((h + kelipatan - 1) // kelipatan)
    for d in [384, 4096]:
        print(f"\nd = {d:5}: 8/3 × d = {8 / 3 * d:9.1f} → hidden Llama = {hidden_llama(d):,}", end="")
    print()

    # ── 3. Cek: kelas SwiGLU = rumus W2 (SiLU(W1 x) ⊙ W3 x) ──
    set_seed(0)
    sw = SwiGLU(384, 1024).to(device)
    x = torch.randn(4, 384, device=device)
    with torch.no_grad():
        y_kelas = sw(x)
        y_rumus = (F.silu(x @ sw.w1.weight.T) * (x @ sw.w3.weight.T)) @ sw.c_proj.weight.T
    print(f"\nSwiGLU kelas vs rumus: beda maks {(y_kelas - y_rumus).abs().max().item():.1e} | bentuk output {tuple(y_kelas.shape)}")

    # ── 4. Contoh kecil hidden 2: gate = SiLU([2, −1]), up = [0.5, 3] ──
    gate = F.silu(torch.tensor([2.0, -1.0])); up = torch.tensor([0.5, 3.0])
    print("contoh kecil: SiLU(gate) =", gate.numpy().round(4), "| ⊙ up =", (gate * up).numpy().round(4))
    ```

**Result (Measured):**

| FFN | Hidden | Matrices | FFN parameters per layer | Model parameters |
|---|---|---|---|---|
| GELU | 1,536 | 2 | 1,179,648 | 12,158,208 |
| ReLU | 1,536 | 2 | 1,179,648 | 12,158,208 |
| SwiGLU, h = 1,536 (not matched) | 1,536 | 3 | 1,769,472 | 15,697,152 |
| SwiGLU, h = 1,024 (matched) | 1,024 | 3 | 1,179,648 | 12,158,208 |

The `SwiGLU` class and the direct formula give identical outputs (largest difference 0). The hidden-2 example with `F.silu` gives [0.8808; −0.8068], the same as the hand calculation.

**How to read the result:**

- **SwiGLU with h = 1,024 has exactly the same parameter count as GELU and ReLU**, namely 12,158,208 for the whole model. These three models are trained in Step 4.
- Without the adjustment (h = 1,536), the SwiGLU model has 15,697,152 parameters, 29% more (15,697,152 / 12,158,208 = 1.29). If that model gave a lower val loss, we could not tell whether the cause was the SwiGLU shape or the model size.
- A narrower hidden layer (1,024) does not mean less capacity. The parameter count is the same, just split over three matrices.

## Step 4: training GELU, ReLU, and SwiGLU

The three FFNs are trained with exactly the Module 2B setting: 3,000 steps, batch 32 × 256 tokens, peak learning rate 1e-3 with a 200-step warmup then cosine down to 1e-4, bf16, seed 42. All three have 12,158,208 parameters, so differences in val loss come from the FFN shape.

| Run | FFN | Hidden | FFN parameters per layer |
|---|---|---|---|
| `gelu` | GELU, 2 matrices | 1,536 | 1,179,648 |
| `relu` | ReLU, 2 matrices | 1,536 | 1,179,648 |
| `swiglu` | SwiGLU, 3 matrices | 1,024 | 1,179,648 |

The `gelu` run is the same model as in Module 2B. We train it again to confirm that this notebook's training code gives the same number, and because speed and peak memory are only fair to compare between runs in the same session. Tie threshold in this lab: a val loss difference below ±0.02 counts as a tie, because a difference that large can come from the seed alone.

??? example "Code for step 4: three training runs"

    ```python
    # ── Training 3 FFN dense, setting SAMA PERSIS dengan Modul 2B (seed 42, 3.000 step) ──
    #   hasil_semua[nama]   : dictionary hasil (val loss, bpb, tok/s, peak MB, parameter)
    #   riwayat_semua[nama] : riwayat loss untuk grafik
    hasil_semua, riwayat_semua = {}, {}
    for nama, cfg in [("gelu",   GPTConfig(ffn_type="gelu")),
                      ("relu",   GPTConfig(ffn_type="relu")),
                      ("swiglu", GPTConfig(ffn_type="swiglu", ffn_hidden=1024))]:
        print(f"=== {nama} ===")
        m, riw, hasil = train_model(cfg, nama=nama)
        log_result(hasil)
        torch.save({"cfg": m.cfg.__dict__, "state": m.state_dict()}, f"ckpt/modul5_{nama}.pt")
        hasil_semua[nama], riwayat_semua[nama] = hasil, riw
        del m; torch.cuda.empty_cache()
        print(f"tersimpan: ckpt/modul5_{nama}.pt\n")
    ```

??? example "Code for step 4: comparison table and val loss curve"

    ```python
    # ── Tabel: GELU vs ReLU vs SwiGLU (parameter sama) ──
    dasar = hasil_semua["gelu"]
    print("run    | hidden | parameter  | val_loss | selisih vs gelu | bpb    | tok/s   | peak MB | menit")
    for nama in ["gelu", "relu", "swiglu"]:
        h = hasil_semua[nama]
        print(f"{nama:6} | {h['ffn_hidden']:6} | {h['params_total']:10,} | {h['val_loss']:8.4f} | {h['val_loss'] - dasar['val_loss']:+15.4f} |"
              f" {h['bpb']:.4f} | {h['tok_per_s']:7,} | {h['peak_mb']:7} | {h['menit']:5}")
    print(f"\ngelu (run ulang) vs Modul 2B: {dasar['val_loss']:.4f} vs 2.9034 (selisih {dasar['val_loss'] - 2.9034:+.4f})")

    # ── Grafik val loss selama training ──
    plt.figure(figsize=(7, 3.8))
    for nama in ["gelu", "relu", "swiglu"]:
        r = riwayat_semua[nama]
        plt.plot(r["val_step"], r["val_loss"], "o-", ms=3, label=nama)
    plt.xlabel("step"); plt.ylabel("val loss (20 batch)"); plt.ylim(2.8, 4.0)
    plt.grid(alpha=0.3); plt.legend(); plt.title("val loss selama training, FFN dense"); plt.show()
    ```

**Result (Measured):**

| Run | val loss | Difference from `gelu` | bpb | Training speed | Peak memory | Duration |
|---|---|---|---|---|---|---|
| `gelu` | 2.9034 | 0 | 1.2636 | 104,802 tok/s | 1,394 MB | 3.9 minutes |
| `relu` | 2.8966 | −0.0068 | 1.2606 | 102,590 tok/s | 1,255 MB | 4.0 minutes |
| `swiglu` | 2.8832 | −0.0202 | 1.2548 | 98,759 tok/s | 1,522 MB | 4.1 minutes |

The `gelu` run gives val loss 2.9034 and bpb 1.2636, exactly the same as Module 2B. Val loss over 20 batches during training:

| Step | `gelu` | `relu` | `swiglu` |
|---|---|---|---|
| 250 | 4.604 | 4.546 | 4.513 |
| 750 | 3.881 | 3.706 | 3.690 |
| 1,500 | 3.255 | 3.220 | 3.225 |
| 2,999 | 2.942 | 2.934 | 2.922 |

**How to read the result:**

- **SwiGLU gives the lowest val loss, but the gap sits right at the tie threshold.** The difference of −0.0202 is almost equal to the ±0.02 threshold. With one seed per variant, the safe conclusion is "SwiGLU is not worse, probably slightly better". The direction matches Shazeer (2020), who used much larger models and much longer training (Literature).
- **ReLU and GELU tie** (difference −0.0068). In this small model, the shape of the activation on the negative side makes no measurable difference.
- **SwiGLU's lead is largest early in training.** At step 750, SwiGLU is 0.19 below GELU (3.690 and 3.881). At the end, the gap is down to 0.02. Our guess is that with the same learning rate and number of steps, the three models end up near a limit set by model size and data (Estimate).
- **The cost of SwiGLU: speed down 5.8% and peak memory up 128 MB** compared with GELU (98,759 / 104,802 = 0.942; 1,522 − 1,394 = 128 MB). The matmul work is the same (Formula: 3 × 384 × 1,024 = 2 × 384 × 1,536 multiplications per token per layer). The speed gap probably comes from three smaller matmuls, plus SiLU and the element-by-element product (Estimate). For memory: the GELU FFN stores two hidden-width tensors per token for the backward pass, 2 × 1,536 = 3,072 numbers, while SwiGLU stores four, 4 × 1,024 = 4,096 numbers. The difference is 1,024 numbers × 8,192 tokens per batch × 6 layers × 2 bytes = 100,663,296 bytes = 96 MB (Estimate), close to the measured 128 MB.
- **ReLU uses the least memory** (1,255 MB, 139 MB less than GELU). The ReLU derivative can be computed from its output, which is already stored for the backward pass of `c_proj`, so the ReLU FFN stores only one hidden-width tensor. The difference is 1,536 numbers × 8,192 tokens × 6 layers × 2 bytes = 150,994,944 bytes = 144 MB (Estimate, from how PyTorch autograd stores tensors), close to the measured 139 MB.

## Step 5: Mixture of Experts

In a dense FFN, every token uses all FFN parameters. MoE replaces the single FFN with several small FFNs (experts) and a router. For each token:

1. The router (a 384 × 4 linear layer) gives a score for each expert, and softmax turns the scores into probabilities.
2. The token goes only to the top-k experts with the highest probability. In this module k = 2 out of 4 experts.
3. The FFN output is the sum of those two experts' outputs, each multiplied by its weight. The weights are the router probabilities of the two experts, divided by their sum so they add up to 1.

**Example (Formula).** The router gives probabilities [0.40; 0.10; 0.35; 0.15] for experts 0 to 3. The top 2 are expert 0 (0.40) and expert 2 (0.35). Their weights are 0.40 / 0.75 = 0.533 and 0.35 / 0.75 = 0.467, so output = 0.533 × expert0(x) + 0.467 × expert2(x). Experts 1 and 3 are not computed at all for this token.

<div class="viz" data-viz="moe"></div>

So there are two kinds of parameter count. Total parameters decide the memory needed to store the model. Active parameters decide the compute per token. Mixtral 8x7B has 8 experts per layer and uses 2 per token: about 47 billion parameters in total, about 13 billion active (Literature). DeepSeekMoE uses more, smaller experts, plus experts that every token always uses (shared experts) (Literature).

**MoE design in this lab (Formula).** To be fair against dense SwiGLU, the active parameters per token are kept equal:

| | Dense SwiGLU (Step 4) | MoE (Step 5) |
|---|---|---|
| FFN | 1 SwiGLU, h = 1,024 | 4 SwiGLU experts, each h = 512, top-2 |
| Parameters of one expert | | 3 × 384 × 512 = 589,824 |
| Active FFN parameters per token, per layer | 3 × 384 × 1,024 = 1,179,648 | 2 × 589,824 = 1,179,648, plus router 384 × 4 = 1,536 |
| Total FFN parameters per layer | 1,179,648 | 4 × 589,824 + 1,536 = 2,360,832 |

This MoE computes almost as much per token as dense SwiGLU (the only difference is the router), but stores twice as many FFN parameters.

**Load-balancing loss.** The router is trained together with the model, and a loop can form: an expert that is chosen often learns more, so it gets better, so it is chosen more often. Switch Transformer (Fedus et al., 2021) adds a small loss to prevent this (Literature):

$$\text{aux} = N \times \sum_i f_i \times P_i$$

N is the number of experts (4). fᵢ is the share of assignments that land on expert i in one batch; with top-2, each token has 2 assignments. Pᵢ is the average router probability for expert i. The fᵢ sum to 1, and so do the Pᵢ.

Example (Formula): if the split is even, fᵢ = Pᵢ = 0.25, and aux = 4 × 4 × 0.25 × 0.25 = 1.0. If all tokens land on experts 0 and 1 only (f = P = [0.5; 0.5; 0; 0]), aux = 4 × (0.25 + 0.25) = 2.0. fᵢ comes from the top-k choice, so it has no gradient; the gradient flows through Pᵢ and pushes the router to lower the probability of overused experts. This loss is multiplied by `aux_coef` = 0.01 (the Switch Transformer value) and added to the language loss. In this lab the aux loss is averaged over the six layers.

**Experiment.** The notebook writes the `MoE` class (router, 4 experts `SwiGLU(384, 512)`, top-2, aux loss), checks it on 4 tokens with a random router, then trains an MoE model with `aux_coef` = 0.01 and all other settings as in Step 4. After training, the share of assignments per expert is measured on the first 20 batches of validation data (20 × 32 × 256 = 163,840 tokens).

!!! warning "This implementation is written to be readable, not fast"
    The `MoE` class uses a Python loop over the 4 experts in every layer, and `torch.where` makes the CPU wait for the GPU each time, because the number of tokens per expert must be known first. Implementations for large models use special kernels that compute all experts at once (for example grouped GEMM) and spread experts over several GPUs. MoE speed in this lab is lower than what can be reached.

??? example "Code for step 5: the MoE class and the check on 4 tokens"

    ```python
    # ── MoE: router + n_expert expert SwiGLU; tiap token dikirim ke top_k expert ──
    #   x       : [B, T, 384] → xf [N, 384], N = B × T token
    #   probs   : [N, 4] peluang router (fp32), jumlah per token = 1
    #   w, idx  : [N, 2] bobot (dinormalisasi, jumlah = 1) dan nomor 2 expert terpilih
    #   aux_loss: N_expert × Σ f_i × P_i (Switch Transformer); 1,0 kalau rata
    #   last_counts : [4] jumlah penugasan ke tiap expert di forward terakhir (untuk mengukur pembagian token)
    class MoE(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.n_expert, self.top_k = cfg.n_expert, cfg.top_k
            self.router = nn.Linear(cfg.n_embd, cfg.n_expert, bias=False)
            self.experts = nn.ModuleList([SwiGLU(cfg.n_embd, cfg.expert_hidden) for _ in range(cfg.n_expert)])
            self.aux_loss, self.last_counts = None, None

        def forward(self, x):
            B, T, C = x.shape
            xf = x.reshape(-1, C)                                        # [N, 384]
            probs = F.softmax(self.router(xf).float(), dim=-1)           # [N, 4]
            w, idx = probs.topk(self.top_k, dim=-1)                      # [N, 2], [N, 2]
            w = w / w.sum(dim=-1, keepdim=True)                          # bobot 2 expert, jumlah = 1
            out = torch.zeros_like(xf)
            for e, expert in enumerate(self.experts):                    # loop sederhana, bukan kernel yang efisien
                tok, slot = torch.where(idx == e)                        # token yang memilih expert e (dan di slot ke berapa)
                if tok.numel() == 0:
                    continue
                y = expert(xf[tok])                                      # expert hanya menghitung token itu
                out.index_add_(0, tok, (y * w[tok, slot, None]).to(out.dtype))
            # load-balancing loss: f dari hitungan (tanpa gradient), P dari peluang router (dengan gradient)
            counts = torch.bincount(idx.flatten(), minlength=self.n_expert)
            f = counts.float() / idx.numel()                             # [4], jumlah = 1
            P = probs.mean(dim=0)                                        # [4], jumlah = 1
            self.aux_loss = self.n_expert * (f * P).sum()
            self.last_counts = counts.detach()
            return out.view(B, T, C)

    # ── 1. Parameter: SwiGLU dense h=1024 vs MoE 4 × 512 top-2 ──
    m_dense = GPT(GPTConfig(ffn_type="swiglu", ffn_hidden=1024))
    m_moe = GPT(GPTConfig(ffn_type="moe"))
    moe0 = m_moe.h[0].mlp
    print(f"{'model':22} | parameter total | parameter aktif | FFN total/layer | FFN aktif/layer")
    print(f"{'SwiGLU dense h=1024':22} | {count_params(m_dense):15,} | {count_active(m_dense):15,} |"
          f" {count_params(m_dense.h[0].mlp):15,} | {count_params(m_dense.h[0].mlp):15,}")
    per_exp = count_params(moe0.experts[0])
    print(f"{'MoE 4 × 512, top-2':22} | {count_params(m_moe):15,} | {count_active(m_moe):15,} |"
          f" {count_params(moe0):15,} | {2 * per_exp + count_params(moe0.router):15,}")
    print(f"satu expert: {per_exp:,} | router: {count_params(moe0.router):,}")
    del m_dense, m_moe

    # ── 2. Routing 4 token dengan weight acak (belum di-train) ──
    set_seed(0)
    moe = MoE(GPTConfig(ffn_type="moe")).to(device)
    nn.init.normal_(moe.router.weight, std=0.05)                     # router acak, skor sekitar ±1 agar peluangnya bervariasi
    x = torch.randn(1, 4, 384, device=device)
    with torch.no_grad():
        out = moe(x)
        probs = F.softmax(moe.router(x[0]).float(), dim=-1)
        w, idx = probs.topk(2, dim=-1); w = w / w.sum(dim=-1, keepdim=True)
    print("\ntoken | peluang router e0..e3        | dipilih | bobot")
    for t in range(4):
        print(f"{t:5} | {'  '.join(f'{p:.3f}' for p in probs[t].tolist())} | e{idx[t, 0].item()}, e{idx[t, 1].item()}  |"
              f" {w[t, 0]:.3f}, {w[t, 1]:.3f}")

    # ── 3. Cek: output token 0 = w0 × expert_a(x0) + w1 × expert_b(x0) ──
    with torch.no_grad():
        a, b = idx[0].tolist()
        manual = w[0, 0] * moe.experts[a](x[0, :1]) + w[0, 1] * moe.experts[b](x[0, :1])
    print(f"cek token 0: beda maks MoE vs manual = {(out[0, :1] - manual).abs().max().item():.1e}")
    print(f"aux loss 4 token ini: {moe.aux_loss.item():.3f} | penugasan per expert: {moe.last_counts.tolist()}")

    # ── 4. aux = N × Σ f_i × P_i untuk 3 keadaan contoh (Rumus) ──
    for ket, f in [("rata", [0.25] * 4), ("2 expert saja", [0.5, 0.5, 0, 0]), ("1 expert saja (top-1)", [1, 0, 0, 0])]:
        f = torch.tensor(f)
        print(f"aux kalau {ket:22}: 4 × Σ f × P = {4 * (f * f).sum().item():.2f}   (P = f)")
    del moe
    ```

??? example "Code for step 5: training the MoE with the aux loss"

    ```python
    # ── Training MoE: 4 expert SwiGLU × 512, top-2, aux_coef 0.01, setting lain sama dengan Langkah 4 ──
    m, riw, hasil = train_model(GPTConfig(ffn_type="moe", aux_coef=0.01), nama="moe")
    log_result(hasil)
    torch.save({"cfg": m.cfg.__dict__, "state": m.state_dict()}, "ckpt/modul5_moe.pt")
    hasil_semua["moe"], riwayat_semua["moe"] = hasil, riw
    model_moe = m                                                        # disimpan untuk 5c
    print("tersimpan: ckpt/modul5_moe.pt")
    print(f"\nval loss: SwiGLU dense {hasil_semua['swiglu']['val_loss']:.4f} | MoE {hasil['val_loss']:.4f}"
          f" ({hasil['val_loss'] - hasil_semua['swiglu']['val_loss']:+.4f})")
    ```

??? example "Code for step 5: token split across experts"

    ```python
    # ── expert_usage: bagian penugasan (jumlah per layer = 1) dan aux loss per layer, pada 20 batch val yang tetap ──
    #   bagian[l, e] : penugasan ke expert e di layer l / semua penugasan di layer l (rata = 0,25, maks 0,50 untuk top-2)
    @torch.no_grad()
    def expert_usage(model, n_batch=20):
        model.eval()
        L, E = model.cfg.n_layer, model.cfg.n_expert
        jumlah = torch.zeros(L, E, device=device)
        aux = torch.zeros(L)
        for b in range(n_batch):
            mulai = torch.arange(b * BATCH_SIZE, (b + 1) * BATCH_SIZE) * BLOCK_SIZE
            xv = torch.stack([torch.from_numpy(val_data[i:i + BLOCK_SIZE].astype(np.int64)) for i in mulai]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                model(xv)
            jumlah += torch.stack([blk.mlp.last_counts for blk in model.h]).float()
            aux += torch.tensor([blk.mlp.aux_loss.item() for blk in model.h])
        model.train()
        return (jumlah / jumlah.sum(dim=1, keepdim=True)).cpu().numpy(), (aux / n_batch).numpy()

    def print_usage(nama, bagian, aux):
        print(f"{nama}: bagian penugasan per expert (rata = 25%, maks top-2 = 50%)")
        print("layer |  e0    e1    e2    e3  | terbesar | terkecil | aux")
        for l in range(bagian.shape[0]):
            print(f"{l:5} | " + " ".join(f"{v:5.1%}" for v in bagian[l]) +
                  f" | {bagian[l].max():8.1%} | {bagian[l].min():8.1%} | {aux[l]:.3f}")
            log_result({"nama": nama, "layer": l, **{f"e{e}": round(float(v), 4) for e, v in enumerate(bagian[l])},
                        "aux": round(float(aux[l]), 4)}, path="results/modul5_experts.csv")

    usage_moe = expert_usage(model_moe)
    print_usage("moe", *usage_moe)
    ```

**Check of the `MoE` class (Measured and Formula):**

| Model | Total parameters | Active parameters | FFN total per layer | FFN active per layer |
|---|---|---|---|---|
| Dense SwiGLU, h = 1,024 | 12,158,208 | 12,158,208 | 1,179,648 | 1,179,648 |
| MoE 4 × 512, top-2 | 19,245,312 | 12,167,424 | 2,360,832 | 1,181,184 |

The only difference in active parameters between the two models is the router: 6 layers × 1,536 = 9,216 (12,167,424 − 12,158,208). On 4 tokens with a random router, the `MoE` output for the first token matches the weighted sum of the two chosen experts computed by hand (difference 6.0 × 10⁻⁸, fp32 rounding). Example token 0: the probabilities of expert 3 and expert 0 are 0.348 and 0.240, summing to 0.588, so the weights are 0.348 / 0.588 = 0.592 and 0.240 / 0.588 = 0.408 (Formula), the same as the class output.

**Training result (Measured):**

| Run | Total parameters | Active parameters | val loss | bpb | Training speed | Peak memory | Duration |
|---|---|---|---|---|---|---|---|
| `swiglu` (Step 4) | 12,158,208 | 12,158,208 | 2.8832 | 1.2548 | 98,759 tok/s | 1,522 MB | 4.1 minutes |
| `moe` | 19,245,312 | 12,167,424 | 2.8271 | 1.2304 | 58,938 tok/s | 1,981 MB | 6.9 minutes |

During training, the aux loss (average of 6 layers, training batch) stayed in the range 1.015–1.095, and the largest expert's share fell from 40–44% in the first 200 steps to 32–34% in the last 1,000 steps.

**Share of assignments per expert, 20 validation batches (Measured):**

| Layer | e0 | e1 | e2 | e3 | Largest | Smallest | aux |
|---|---|---|---|---|---|---|---|
| 0 | 24.2% | 27.4% | 24.8% | 23.7% | 27.4% | 23.7% | 1.000 |
| 1 | 21.6% | 21.7% | 24.4% | 32.3% | 32.3% | 21.6% | 1.035 |
| 2 | 30.2% | 29.7% | 12.0% | 28.1% | 30.2% | 12.0% | 1.090 |
| 3 | 22.0% | 25.0% | 29.0% | 23.9% | 29.0% | 22.0% | 1.026 |
| 4 | 30.4% | 24.5% | 19.6% | 25.5% | 30.4% | 19.6% | 1.054 |
| 5 | 16.8% | 26.5% | 32.9% | 23.8% | 32.9% | 16.8% | 1.102 |

With top-2 and 4 experts, an even split means 25% per expert. The worst case is 50%: if every token picks the same two experts, those two get 50% each and the other two get 0%.

**How to read the result:**

- **MoE beats dense SwiGLU at the same active parameters.** The difference of −0.0561 is almost three times the ±0.02 tie threshold. Compute per token is almost the same, but each layer has twice as many FFN parameters to choose from.
- **The numbers in the share table are shares of assignments, not of tokens.** Each token has 2 assignments, so the share of tokens that use an expert is 2 times the number in the table. Expert 2 in layer 2 gets 12.0% of assignments, meaning 24% of tokens use it.
- **Every expert is used in every layer.** The smallest share is 12.0% and the largest 32.9%. The split is not perfectly even (aux 1.000 to 1.102), and that is expected: a coefficient of 0.01 only pushes towards an even split. The router may still send more tokens to the experts that help the language loss more.
- **The cost of MoE in this lab:** speed 0.60 times dense SwiGLU (58,938 / 98,759) and peak memory up 459 MB (1,981 − 1,522). The weights, gradients, and two AdamW states in fp32 for the 7,087,104 extra parameters (6 layers × 1,181,184) take about 108 MB at 16 bytes per parameter. The rest is probably temporary routing tensors kept for the backward pass (Estimate; peak memory was not broken down per tensor). Speed probably drops because of the Python loop and `torch.where` in every layer (Estimate; time per part was not measured separately).

## Step 6: MoE without the load-balancing loss

Step 5 used the aux loss with coefficient 0.01. In this step the coefficient is 0: the aux loss is still computed and printed, but it is left out of the backward pass, so the router picks experts based on the language loss alone. If the loop "an expert that is chosen often gets better and is chosen more often" really happens, the split of assignments will grow more uneven during training.

**Experiment.** Same config as Step 5 except `aux_coef` = 0, also 3,000 steps with seed 42.

??? example "Code for step 6: training the MoE without the aux loss"

    ```python
    # ── Training MoE tanpa load-balancing loss: aux_coef = 0 (aux tetap dihitung untuk dicetak) ──
    STEPS_NOAUX = MAX_STEPS                                              # panjang sama dengan 5b
    m, riw, hasil = train_model(GPTConfig(ffn_type="moe", aux_coef=0.0), nama="moe_noaux", max_steps=STEPS_NOAUX)
    log_result(hasil)
    torch.save({"cfg": m.cfg.__dict__, "state": m.state_dict()}, "ckpt/modul5_moe_noaux.pt")
    hasil_semua["moe_noaux"], riwayat_semua["moe_noaux"] = hasil, riw
    model_noaux = m
    print("tersimpan: ckpt/modul5_moe_noaux.pt")
    print(f"\nval loss: MoE aux 0.01 {hasil_semua['moe']['val_loss']:.4f} | MoE aux 0 {hasil['val_loss']:.4f}"
          f" ({hasil['val_loss'] - hasil_semua['moe']['val_loss']:+.4f})")
    ```

??? example "Code for step 6: token split with and without the aux loss"

    ```python
    # ── 1. Pembagian token model tanpa aux loss ──
    usage_noaux = expert_usage(model_noaux)
    print_usage("moe_noaux", *usage_noaux)
    print(f"\nrata-rata 6 layer, bagian expert terbesar: aux 0.01 → {usage_moe[0].max(axis=1).mean():.1%}"
          f" | aux 0 → {usage_noaux[0].max(axis=1).mean():.1%}")
    print(f"rata-rata 6 layer, aux loss              : aux 0.01 → {usage_moe[1].mean():.3f} | aux 0 → {usage_noaux[1].mean():.3f}")

    # ── 2. Selama training: bagian expert terbesar (rata-rata 6 layer) dan aux loss ──
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for nama, label in [("moe", "aux_coef 0.01"), ("moe_noaux", "aux_coef 0")]:
        r = riwayat_semua[nama]
        terbesar = [u.max(axis=1).mean() for u in r["usage"]]
        ax[0].plot(r["step"], terbesar, "o-", ms=3, label=label)
        ax[1].plot(r["step"], r["aux"], "o-", ms=3, label=label)
    ax[0].axhline(0.25, color="gray", ls="--", lw=0.8); ax[0].axhline(0.5, color="gray", ls=":", lw=0.8)
    ax[0].set_title("bagian expert terbesar (25% = rata, 50% = maks top-2)"); ax[0].set_ylim(0.2, 0.55)
    ax[1].axhline(1.0, color="gray", ls="--", lw=0.8); ax[1].set_title("aux loss (1,0 = rata)")
    for a in ax:
        a.set_xlabel("step"); a.grid(alpha=0.3); a.legend()
    plt.tight_layout(); plt.show()
    ```

**Result (Measured):**

| Run | `aux_coef` | val loss | bpb | Training speed | Peak memory | Duration |
|---|---|---|---|---|---|---|
| `moe` (Step 5) | 0.01 | 2.8271 | 1.2304 | 58,938 tok/s | 1,981 MB | 6.9 minutes |
| `moe_noaux` | 0 | 2.8424 | 1.2370 | 50,375 tok/s | 2,131 MB | 8.1 minutes |

During `moe_noaux` training, the aux loss rose from 1.021 at step 0 to 1.251 at step 100, then stayed in the range 1.175–1.353 until the end. The largest expert's share was already 48% at step 100 and stayed at 41–48%. For `moe`, the same figure was 32–44%.

Share of assignments for `moe_noaux`, 20 validation batches:

| Layer | e0 | e1 | e2 | e3 | Largest | Smallest | aux |
|---|---|---|---|---|---|---|---|
| 0 | 30.8% | 30.6% | 22.3% | 16.3% | 30.8% | 16.3% | 1.018 |
| 1 | 13.7% | 17.5% | 26.7% | 42.1% | 42.1% | 13.7% | 1.289 |
| 2 | 7.3% | 40.3% | 32.4% | 20.0% | 40.3% | 7.3% | 1.264 |
| 3 | 9.4% | 39.2% | 26.6% | 24.9% | 39.2% | 9.4% | 1.165 |
| 4 | 17.9% | 14.4% | 46.2% | 21.5% | 46.2% | 14.4% | 1.368 |
| 5 | 45.7% | 39.2% | 11.2% | 3.9% | 45.7% | 3.9% | 1.500 |

| Average of 6 layers | `aux_coef` 0.01 | `aux_coef` 0 |
|---|---|---|
| largest expert share | 30.4% | 40.7% |
| aux loss | 1.051 | 1.268 |
| smallest expert across all layers | 12.0% (layer 2) | 3.9% (layer 5) |

**How to read the result:**

- **Without the load-balancing loss, the token split is much more uneven, but it does not collapse completely.** In layer 5, experts 0 and 1 receive 84.9% of assignments (45.7% + 39.2%), and expert 3 only 3.9%, meaning only 7.8% of tokens use it. This layer is already close to the top-2 worst case (aux 2.0). Layer 0 stays fairly even (aux 1.018).
- **The imbalance appears very early.** At step 100 the largest expert's share is already 48% and never returns to even. This fits the loop described in Step 5.
- **Quality is a tie.** The val loss difference is +0.0153 (2.8424 and 2.8271), below the ±0.02 threshold, with one seed. Both stay well ahead of dense SwiGLU (2.8832). Our guess is that with more experts or longer training, barely used experts would increasingly act as wasted parameters (Estimate).
- **Large models still need load balancing.** In a large MoE, experts are spread over several GPUs, and each expert has a token capacity per batch (capacity factor). When tokens pile up, the GPU holding a popular expert becomes a queue, other GPUs sit idle, and tokens above capacity are dropped (Literature: Switch Transformer). The lab implementation has no capacity and runs on one GPU, so this problem does not show up here.
- **Speed and memory of `moe_noaux` are worse** (50,375 and 58,938 tok/s; 2,131 and 1,981 MB), even though the total compute is the same. We have not checked the cause. Our guess is that the very different tensor sizes per expert across layers and steps make the PyTorch memory allocator keep more blocks of various sizes. This run also ran last, so GPU temperature may play a part (Estimate, not measured).

## Step 7: comparing the five runs

All runs ran in the same notebook session, with the same seed, data, learning rate, and number of steps, so speed and peak memory can be compared directly.

??? example "Code for step 7: final table of the five runs"

    ```python
    # ── Tabel akhir: 5 run, sesi yang sama ──
    dasar = hasil_semua["gelu"]
    print("run       | FFN                       | param total | param aktif | val_loss | vs gelu | bpb    | tok/s   | peak MB | menit")
    ket = {"gelu": "GELU h=1536", "relu": "ReLU h=1536", "swiglu": "SwiGLU h=1024",
           "moe": "MoE 4×512 top-2, aux 0.01", "moe_noaux": "MoE 4×512 top-2, aux 0"}
    for nama in ["gelu", "relu", "swiglu", "moe", "moe_noaux"]:
        h = hasil_semua[nama]
        print(f"{nama:9} | {ket[nama]:25} | {h['params_total']:11,} | {h['params_active']:11,} | {h['val_loss']:8.4f} |"
              f" {h['val_loss'] - dasar['val_loss']:+7.4f} | {h['bpb']:.4f} | {h['tok_per_s']:7,} | {h['peak_mb']:7} | {h['menit']:5}")
    print(f"\nspeed MoE / SwiGLU dense: {hasil_semua['moe']['tok_per_s'] / hasil_semua['swiglu']['tok_per_s']:.2f}×"
          f" | peak memory MoE − SwiGLU dense: {hasil_semua['moe']['peak_mb'] - hasil_semua['swiglu']['peak_mb']:+} MB")
    ```

**Result (Measured):**

| Run | FFN | Total parameters | Active parameters | val loss | Difference from `gelu` | bpb | Training speed | Peak memory | Duration |
|---|---|---|---|---|---|---|---|---|---|
| `gelu` | GELU, h = 1,536 | 12,158,208 | 12,158,208 | 2.9034 | 0 | 1.2636 | 104,802 tok/s | 1,394 MB | 3.9 minutes |
| `relu` | ReLU, h = 1,536 | 12,158,208 | 12,158,208 | 2.8966 | −0.0068 | 1.2606 | 102,590 tok/s | 1,255 MB | 4.0 minutes |
| `swiglu` | SwiGLU, h = 1,024 | 12,158,208 | 12,158,208 | 2.8832 | −0.0202 | 1.2548 | 98,759 tok/s | 1,522 MB | 4.1 minutes |
| `moe` | MoE 4 × 512, top-2, aux 0.01 | 19,245,312 | 12,167,424 | 2.8271 | −0.0763 | 1.2304 | 58,938 tok/s | 1,981 MB | 6.9 minutes |
| `moe_noaux` | MoE 4 × 512, top-2, aux 0 | 19,245,312 | 12,167,424 | 2.8424 | −0.0610 | 1.2370 | 50,375 tok/s | 2,131 MB | 8.1 minutes |

![Val loss per FFN type, 3,000 steps](../assets/charts/modul5_val.svg)

![Training speed per FFN type](../assets/charts/modul5_speed.svg)

| Question | Answer in this lab | How sure |
|---|---|---|
| GELU or ReLU? | tie (−0.0068) | one seed; the gap is far below ±0.02 |
| SwiGLU or GELU? | SwiGLU slightly better (−0.0202), mostly early in training | right at the tie threshold; needs 2–3 seeds; same direction as the Literature |
| MoE or dense, at the same active parameters? | MoE better (−0.0561 against dense SwiGLU) | almost three times the tie threshold, one seed |
| Is the load-balancing loss needed? | without the aux loss, assignments are much more uneven (largest expert on average 40.7% and 30.4%), but val loss ties (+0.0153) | one seed |

**How to read the result:**

- **MoE trades memory for quality.** Compute per token stays the same, but all experts must be stored in GPU memory, both during training and when the model is used. In this lab the stored parameters grow from 12.2 million to 19.2 million (1.58 times). That is why Mixtral 8x7B needs memory like a model of about 47 billion parameters, even though its compute per token is like a model of about 13 billion parameters (Literature).
- **For a dense FFN, SwiGLU with a hidden width of about 8/3 × d is a safe choice.** In this lab SwiGLU is no worse than GELU, and in the Literature it is better. It costs 5.8% speed and 128 MB of peak memory.
- **If you use MoE, keep load balancing.** In this lab quality ties, but in large models across several GPUs, imbalance lowers speed and causes dropped tokens (Literature).

**Limits:**

| Limit | Effect |
|---|---|
| Small model (12.2 million active parameters), 3,000 steps, 1 seed per variant | differences below ±0.02 count as ties; the SwiGLU result sits right at that line |
| Only 4 experts with top-2 | large MoEs use 8 to hundreds of experts; collapse and the effect of load balancing can be much larger there |
| MoE implemented with a Python loop | MoE speed in this lab is lower than with special kernels; the speed numbers hold only for this implementation |
| No capacity factor, one GPU | dropped tokens and idle GPUs do not appear, so the speed benefit of load balancing is not visible |
| Laptop (RTX 4050, WSL2) | speed depends on temperature and power; speed differences of a few percent can come from GPU conditions |
| Cause of the worse speed and memory of `moe_noaux` | not checked; the explanation in Step 6 is still a guess |

## Summary

1. **The FFN holds the largest share of parameters**: 58.21% of the model's parameters and 66.6% of each layer's parameters. The FFN works per token: changing one token changes the FFN output only at that position.
2. **ReLU cuts negative numbers, GELU and SiLU do not.** At x = −1: ReLU 0, GELU −0.1587, SiLU −0.2689. GELU and SiLU still give a small gradient for negative x.
3. **SwiGLU needs hidden 1,024 (8/3 × 384) to match the GELU FFN in parameters**: 12,158,208 parameters for all three dense models.
4. **At equal parameters, SwiGLU 2.8832, ReLU 2.8966, GELU 2.9034.** SwiGLU leads by −0.0202, right at the ±0.02 tie threshold; ReLU and GELU tie. SwiGLU is 5.8% slower and uses 128 MB more.
5. **MoE 4 × 512 top-2 gives 2.8271**, 0.0561 better than dense SwiGLU at the same active parameters. The cost is 19.2 million total parameters, speed 0.60 times, and peak memory +459 MB with the simple loop implementation.
6. **Without the load-balancing loss, the largest expert averages 40.7% (with the aux loss 30.4%)**, and one expert in layer 5 gets only 3.9% of assignments. Val loss 2.8424, a tie with the MoE that has the aux loss.

The next module, [Module 6](modul6.md), covers the training recipe: compute cost, precision, learning rate, schedule, and model size.

## Exercises

**1.** A model with d = 512 uses a GELU FFN with hidden 4d, without bias. How many attention parameters (Q, K, V, and output) and FFN parameters are there per layer? What percentage is the FFN, not counting LayerNorm?

<details markdown="1"><summary>Answer</summary>

Attention: 4 × 512 × 512 = 1,048,576. FFN: 2 × 512 × 2,048 = 2,097,152. FFN share: 2,097,152 / (1,048,576 + 2,097,152) = 2/3 = 66.7%. This ratio is always 2 : 1 for a classic FFN with hidden 4d, whatever d is.

</details>

**2.** For d = 512, what SwiGLU hidden width matches the parameter count of a GELU FFN with hidden 4d? What do you get after rounding up to a multiple of 256 as Llama does, and how many FFN parameters does it have then?

<details markdown="1"><summary>Answer</summary>

3 × 512 × h = 2 × 512 × 2,048, so h = 2/3 × 2,048 = 1,365.3. Rounded to a multiple of 256 it becomes 1,536. The FFN then has 3 × 512 × 1,536 = 2,359,296 parameters, about 12.5% more than 2,097,152. Llama accepts this extra for matrix sizes that suit the GPU.

</details>

**3.** An MoE layer has 8 SwiGLU experts with d = 512 and hidden 1,024 per expert, top-2, and a router without bias. Compute the total parameters and the active parameters per token for that layer.

<details markdown="1"><summary>Answer</summary>

One expert: 3 × 512 × 1,024 = 1,572,864. Router: 512 × 8 = 4,096. Total: 8 × 1,572,864 + 4,096 = 12,587,008. Active per token: 2 × 1,572,864 + 4,096 = 3,149,824.

</details>

**4.** In one batch, an MoE layer with 4 experts gives f = [0.40; 0.30; 0.20; 0.10] and P = [0.35; 0.30; 0.20; 0.15]. Compute its aux loss. Is it larger or smaller than the even case?

<details markdown="1"><summary>Answer</summary>

4 × (0.40 × 0.35 + 0.30 × 0.30 + 0.20 × 0.20 + 0.10 × 0.15) = 4 × (0.14 + 0.09 + 0.04 + 0.015) = 4 × 0.285 = 1.14. Larger than 1.0 (even), so the aux loss pushes the router to lower the probability of expert 0.

</details>

**5.** The MoE in Step 5 has almost the same active parameters as dense SwiGLU. Give two reasons why its speed in this lab is still lower.

<details markdown="1"><summary>Answer</summary>

First, the lab implementation uses a Python loop over 4 experts in every layer; each expert runs its own kernel on a smaller matrix, and `torch.where` makes the CPU wait for the GPU. Second, there is extra work that a dense model does not have: the router, softmax, `topk`, gathering tokens per expert, and adding the results back to the original token positions. Production implementations cut most of this cost with special kernels, but do not remove all of it.

</details>

## Further reading

The books and articles at the top of the table explain this module's topic in plain language. The papers below them are the original sources of the techniques.

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Chapter 4, *Implementing a GPT model from scratch to generate text*: the feed forward network section with the GELU activation | builds a GELU FFN in PyTorch step by step, the same as the default FFN in this module |
| Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Chapter 3, *Looking Inside Large Language Models*: the transformer block components, including the feedforward neural network | clear figures of where the FFN sits in the block and how data flows per token |
| Maarten Grootendorst, *A Visual Guide to Mixture of Experts (MoE)*, newsletter, 2024 | the whole article: router, top-k, load balancing, capacity | an easy-to-follow visual explanation of MoE; good to read before Step 5 |
| Hugging Face, *Mixture of Experts Explained*, blog, 2023, [huggingface.co/blog/moe](https://huggingface.co/blog/moe) | the sections on load balancing, Switch Transformer, and fine-tuning MoE | a summary of the history and practical problems of MoE |
| Dan Hendrycks and Kevin Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016, [arXiv:1606.08415](https://arxiv.org/abs/1606.08415) | the definition of GELU | the original source of GELU |
| Prajit Ramachandran, Barret Zoph, and Quoc V. Le, *Searching for Activation Functions*, 2017, [arXiv:1710.05941](https://arxiv.org/abs/1710.05941) | the definition of Swish | the source of the name Swish for SiLU |
| Yann Dauphin et al., *Language Modeling with Gated Convolutional Networks*, 2016, [arXiv:1612.08083](https://arxiv.org/abs/1612.08083) | the definition of the gated linear unit | the original source of GLU |
| Noam Shazeer, *GLU Variants Improve Transformer*, 2020, [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) | the comparison table of ReLU, GELU, Swish, GEGLU, and SwiGLU with hidden 2/3 | the original source of SwiGLU and of the parameter matching in Step 3; a short paper |
| Hugo Touvron et al., *LLaMA: Open and Efficient Foundation Language Models*, 2023, [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) | the architecture section: SwiGLU with dimension 2/3 × 4d | an open model that made SwiGLU popular |
| Mor Geva et al., *Transformer Feed-Forward Layers Are Key-Value Memories*, 2021, [arXiv:2012.14913](https://arxiv.org/abs/2012.14913) | analysis of what FFN weights store | the source of the claim that the FFN stores patterns and knowledge (Step 1) |
| Noam Shazeer et al., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, 2017, [arXiv:1701.06538](https://arxiv.org/abs/1701.06538) | the top-k router and the expert balance problem | the early source of MoE for language models |
| William Fedus, Barret Zoph, and Noam Shazeer, *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, 2021, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) | the load-balancing loss formula and its coefficient | the source of the aux loss formula in Step 5 |
| Albert Jiang et al., *Mixtral of Experts*, 2024, [arXiv:2401.04088](https://arxiv.org/abs/2401.04088) | the 8-expert top-2 architecture, total and active parameters, routing analysis | an open MoE with top-2 like this lab, at large scale |
| Damai Dai et al., *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*, 2024, [arXiv:2401.06066](https://arxiv.org/abs/2401.06066) | fine-grained experts and shared experts | the MoE design direction many recent models follow |

## Download

- [Module 5 notebook (.ipynb)](../downloads/modul5.ipynb), without outputs.
- Prerequisites: run [Module 1](modul1.md), [Module 2A](modul2a.md), and [Module 2B](modul2b.md) first. This notebook uses `tokenizer/bpe_idwiki_4000.json`, `data/*.bin`, `data/meta.json`, and `ckpt/modul2_rope.pt`. Step 0 of the notebook loads all tools and checks that the Module 2B checkpoint gives val loss 2.9034.
- Packages: `torch` with CUDA (this lab uses 2.14.0), `numpy`, `pandas`, `matplotlib`, `regex`. The GPU must support bf16 (Ampere generation or newer).
- Time on the RTX 4050 Laptop: 5 training runs, 3.9 + 4.0 + 4.1 + 6.9 + 8.1 = 27.0 minutes (Measured); the whole notebook takes about 28.3 minutes.
- Run the cells from top to bottom. The `MoE` class is only defined in Step 5, and Step 6 uses the results of Step 5. If the kernel restarts, start again from Step 0.
- Results are logged to `results/modul5.csv` and `results/modul5_experts.csv`; checkpoints to `ckpt/modul5_*.pt`.

Author: M Farhan Tandia · Licence CC BY 4.0
