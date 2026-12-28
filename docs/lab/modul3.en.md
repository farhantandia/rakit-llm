# Module 3 · Attention

In [Module 2B](modul2b.md), we replaced the learned position table with RoPE (dropping val loss to 2.9034) and showed how YaRN extends context length. Extending context exposes a new bottleneck: attention memory and compute grow quadratically with sequence length. Module 3 addresses that bottleneck by measuring attention cost directly and testing the techniques modern LLMs use to tame it.

**Attention** is the part of the model that lets every token draw information from earlier tokens. For each pair of tokens, attention computes a relevance **score**, turns those scores into positive weights summing to 1 via **softmax**, and sums the earlier token representations using those weights.

The cost is set by the number of token pairs. With T tokens there are T × T scores. An example for T = 2,048 tokens (Formula):

- one score table holds 2,048 × 2,048 = 4,194,304 numbers;
- the lab model has 6 heads (attention runs 6 times in parallel, each with its own table), and the measurements in this module use a batch of 8 text chunks, so there are 8 × 6 = 48 tables;
- in bf16 format (2 bytes per number), the total is 4,194,304 × 48 × 2 bytes = 402,653,184 bytes = 384 MB, for a single layer.

If the context length (the number of tokens processed at once) is doubled to 4,096, the table becomes 4 times larger: 1,536 MB. Growth in proportion to the square of T is written **O(T²)**. On a 6 GB laptop GPU, this cost quickly becomes the limit.

The attention optimization techniques tested in Module 3 fall into two groups:

| Kind | The question | Affects | In this module |
|---|---|---|---|
| Implementation | *how* attention is computed | speed and memory; the result stays the same | FlashAttention, KV cache |
| Mechanism | *what* is computed | model quality, and memory too | MHA, GQA, MQA, sliding window, QK-norm |

All experiments use the same lab model as Module 2B: a small GPT with 12,158,208 parameters (about 12.2 million), 6 layers, 6 heads, RoPE positions, a context length of 256 tokens, trained for 3,000 steps on Indonesian Wikipedia. The Module 2B result for this model, val loss 2.9034, is the baseline throughout the module. All Measured numbers come from a laptop with an NVIDIA RTX 4050 Laptop GPU (6 GB).

## Goals

After this module we can:

1. Compute the size of the attention score table for T tokens, and explain from measured numbers why manual attention runs out of memory at long context lengths.
2. Explain the three FlashAttention tricks (tiling, online softmax, recompute) and prove with our own code that the result equals ordinary attention.
3. Explain why a KV cache speeds up generation, and compute the KV cache size of a model from its config.
4. Compare MHA, GQA, and MQA by KV cache size, parameter count, and val loss.
5. Explain sliding window and the hybrid layout (local layers and global layers), with their gains and losses.
6. Explain QK-norm, and show with a stress test how QK-norm keeps training going at a high learning rate.

## Why it matters

| Topic | The problem | Real example | Covered in |
|---|---|---|---|
| Memory and time at long context lengths | the score table grows ∝ T²; manual attention runs out of memory at T = 8,192 on a 6 GB GPU | PyTorch and vLLM use FlashAttention automatically | Steps 1 and 2 |
| Memory while the model is in use (serving) | every processed token stores its key and value | Qwen3-4B at 32,768 tokens needs a 4.5 GB KV cache per user (Formula from the config) | Step 3 |
| KV cache size | the number of kv heads and the number of tokens seen set the cache size | GQA in Llama 3 and Qwen3; sliding window in Mistral 7B; hybrid local and global in Gemma 3 (Literature) | Steps 4 and 5 |
| Training stability | attention scores can grow without limit at a high learning rate, so the loss stays stuck high | QK-norm in OLMo 2, Qwen3, and Gemma 3 (Literature) | Step 6 |

## Prerequisites

- **Knowledge:** [Module 0](modul0.md) (the measuring tools `bench`, `peak_mb`, `set_seed`, `log_result`, and the bf16 format), [Module 2A](modul2a.md) (how attention and training a small GPT work), and [Module 2B](modul2b.md) (RoPE). The supporting theory is in [Transformer foundations](../teori/fondasi.md). All terms are explained in the Glossary.
- **Files from earlier modules:** `tokenizer/bpe_idwiki_4000.json` (Module 1), `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Module 2A), and `ckpt/modul2_rope.pt` (Module 2B).
- **Hardware:** an NVIDIA GPU that supports bf16 and the FlashAttention kernel, that is Ampere (RTX 30xx, A100) or newer.
- **Time:** 9 training runs, about 27 minutes on our laptop, plus about one minute of benchmarks. The breakdown is in the Download section.

Step 0 of the notebook reloads the code from Module 0 through Module 2B and checks that the checkpoint `ckpt/modul2_rope.pt` gives val loss 2.9034 and bpb 1.2636, exactly as in Module 2B (Measured). So every difference in the later steps comes from the attention change being tested.

??? example "Setup code 1: measuring tools, tokenizer, and data"

    ```python
    # ═══ Setup 1: alat measure (dari Modul 0) ═══
    import sys, os, time, json, math, random, csv, datetime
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

    # semua hasil Modul 3 dicatat di sini
    LOG = "results/modul3.csv"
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


??? example "Setup code 2: GPT model with RoPE"

    ```python
    # ═══ Setup 3: RoPE + model GPT (dari Modul 2B, langsung memakai RoPE) ═══
    # Sama dengan model RoPE di Modul 2B. Inti attention ada di 1 fungsi: attention_core().
    # Di langkah-langkah berikutnya, kita cukup nulis ulang fungsi/kelas attention, sisanya tetap.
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
    #   default: putar q, k memakai RoPE → SDPA causal (PyTorch otomatis memakai flash kalau bisa)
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
        pos: str = "rope"               # Modul 3 selalu RoPE (rekomendasi Modul 2)

    class CausalSelfAttention(nn.Module):
        def __init__(self, n_embd, n_head, block_size, pos="rope"):
            super().__init__()
            self.n_head, self.pos = n_head, pos
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))   # untuk versi manual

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
            x = self.wte(idx)                                             # [B, T, 384]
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


??? example "Setup code 3: training, evaluation, generation, and the Module 2B checkpoint check"

    ```python
    # ═══ Setup 4: training, evaluate, generate (dari Modul 2A langkah 5) ═══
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
        hasil = {"nama": nama, "pos": cfg.pos, "steps": max_steps, "val_loss": round(vl, 4),
                 "bpb": round(bpb, 4), "tok_per_s": round(max_steps * BATCH_SIZE * BLOCK_SIZE / durasi),
                 "peak_mb": round(peak_mb()), "menit": round(durasi / 60, 1), "seed": seed}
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
        """Load checkpoint dari train_model() → model siap dipakai."""
        ck = torch.load(path, map_location=device)
        model = GPT(GPTConfig(**ck["cfg"])).to(device)
        model.load_state_dict(ck["state"])
        return model
    print("alat training siap")

    # ═══ Setup 5: cek apakah checkpoint RoPE dari Modul 2B harus menghasilkan angka yang sama ═══
    model_rope = load_ckpt("ckpt/modul2_rope.pt")
    vl, bpb = evaluate(model_rope)
    print(f"rope (dari ckpt): val_loss {vl:.4f} | bpb {bpb:.4f}   ← Modul 2B: 2.9034 | 1.2636")
    ```


## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 1 | How expensive is manual attention as T grows, and how much does FlashAttention help? | at T = 2,048, manual 112.44 ms and 3,149 MB, flash 6.53 ms and 169 MB; manual OOM at T = 8,192 |
| 2 | How does FlashAttention compute softmax without storing the T × T table? | with blocks and online softmax; our mini version differs from manual by 6.7 × 10⁻¹⁶ in fp64, so it is exact |
| 3 | Why does a KV cache speed up generation, and how much memory does it use? | generation 3.0 times faster (96.3 to 293.1 tok/s) with exactly the same tokens; 9 KB per token for the lab model |
| 4 | If several heads share key and value (GQA, MQA), how much memory is saved and how much quality is lost? | KV cache 3 and 6 times smaller; val loss 2.8961 and 2.8944, a tie with MHA 2.9034 |
| 5 | If every token only sees the last W tokens (sliding window), how much quality is lost? | window 64 in all layers +0.056; hybrid 2.9016, on par with full attention |
| 6 | Does QK-norm keep training stable at a high learning rate? | at lr 0.03, val loss 3.7923 with QK-norm and 5.9127 without; at normal lr 2.8557 |

!!! note "Number labels"
    Every number carries a label: **Measured** (comes out of the notebook), **Formula** (computed, with the arithmetic shown), **Estimate** (a guess or explanation not measured directly), or **Literature** (from a paper or a technical report of another model). They are explained on the [home page](../index.md). All training runs use one seed (42); val loss differences under ±0.02 count as a tie, because a change of seed alone can produce a difference that large (the threshold from Module 2B).

## Glossary

| Term | Meaning | Example in this module |
|---|---|---|
| Token | A piece of text that is the model's unit of input. | "Pembangkit" becomes `'Pemb'`, `'angk'`, `'it'` |
| T (context length) | The number of tokens the model processes at once. | lab model 256 tokens; Step 1 benchmark up to 8,192 |
| Chunk, batch, B | Chunk: a piece of text T tokens long. Batch: a set of chunks processed together; B is their count. | B = 8 in Step 1; B = 32 in training |
| q, k, v (query, key, value) | Three vectors made from every token. q: what this token is looking for. k: the label matched against other tokens' q. v: the content taken when they match. | 64 numbers each per head |
| Head, head_dim | Attention runs several times in parallel; each path is a head. head_dim is the length of q, k, v per head. | 6 heads × head_dim 64 = 384 (`n_embd`) |
| Attention score | How well token i's q matches token j's k: q · k / √head_dim. | divided by √64 = 8 |
| Score table (score matrix) | All scores for one head and one chunk, shaped T × T. For a batch: `[B, h, T, T]`. | T = 1,024: 1,048,576 numbers per table |
| Softmax | Turns one row of scores into positive weights that sum to 1: e^score divided by the sum of all e^score. | |
| One-hot | The state where softmax puts almost all weight on one token. | Step 6 |
| Causal mask | Token i may only see tokens j ≤ i. Forbidden scores are replaced with −∞ so their weight is 0. | `is_causal=True` |
| O(T²), ∝ | O(T²): cost grows with the square of T. The sign ∝ means "proportional to". | score table ∝ T² |
| Forward pass, backward pass | Forward: computes the output and loss. Backward: computes the gradient of the loss with respect to every weight. | the Step 1 benchmark measures both |
| Val loss, bpb | Val loss: loss on the validation data. bpb (bits per byte): val loss / ln 2 / bytes per token, comparable across tokenizers. | 2.9034 and 1.2636 for the RoPE model |
| VRAM, HBM | The GPU's main memory: large but relatively slow compared with on-chip memory. Data-centre GPUs use HBM (High Bandwidth Memory), laptop GPUs use GDDR6. | 6 GB on the RTX 4050 |
| SRAM | Small, very fast memory inside the GPU chip, hundreds of KB per part of the chip. | where FlashAttention blocks are processed |
| Memory-bound, compute-bound | Memory-bound: time goes into reading and writing memory. Compute-bound: time goes into computing. | manual attention and decode tend to be memory-bound |
| Kernel, fused kernel | Kernel: one small program on the GPU. Fused kernel: several operations merged into one kernel so intermediate results are not written to VRAM. | FlashAttention |
| SDPA (scaled dot product attention) | PyTorch's built-in attention function, `F.scaled_dot_product_attention`, with several backends: flash, memory-efficient, and math (the manual way). | `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` forces the flash backend |
| FlashAttention | An attention algorithm (Dao et al., 2022) that computes block by block in SRAM without storing the T × T table in VRAM. | Steps 1 and 2 |
| Tiling | Cutting q, k, v into small blocks and processing one block at a time. | 64-token blocks in `flash_mini` |
| Online softmax | Computing softmax piece by piece with three running values: running max m, sum l, and accumulator acc. | Step 2 |
| Correction factor | e^(m_old − m_new): the multiplier that adjusts the old l and acc when the running max rises. | Step 2 |
| Recompute | Recomputing scores during the backward pass instead of storing them. | the third FlashAttention trick |
| Causal skip | Skipping blocks that lie entirely in the future. | 136 of 256 blocks computed |
| Exact, rounding, eps | Exact: mathematically the same result; any difference is rounding (caused by the limited number of digits). eps: a measure of a number format's precision. | eps fp32 1.2 × 10⁻⁷; eps fp64 2.2 × 10⁻¹⁶ |
| fp32, fp64, bf16 | Number formats of 32 bits (about 7 digits), 64 bits (about 16 digits), and bfloat16 (16 bits, about 3 digits). | Module 0 |
| Peak memory, OOM | Peak memory: the highest GPU memory use. OOM (out of memory): the error when requested memory exceeds what is available. | manual OOM at T = 8,192 |
| Sysmem fallback, WSL2, PCIe | A feature of the NVIDIA driver on Windows that parks data in system RAM when VRAM is full. WSL2: the Linux layer inside Windows. PCIe: the data link between the GPU and the rest of the computer, much slower than VRAM. | manual at T = 4,096 |
| Generate, greedy, logits | Generate: producing text token by token. Logits: the model's raw score for every token in the vocabulary. Greedy: always picks the highest logit. | Step 3 |
| Prefill, decode | Prefill: processing the whole prompt at once. Decode: producing new tokens one at a time. | |
| KV cache | Storage for the k and v of every processed token, in every layer. | 9 KB per token for the lab model |
| Serving, vLLM, PagedAttention | Serving: running a model to answer users. vLLM: LLM serving software. PagedAttention: the vLLM technique that stores the KV cache in fixed blocks. | |
| MHA, GQA, MQA | Multi-head attention: every q head has its own k, v. Grouped-query attention: a group of q heads shares one k, v. Multi-query attention: all q heads share one k, v. | 6, 2, and 1 kv heads |
| `n_kv_head`, `enable_gqa` | `n_kv_head`: the number of k, v heads. `enable_gqa=True`: SDPA uses one k, v for several q heads without copying them. | Step 4 |
| Checkpoint | A file with the config and weights of a trained model. | `ckpt/modul2_rope.pt` |
| Sliding window, W | Every token only sees the last W tokens, including itself. | W = 64 |
| Local layer, global layer, hybrid | A local layer uses a sliding window; a global layer sees all earlier tokens; a hybrid model mixes both. | layers 0–4 local, layer 5 global |
| Attention mask | A table of allowed and forbidden positions passed to SDPA. A hand-made mask stops PyTorch from using the flash backend. | `window_mask` |
| Linear attention | An attention variant that stores a fixed-size summary, so its memory does not grow with T. | some layers of Qwen3.5-4B |
| QK-norm, RMSNorm, gamma | QK-norm: normalizing q and k of every head before the score is computed. RMSNorm divides a vector by the root of the mean of its squared elements and multiplies by gamma, a trained weight (initially 1). | `nn.RMSNorm(64)` |
| Max score | The largest absolute attention score in one layer. | 44,160.6 without QK-norm at lr 0.03 |
| Learning rate (lr), warmup, cosine | Learning rate: how much the weights change every step. Warmup: lr rises slowly from almost 0. Cosine: after warmup, lr falls along a cosine curve. | max lr 1e-3 = 0.001; warmup 200 steps |
| Loss spike, grad_norm, gradient clipping | Loss spike: a sudden jump in the loss. grad_norm: the total length of the gradient vector. Gradient clipping cuts the gradient so its length is at most 1.0. | |
| Stress test | An experiment made deliberately hard to provoke problems that usually only show up in large models. | lr 10 and 30 times normal |
| tok/s | Tokens per second: training or generation speed. | 293.1 tok/s generation with a KV cache |

## Step 1: the O(T²) cost of attention, manual and FlashAttention

In every head, the score of token i for token j is q_i · k_j / √64. The causal mask replaces the scores for j > i with −∞, softmax turns each row of scores into weights, and the output of token i is the sum of weight × v. The most direct way, used in Module 2A, builds the whole score table at once. For the 6-token text `'Pemb' 'angk' 'it' ' l' 'istr' 'ik'`, the table has 6 × 6 = 36 scores. For a batch the shape is `[B, h, T, T]`, so with B = 8 and h = 6 there are 48 tables of T × T.

The manual way writes that table to VRAM, reads it back for softmax, writes the softmax result, then reads it again to multiply by v. The time goes into moving data. **FlashAttention** computes the same thing without ever writing the T × T table to VRAM; how it does so is covered in Step 2. Step 1 measures the effect.

**Table size from the formula (Formula).** For T = 1,024: 1,024 × 1,024 = 1,048,576 numbers per table; × 48 tables = 50,331,648 numbers; × 2 bytes = 100,663,296 bytes = 96 MB. That is one table for one layer; for the backward pass the manual way stores at least two (the scores and the softmax result).

??? example "Code for step 1: score table size from the formula"

    ```python
    # ── Ukuran score matrix [B, h, T, T] kalau attention dihitung manual ──
    #   B = 8 chunk, h = 6 head, bf16 = 2 byte per angka
    #   ini BARU 1 matrix untuk 1 layer; manual menyimpan ±2 (score + hasil softmax) untuk backward
    B_, H_ = 8, 6
    print("    T | score matrix (bf16) | vs T=256")
    for T in [256, 512, 1024, 2048, 4096, 8192]:
        mb = B_ * H_ * T * T * 2 / 2**20
        print(f"{T:5} | {mb:15,.0f} MB | ×{(T / 256) ** 2:5.0f}")
    ```


| T | Size of one score table (bf16) | Compared with T = 256 |
|---|---|---|
| 256 | 6 MB | 1× |
| 512 | 24 MB | 4× |
| 1,024 | 96 MB | 16× |
| 2,048 | 384 MB | 64× |
| 4,096 | 1,536 MB | 256× |
| 8,192 | 6,144 MB | 1,024× |

A T that is 32 times longer (256 to 8,192) makes the table 1,024 times larger (32² = 1,024). At T = 8,192, one table for one layer is already 6 GB, the whole VRAM of this laptop.

**Experiment.** Two functions with the same input and output are compared: `attn_manual` (the Module 2A way, softmax in fp32) and `attn_flash` (SDPA forced to use the flash backend; if flash cannot be used, PyTorch raises an error). q, k, v are random with shape `[8, 6, T, 64]` in bf16, so that only the cost of attention is measured. Forward + backward time is measured with `bench`, and extra memory is peak memory minus the memory before the start.

??? example "Code for step 1: manual and FlashAttention benchmark"

    ```python
    from torch.nn.attention import sdpa_kernel, SDPBackend

    # ── 2 cara hitung attention causal, input/output sama: q, k, v [B, h, T, 64] → [B, h, T, 64] ──
    #   attn_manual : cara Modul 2A langkah 3c: membuat score matrix T×T utuh, mask, softmax (fp32), × v
    #   attn_flash  : SDPA dipaksa memakai kernel FlashAttention (error kalau GPU/dtype tidak mendukung)
    def attn_manual(q, k, v):
        T = q.shape[-2]
        s = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])                 # [B, h, T, T]
        causal = torch.ones(T, T, device=q.device, dtype=torch.bool).tril()
        s = s.masked_fill(~causal, float("-inf"))
        return F.softmax(s.float(), dim=-1).to(q.dtype) @ v

    def attn_flash(q, k, v):
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # ── measure(fn, T): waktu forward+backward (ms) dan memori tambahan puncak (MB) ──
    #   forward + backward, karena itu yang terjadi waktu training
    #   kalau VRAM habis → (None, None), lalu memori dibersihkan
    def measure(fn, T, B=8, H=6, hd=64):
        q = k = v = None
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        awal = mem_mb()
        try:
            q, k, v = (torch.randn(B, H, T, hd, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(3))
            def one_step():
                fn(q, k, v).sum().backward()
            t = bench(one_step, warmup=2, iters=5)
            return t * 1000, peak_mb() - awal
        except torch.cuda.OutOfMemoryError:
            return None, None
        finally:
            del q, k, v
            torch.cuda.empty_cache()

    # ── jalankan untuk T = 256 … 8192 ──
    #   hasil_t1[(nama, T)] = (ms, MB)
    hasil_t1 = {}
    print("    T |  manual ms | manual MB |  flash ms |  flash MB")
    for T in [256, 512, 1024, 2048, 4096, 8192]:
        for nama, fn in [("manual", attn_manual), ("flash", attn_flash)]:
            hasil_t1[(nama, T)] = measure(fn, T)
        fmt = lambda x, f: f"{x:{f}}" if x is not None else "       OOM"
        (tm, mm), (tf, mf) = hasil_t1[("manual", T)], hasil_t1[("flash", T)]
        print(f"{T:5} | {fmt(tm, '10.2f')} | {fmt(mm, '9.0f')} | {fmt(tf, '9.2f')} | {fmt(mf, '9.0f')}")
        log_result({"T": T, "manual_ms": tm, "manual_mb": mm, "flash_ms": tf, "flash_mb": mf}, path="results/modul3_biaya.csv")

    # ── grafik log-log: kalau garisnya miring 2 → ∝ T² ──
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for nama in ["manual", "flash"]:
        titik = [(T, hasil_t1[(nama, T)]) for T in [256, 512, 1024, 2048, 4096, 8192] if hasil_t1[(nama, T)][0] is not None]
        ax[0].plot([t for t, _ in titik], [r[0] for _, r in titik], "o-", label=nama)
        ax[1].plot([t for t, _ in titik], [r[1] for _, r in titik], "o-", label=nama)
    for a, judul in zip(ax, ["waktu fwd+bwd (ms)", "memori tambahan (MB)"]):
        a.set_xscale("log", base=2); a.set_yscale("log"); a.set_xlabel("T"); a.set_title(judul); a.grid(alpha=0.3); a.legend()
    plt.tight_layout(); plt.show()
    ```


**Result (Measured):**

| T | Manual: time | Manual: extra memory | Flash: time | Flash: extra memory |
|---|---|---|---|---|
| 256 | 2.07 ms | 66 MB | 0.71 ms | 22 MB |
| 512 | 9.23 ms | 211 MB | 1.14 ms | 43 MB |
| 1,024 | 28.24 ms | 805 MB | 1.90 ms | 84 MB |
| 2,048 | 112.44 ms | 3,149 MB | 6.53 ms | 169 MB |
| 4,096 | 4,085.59 ms | 12,448 MB | 21.86 ms | 338 MB |
| 8,192 | OOM | OOM | 75.10 ms | 675 MB |

![Attention time: manual and flash](../assets/charts/modul3_biaya_ms.svg)

![Extra attention memory: manual and flash](../assets/charts/modul3_biaya_mb.svg)

At the OOM for T = 8,192, PyTorch reports that it failed to allocate 12,884,901,888 bytes. That is exactly one `[8, 6, 8192, 8192]` table in fp32: 8 × 6 × 8,192 × 8,192 × 4 bytes = 12 GB (Formula), the softmax table computed in fp32.

**How to read the result:**

- Manual memory grows 3.2×, 3.8×, 3.9×, and 4.0× each time T doubles (211 / 66 up to 12,448 / 3,149), close to 4×, so ∝ T². Flash memory grows about 2× (22, 43, 84, 169, 338, 675 MB), so ∝ T. What remains for flash is only q, k, v and their gradients.
- At T = 2,048, flash uses 18.6 times less memory (3,149 / 169) and is 17.2 times faster (112.44 / 6.53).
- Manual memory at T = 2,048 is about 8 times one bf16 table (3,149 MB against 384 MB), because the manual way creates several T × T tables at once: bf16 scores, the mask, fp32 softmax, the bf16 softmax result, and their gradients (Estimate, from the `attn_manual` code).
- Flash time is still ∝ T²: at large T it grows about 3.4× each time T doubles (75.10 / 21.86). FlashAttention still computes every score; it only avoids storing them.
- At T = 4,096, manual takes 4,085.59 ms, 36 times slower than at T = 2,048 when it should be about 4 times. It needs 12,448 MB, twice this laptop's VRAM. The warning "Running out of VRAM is not always an error" explains why.

!!! warning "Running out of VRAM is not always an error"
    How can 12 GB run on a 6 GB GPU? Our guess (Estimate): this lab runs in WSL2, which uses the NVIDIA driver on Windows. That driver has a *CUDA Sysmem Fallback* feature: when VRAM is full, part of the data is parked in system RAM (Task Manager calls it *shared GPU memory*). The program does not fail, but data travels back and forth over PCIe and the time shoots up. At T = 8,192, a single 12 GB request goes past that limit too, and only then does OOM appear.

    During training, this shows up as training that quietly becomes very slow. The feature can be turned off in the NVIDIA Control Panel, under Manage 3D Settings, by setting *CUDA - Sysmem Fallback Policy* to *Prefer No Sysmem Fallback*, so that the program fails with OOM right away. On a Linux server without Windows the feature does not exist: exceeding VRAM means OOM.

??? example "Code for step 1: check that manual and flash agree"

    ```python
    # ── Cek: hasil manual vs flash sama? (T = 1024) ──
    #   referensi: manual dalam fp32 (paling akurat)
    #   bf16 hanya ±3 digit presisi, jadi selisih ±1e-2 itu wajar: yang penting keduanya sama dekatnya ke fp32
    set_seed(0)
    q, k, v = (torch.randn(2, 6, 1024, 64, device=device, dtype=torch.bfloat16) for _ in range(3))
    with torch.no_grad():
        ref = attn_manual(q.float(), k.float(), v.float())
        y_m = attn_manual(q, k, v).float()
        y_f = attn_flash(q, k, v).float()
    print(f"manual bf16 vs fp32 : beda maks {(y_m - ref).abs().max():.1e}")
    print(f"flash  bf16 vs fp32 : beda maks {(y_f - ref).abs().max():.1e}")
    print(f"manual vs flash     : beda maks {(y_m - y_f).abs().max():.1e}")
    del q, k, v, ref, y_m, y_f; torch.cuda.empty_cache()
    ```


**Exactness check (Measured).** With random q, k, v of shape `[2, 6, 1024, 64]`, the largest difference from manual fp32 is 1.2 × 10⁻² for manual bf16 and 7.7 × 10⁻³ for flash bf16; manual bf16 and flash bf16 differ by 1.6 × 10⁻².

**How to read the result:** bf16 keeps only about 3 digits, so a difference around 10⁻² is the level of bf16 rounding. Flash is slightly closer to fp32; the usual explanation is that the FlashAttention kernel accumulates in fp32 (Literature, the FlashAttention paper).

## Step 2: a mini FlashAttention

Softmax over one row needs two numbers from the whole row: the largest score (so that e^score does not get too large to store) and the sum of all e^score (the divisor). That is why the manual way waits for the whole T × T table. FlashAttention (Dao et al., 2022) uses three tricks so that the table is never stored whole:

1. **Tiling.** k and v are cut into small blocks, for example 64 tokens. A block this small fits in SRAM. One block is processed, its result is merged, and the block is thrown away.
2. **Online softmax.** Softmax is computed piece by piece with three running values: running max m (the largest score so far), l (the sum of e^(score − m) so far), and acc (the sum of e^(score − m) × v so far). The final result is acc / l.
3. **Recompute in the backward pass.** Scores are recomputed from q and k during the backward pass, because recomputing is cheaper than writing and reading a T × T table in VRAM.

**Why online softmax is correct.** If m rises from m_old to m_new along the way, every term e^(s − m_old) already summed only needs to be multiplied by the correction factor e^(m_old − m_new), because e^(s − m_old) × e^(m_old − m_new) = e^(s − m_new). An example with scores 1 and 2 in the first block, then 3 in the second block (Formula):

| Stage | m | Correction factor | l |
|---|---|---|---|
| block 1: scores 1, 2 | 2 | (none yet) | e^(1 − 2) + e^(2 − 2) = 0.368 + 1 = 1.368 |
| block 2: score 3 | 3 | e^(2 − 3) = 0.368 | 1.368 × 0.368 + e^(3 − 3) = 0.503 + 1 = 1.503 |
| directly, without blocks | 3 | | e^(1 − 3) + e^(2 − 3) + e^(3 − 3) = 0.135 + 0.368 + 1 = 1.503 |

Both ways give l = 1.503.

<div class="viz" data-viz="flash"></div>

**Experiment 1: online softmax for one row.** One row of 12 random scores and 12 v vectors of 3 numbers is read in blocks of 4 scores, and `acc / l` is compared with `softmax(skor) @ nilai`.

??? example "Code for step 2: online softmax for one row"

    ```python
    # ── Online softmax untuk SATU baris skor (1 token query vs 12 token key) ──
    #   skor  : [12] skor q·k satu baris
    #   nilai : [12, 3] vektor v untuk 12 token (3 angka agar mudah dilihat)
    #   Cara biasa: softmax 12 skor sekaligus → × nilai.
    #   Cara online: baca 4 skor per blok, simpan hanya 3 hal sambil jalan:
    #     m   : skor terbesar sejauh ini (agar e^skor tidak overflow)
    #     l   : jumlah e^(skor − m) sejauh ini (pembagi softmax)
    #     acc : jumlah e^(skor − m) × v sejauh ini (pembilang)
    #   Tiap kali m naik, hasil lama "disesuaikan" dengan koreksi = e^(m_lama − m_baru).
    set_seed(0)
    skor = torch.randn(12) * 2
    nilai = torch.randn(12, 3)

    ref = F.softmax(skor, dim=0) @ nilai                    # cara biasa

    m = torch.tensor(float("-inf")); l = torch.tensor(0.0); acc = torch.zeros(3)
    for b in range(0, 12, 4):
        s, vb = skor[b:b + 4], nilai[b:b + 4]
        m_baru = torch.maximum(m, s.max())
        koreksi = torch.exp(m - m_baru)                     # blok pertama: e^(−inf) = 0
        p = torch.exp(s - m_baru)
        l = l * koreksi + p.sum()
        acc = acc * koreksi + p @ vb
        m = m_baru
        print(f"blok {b // 4}: max sejauh ini {m:.3f} | koreksi {koreksi:.3f} | jumlah l {l:.3f}")

    online = acc / l
    print("\ncara biasa :", ref.numpy().round(5))
    print("cara online:", online.numpy().round(5))
    print("sama?", torch.allclose(ref, online, atol=1e-6))
    ```


**Result (Measured):**

| Block | m (running max) | Correction factor | l |
|---|---|---|---|
| 0 | 3.082 | 0.000 | 1.169 |
| 1 | 3.082 | 1.000 | 1.525 |
| 2 | 3.082 | 1.000 | 1.636 |

The ordinary way and the online way both give `[0.6585 0.15128 0.81671]`, and `torch.allclose` prints `True`. In block 0 the correction factor is 0 because the initial m is −∞, while the initial l and acc are 0 anyway. In blocks 1 and 2 the factor is 1.000 because the largest score was already found in block 0. A factor below 1 does not appear in this run (see Exercises).

**Experiment 2: `flash_mini`.** The function `flash_mini(q, k, v, blok=64)` applies online softmax to 64 rows at once for one head: the outer loop takes one query block, the inner loop takes the key and value blocks in the past or on the diagonal, the diagonal block gets a partial causal mask, and blocks entirely in the future are skipped. The result is compared with `attn_manual` in fp32.

??? example "Code for step 2: flash_mini"

    ```python
    # ── flash_mini(q, k, v): attention causal per blok, untuk 1 head ──
    #   q, k, v : [T, d].  blok : ukuran blok (64 token)
    #   Loop luar = blok query (cara FA2), loop dalam = blok key/value.
    #   Yang dibuat di memori hanya skor 1 blok [64, 64], bukan [T, T].
    #   Causal: blok key yang seluruhnya di "masa depan" dilewati (tidak dihitung sama sekali);
    #           blok diagonal (j0 == i0) di-mask sebagian.
    def flash_mini(q, k, v, blok=64):
        T, d = q.shape
        out = torch.empty_like(q)
        skala = 1 / math.sqrt(d)
        for i0 in range(0, T, blok):
            qi = q[i0:i0 + blok]                                         # [Bq, d]
            m = torch.full((qi.shape[0],), float("-inf"), device=q.device)
            l = torch.zeros(qi.shape[0], device=q.device)
            acc = torch.zeros_like(qi)
            for j0 in range(0, i0 + 1, blok):                            # j0 > i0 → masa depan, dilewati
                kj, vj = k[j0:j0 + blok], v[j0:j0 + blok]
                s = (qi @ kj.T) * skala                                  # [Bq, Bk]
                if j0 == i0:                                             # blok diagonal
                    iq = torch.arange(qi.shape[0], device=q.device)[:, None]
                    jk = torch.arange(kj.shape[0], device=q.device)[None, :]
                    s = s.masked_fill(jk > iq, float("-inf"))
                m_baru = torch.maximum(m, s.max(dim=1).values)          # online softmax, sama dengan 2a
                koreksi = torch.exp(m - m_baru)
                p = torch.exp(s - m_baru[:, None])
                l = l * koreksi + p.sum(dim=1)
                acc = acc * koreksi[:, None] + p @ vj
                m = m_baru
            out[i0:i0 + blok] = acc / l[:, None]
        return out

    # ── Cek: sama dengan attention biasa? (fp32, 1 head) ──
    set_seed(0)
    for T in [256, 1024]:
        q, k, v = (torch.randn(T, 64, device=device) for _ in range(3))
        beda = (flash_mini(q, k, v) - attn_manual(q, k, v)).abs().max().item()
        print(f"T={T:4}: beda maks flash_mini vs manual = {beda:.1e}")

    # ── Memori: tabel skor terbesar yang pernah dibuat ──
    T = 1024
    print(f"\nmanual    : tabel skor [{T}, {T}] = {T * T:,} angka")
    print(f"flash_mini: tabel skor [64, 64]     = {64 * 64:,} angka  ({T * T // (64 * 64)}× lebih kecil)")

    # ── Causal skip: berapa blok yang benar-benar dihitung ──
    n = T // 64
    print(f"\nblok dihitung: {n * (n + 1) // 2} dari {n * n} ({n * (n + 1) / 2 / n / n:.0%}), sisanya masa depan, dilewati")

    # ── Waktu: versi Python vs kernel asli (1 head, T = 1024) ──
    t_mini = bench(lambda: flash_mini(q, k, v), warmup=1, iters=3)
    qb, kb, vb = (x[None, None].to(torch.bfloat16) for x in (q, k, v))
    t_asli = bench(lambda: attn_flash(qb, kb, vb))
    print(f"\nflash_mini (Python): {t_mini * 1000:7.2f} ms | FlashAttention asli (CUDA): {t_asli * 1000:.3f} ms")
    ```


**Result (Measured):**

| Check | Result |
|---|---|
| largest difference from manual, T = 256 | 4.2 × 10⁻⁷ |
| largest difference from manual, T = 1,024 | 8.3 × 10⁻⁷ |
| largest score table created, manual | `[1024, 1024]` = 1,048,576 numbers |
| largest score table created, `flash_mini` | `[64, 64]` = 4,096 numbers, 256 times smaller |
| blocks computed | 136 of 256 (53%) |
| time, `flash_mini` in Python | 24.94 ms |
| time, real FlashAttention (CUDA kernel) | 0.080 ms |

**How to read the result:**

- The largest table is always 64 × 64, whatever T is, so working memory no longer depends on T.
- For T = 1,024 there are 16 blocks per side, so 16 × 16 = 256 blocks. Only the lower triangle including the diagonal is computed: 16 × 17 / 2 = 136 blocks (Formula). The manual way computes all 256 blocks and then throws half away with the mask. This causal skip is probably one of the reasons flash is faster in Step 1 (Estimate).
- `flash_mini` is about 312 times slower than the real kernel (24.94 / 0.080). Every operation in the Python loop becomes a small GPU kernel, while the real FlashAttention does everything in one fused kernel. `flash_mini` is written to understand the algorithm.

**Experiment 3: why is there still a difference?** fp32 keeps only about 7 digits, so the order of additions affects the result. An example in fp32: (10⁸ + 1) − 10⁸ = 0, while (10⁸ − 10⁸) + 1 = 1. `flash_mini` sums per block and multiplies by correction factors, so its order differs from manual. If the difference is only rounding, repeating the computation in fp64 should bring it down to about 10⁻¹⁶.

??? example "Code for step 2: check with fp64"

    ```python
    # ── Cek dengan float64: kalau beda turun ke ±1e-16, berarti beda tadi hanya pembulatan float32 ──
    #   float32 : ±7 digit  (eps ±1,2e-07)
    #   float64 : ±16 digit (eps ±2,2e-16)
    #   attn_manual_full_precision : sama dengan attn_manual, tapi softmax di dtype input
    #                  (attn_manual selalu softmax di float32, jadi tidak bisa dipakai untuk tes float64)
    def attn_manual_full_precision(q, k, v):
        T = q.shape[-2]
        s = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
        s = s.masked_fill(~torch.ones(T, T, device=q.device, dtype=torch.bool).tril(), float("-inf"))
        return F.softmax(s, dim=-1) @ v

    print("eps float32:", torch.finfo(torch.float32).eps, "| eps float64:", torch.finfo(torch.float64).eps)
    for dt in [torch.float32, torch.float64]:
        set_seed(0)
        q, k, v = (torch.randn(1024, 64, device=device, dtype=dt) for _ in range(3))
        beda = (flash_mini(q, k, v) - attn_manual_full_precision(q, k, v)).abs().max().item()
        print(f"{str(dt):14}: beda maks flash_mini vs manual = {beda:.1e}")
    ```


**Result (Measured):**

| Format | eps | Largest difference | Difference / eps |
|---|---|---|---|
| fp32 | 1.19 × 10⁻⁷ | 5.4 × 10⁻⁷ | about 4.5 |
| fp64 | 2.22 × 10⁻¹⁶ | 6.7 × 10⁻¹⁶ | about 3 |

**How to read the result:** in fp64 the difference drops by about 8.1 × 10⁸ times. In both formats the difference is only a few eps, so the `flash_mini` algorithm is exact. The fp32 difference here (5.4 × 10⁻⁷) differs from the 8.3 × 10⁻⁷ in experiment 2 because the data is regenerated after resetting the seed.

**FlashAttention 1, 2, and 3 (Literature, from each version's paper).** The basic idea is the same; what changes is how the work is split across the GPU.

| | FlashAttention 1 (2022) | FlashAttention 2 (2023) | FlashAttention 3 (2024) |
|---|---|---|---|
| Outer loop | key and value blocks | query blocks, like `flash_mini` | query blocks |
| Parallel over | batch and head | also query blocks, so the GPU stays full even with a small batch | plus data movement that runs at the same time as computation |
| Speed according to the paper | 2–4 times standard attention | about 2 times FlashAttention 1 | 1.5–2 times FlashAttention 2, and supports FP8 |
| GPU | general | general, including Ampere and Ada (RTX 4050) | Hopper only (H100, H200) |

We rarely need to pick a version ourselves: the flash backend in PyTorch SDPA and vLLM uses the best version the GPU supports.

## Step 3: KV cache

During generation the model produces one token, appends it to the input, then predicts the next token. The `generate` function from Module 2A runs a forward pass over the whole text every time a new token is produced. For a 200-token text, k and v are recomputed for 200 tokens, even though 199 of them are exactly the same as when the previous token was produced. They are the same because of the causal mask: old tokens never see new tokens.

A **KV cache** stores the k and v of every processed token, in every layer. A new token only computes its own q, k, v, then attends to all the k and v in the cache:

```text
without cache: [t0 t1 ... t199] -> forward 200 tokens -> t200
               [t0 t1 ... t200] -> forward 201 tokens -> t201     (work keeps growing)
with cache:    [t199] + cache(k, v of tokens 0..198) -> forward 1 token -> t200
               [t200] + cache(k, v of tokens 0..199) -> forward 1 token -> t201   (work almost constant)
```

q is not stored because only the token itself uses it. Generation with a KV cache has two phases: **prefill** processes the whole prompt at once and fills the cache, then **decode** produces new tokens one at a time while reading the whole cache.

Decode tends to be memory-bound. An example with this lab's GPU: bf16 matmul measured 21.2 TFLOPS in [Module 0](modul0.md), and the VRAM bandwidth of the RTX 4050 Laptop is 192 GB/s according to its specification (Literature). For the Tensor Cores not to sit idle, every byte read has to be used for about 110 operations (Estimate, 21.2 TFLOPS / 192 GB/s). When decoding 1 token with batch 1, each bf16 weight (2 bytes) is used for only 2 operations (multiply and add), that is 1 operation per byte (Formula). The GPU spends most of its time waiting for data. The full theory is on the [Attention at inference time](../teori/sistem.md) page.

<div class="viz" data-viz="kvcache"></div>

**Experiment 1: results for old tokens do not change.** The prompt "Pembangkit listrik tenaga uap adalah pembangkit yang" (16 tokens) is run twice in fp32: once on its own, once with one extra token. The largest difference in the logits at positions 0–15 is 1.0 × 10⁻⁵ (Measured). Logits are in the tens, so that difference is only rounding, and the k, v of old tokens are safe to store.

??? example "Code for step 3: logits of old tokens do not change"

    ```python
    # ── Kenapa cache bisa dipakai: hasil token lama TIDAK berubah waktu token baru ditambah ──
    #   Karena causal, token di posisi t hanya melihat 0..t. Jadi menambah token ke-(T+1) tidak mengubah
    #   apa pun di posisi 0..T−1 (termasuk k dan v di semua layer).
    #   Bukti: logits posisi 0..T−1 dari input T token vs T+1 token harus sama.
    prompt_ids = torch.tensor([encode("Pembangkit listrik tenaga uap adalah pembangkit yang")], device=device)
    T0 = prompt_ids.shape[1]
    tambah = torch.tensor([[encode(" menggunakan")[0]]], device=device)
    model_rope.eval()
    with torch.no_grad():                                  # fp32 (tanpa autocast) agar bedanya hanya pembulatan kecil
        logit_T, _ = model_rope(prompt_ids)                                      # [1, T0, 4001]
        logit_T1, _ = model_rope(torch.cat([prompt_ids, tambah], dim=1))         # [1, T0+1, 4001]
    print(f"prompt: {T0} token")
    print(f"beda maks logits posisi 0..{T0 - 1}: {(logit_T - logit_T1[:, :T0]).abs().max().item():.1e}  ← ±0 → hasil lama bisa disimpan")
    ```


**Experiment 2: generation without and with a cache.** `generate_no_cache` repeats the forward pass over the whole text; `generate_with_cache` runs prefill once and then a forward pass over one token for every new token. Both are greedy, so the results can be compared token by token, and both produce 240 new tokens for a total text of 256 tokens. In `forward_cache`, k is stored after the RoPE rotation, because its angle depends only on the token's own position.

??? example "Code for step 3: forward_cache and generation without and with a KV cache"

    ```python
    # ── forward_cache: forward HANYA untuk token baru, memakai k/v lama dari cache ──
    #   idx    : [B, T_baru] token baru (prefill: seluruh prompt; decode: 1 token)
    #   cache  : list per layer berisi (k, v) [B, h, T_lama, 64], atau None kalau belum ada
    #   mulai  : posisi token baru pertama (= panjang cache) → dipakai RoPE
    #   k disimpan SETELAH diputar RoPE: sudutnya hanya tergantung posisinya sendiri, jadi tidak berubah lagi
    @torch.no_grad()
    def forward_cache(model, idx, cache, mulai):
        x = model.wte(idx)
        B, T, C = x.shape
        for li, blk in enumerate(model.h):
            a = blk.attn
            q, k, v = a.c_attn(blk.ln_1(x)).split(C, dim=2)
            q, k, v = (t.view(B, T, a.n_head, C // a.n_head).transpose(1, 2) for t in (q, k, v))
            cos, sin = rope_cos_sin(mulai + T, q.shape[-1], x.device)
            q = apply_rope(q, cos[mulai:], sin[mulai:])
            k = apply_rope(k, cos[mulai:], sin[mulai:])
            if cache[li] is not None:                                     # gabung dengan k/v lama
                k = torch.cat([cache[li][0], k], dim=2)
                v = torch.cat([cache[li][1], v], dim=2)
            cache[li] = (k, v)
            # prefill (cache kosong): causal biasa. decode (1 token): melihat semua, tidak perlu mask
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1))
            x = x + a.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
            x = x + blk.mlp(blk.ln_2(x))
        return model.lm_head(model.ln_f(x)), cache

    # ── 2 cara generate, greedy (selalu ambil token dengan logit tertinggi → hasil pasti sama) ──
    #   tanpa_cache : tiap token baru → forward ULANG seluruh teks (cara generate() di Modul 2)
    #   pakai_cache : prefill prompt sekali, lalu tiap token baru → forward 1 token saja
    #   waktu_per_token : list waktu (detik) tiap token, untuk grafik
    @torch.no_grad()
    def generate_no_cache(model, ids, n_baru):
        waktu = []
        for _ in range(n_baru):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            logits, _ = model(ids)
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            torch.cuda.synchronize(); waktu.append(time.perf_counter() - t0)
            ids = torch.cat([ids, nxt], dim=1)
        return ids, waktu

    @torch.no_grad()
    def generate_with_cache(model, ids, n_baru):
        cache = [None] * len(model.h)
        logits, cache = forward_cache(model, ids, cache, 0)             # prefill
        waktu = []
        for _ in range(n_baru):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            logits, cache = forward_cache(model, nxt, cache, ids.shape[1])
            torch.cuda.synchronize(); waktu.append(time.perf_counter() - t0)
            ids = torch.cat([ids, nxt], dim=1)
        return ids, waktu

    N_BARU = 256 - T0                                                    # sampai total 256 token (panjang training)
    generate_no_cache(model_rope, prompt_ids, 5); generate_with_cache(model_rope, prompt_ids, 5)   # warmup
    ids_a, w_a = generate_no_cache(model_rope, prompt_ids, N_BARU)
    ids_b, w_b = generate_with_cache(model_rope, prompt_ids, N_BARU)

    print(f"generate {N_BARU} token (greedy, fp32):")
    print(f"  tanpa cache: {sum(w_a):6.2f} s | {N_BARU / sum(w_a):7.1f} token/s")
    print(f"  pakai cache: {sum(w_b):6.2f} s | {N_BARU / sum(w_b):7.1f} token/s | {sum(w_a) / sum(w_b):.1f}× lebih cepat")
    print(f"  token hasil sama persis? {torch.equal(ids_a, ids_b)}")
    print("\n" + decode(ids_b[0, :T0 + 40].tolist()))
    ```


??? example "Code for step 3: time per token"

    ```python
    # ── Waktu per token vs posisi: tanpa cache makin lama makin lambat, dengan cache rata ──
    plt.figure(figsize=(7, 3.5))
    pos = range(T0, T0 + N_BARU)
    plt.plot(pos, [w * 1000 for w in w_a], label="tanpa cache")
    plt.plot(pos, [w * 1000 for w in w_b], label="pakai cache")
    plt.xlabel("panjang teks saat token dibuat"); plt.ylabel("ms per token"); plt.grid(alpha=0.3); plt.legend()
    plt.title("generate: waktu tiap token"); plt.show()
    print(f"tanpa cache: token pertama {w_a[0] * 1000:.2f} ms → token terakhir {w_a[-1] * 1000:.2f} ms")
    print(f"pakai cache: token pertama {w_b[0] * 1000:.2f} ms → token terakhir {w_b[-1] * 1000:.2f} ms")
    ```


**Result (Measured):**

| Method | Time for 240 tokens | Speed | First token time | Last token time |
|---|---|---|---|---|
| without KV cache | 2.49 s | 96.3 tok/s | 2.43 ms | 16.02 ms |
| with KV cache | 0.82 s | 293.1 tok/s (3.0 times) | 3.05 ms | 9.28 ms |

The tokens from both methods are exactly the same (`True`). The generated text:

```text
Pembangkit listrik tenaga uap adalah pembangkit yang dilengkapi dengan pembangkit listrik tenaga uap.

Referensi

Tenaga kerja
<|eot|>
Microcladius corricus adalah spesies
```

**How to read the result:**

- The KV cache makes generation 3 times faster with identical results; only repeated work is removed.
- The speed-up is only 3 times because the model is small and the text is short. Our guess is that most of the time goes into kernel launch overhead in every layer, which stays with or without the cache (Estimate).
- Without the cache, time per token rises 6.6 times (16.02 / 2.43). With the cache, time per token also rises (3.05 to 9.28 ms), because the cache grows and `torch.cat` copies the whole cache again for every token. PagedAttention in vLLM avoids this copy by storing the cache in fixed blocks.
- After `<|eot|>`, the model starts a new article with the pattern "X adalah spesies" ("X is a species"), a very common pattern in Indonesian Wikipedia ([Module 1](modul1.md)).

**KV cache size (Formula).** For every token, the KV cache stores k and v (2) in every layer, for every kv head, each head_dim long:

$$\text{bytes per token} = 2 \times \text{layers} \times \text{kv heads} \times \text{head\_dim} \times \text{bytes per number}$$

For the lab model in bf16: 2 × 6 × 6 × 64 × 2 bytes = 9,216 bytes = 9 KB per token. For Qwen3-4B (36 layers, 8 kv heads, head_dim 128): 2 × 36 × 8 × 128 × 2 bytes = 147,456 bytes = 144 KB per token, and for 32,768 tokens 4.5 GB (1 GB = 2³⁰ bytes). The notebook reads these numbers from `config.json` in the local Hugging Face cache, or uses the same fallback numbers if the file is missing. For hybrid models, only `full_attention` layers are counted.

??? example "Code for step 3: KV cache size from the config"

    ```python
    # ── Ukuran KV cache: 2 (k dan v) × layer × kv_head × head_dim × byte × token ──
    #   kv_cache_per_token(...) → byte per 1 token (bf16 = 2 byte)
    #   Qwen dibaca dari config.json di HF cache lokal (kalau ada); kalau tidak ditemukan, memakai angka resmi
    import glob
    def kv_per_token(n_layer, n_kv_head, head_dim, byte=2):
        return 2 * n_layer * n_kv_head * head_dim * byte

    def read_hf_config(pola, cadangan):
        f = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/{pola}/snapshots/*/config.json"))
        if not f:
            return cadangan
        c = json.load(open(f[0])); c = c.get("text_config", c)
        n_full = c["num_hidden_layers"]
        if c.get("layer_types"):                         # model hybrid: hanya layer full_attention yang punya KV cache
            n_full = sum(t == "full_attention" for t in c["layer_types"])
        return n_full, c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]

    model_list = {
        "model lab (kita)":     (6, 6, 6, 64),
        "Qwen3-4B":             read_hf_config("models--Qwen--Qwen3-4B-AWQ", (36, 32, 8, 128)),
        "Qwen3-4B kalau MHA":   None,                    # diisi di bawah: kv_head = jumlah head q
        "Qwen3.5-4B (hybrid)":  read_hf_config("models--QuantTrio--Qwen3.5-4B-AWQ", (8, 16, 4, 256)),
    }
    L, Hq, Hkv, D = model_list["Qwen3-4B"]
    model_list["Qwen3-4B kalau MHA"] = (L, Hq, Hq, D)

    print(f"{'model':22} | layer(KV) | q head | kv head | head_dim | per token | 4.096 tok | 32.768 tok")
    for nama, (L, Hq, Hkv, D) in model_list.items():
        b = kv_per_token(L, Hkv, D)
        print(f"{nama:22} | {L:9} | {Hq:6} | {Hkv:7} | {D:8} | {b / 1024:6.0f} KB | {b * 4096 / 2**30:6.2f} GB | {b * 32768 / 2**30:7.2f} GB")
    ```


| Model | Layers with KV cache | q heads | kv heads | head_dim | Per token | 4,096 tokens | 32,768 tokens |
|---|---|---|---|---|---|---|---|
| lab model | 6 | 6 | 6 | 64 | 9 KB | 0.04 GB | 0.28 GB |
| Qwen3-4B | 36 | 32 | 8 | 128 | 144 KB | 0.56 GB | 4.50 GB |
| Qwen3-4B if it used MHA | 36 | 32 | 32 | 128 | 576 KB | 2.25 GB | 18.00 GB |
| Qwen3.5-4B (hybrid) | 8 | 16 | 4 | 256 | 32 KB | 0.12 GB | 1.00 GB |

**How to read the result:**

- Qwen3-4B at 32,768 tokens needs a 4.5 GB KV cache for one user. Eight users at once need 36 GB, while the model's weights are about 8 GB (4 billion parameters × 2 bytes, Formula). In serving, the KV cache size decides how many users can be served at the same time.
- If Qwen3-4B used MHA, its KV cache would be 18 GB per user, 4 times larger. Qwen3-4B uses GQA: 32 q heads, 8 kv heads. That is the topic of Step 4.
- Qwen3.5-4B has only 8 full-attention layers according to its config; the other layers use linear attention, which does not store k and v for every token. Linear attention is outside the scope of this module.

## Step 4: MHA, GQA, and MQA

KV cache size is proportional to the number of kv heads. The idea of **GQA** (grouped-query attention): several q heads share one k and v, so the KV cache shrinks without reducing the number of q heads. The lab model has 6 q heads; only `n_kv_head` changes, and it must divide 6 evenly (the options are 6, 3, 2, or 1):

```text
MHA   (n_kv_head = 6): q0 q1 q2 q3 q4 q5 -> k0 k1 k2 k3 k4 k5   (every q head has its own k, v)
GQA-2 (n_kv_head = 2): q0 q1 q2 | q3 q4 q5 -> k0 | k1          (3 q heads per kv head)
MQA   (n_kv_head = 1): q0 q1 q2 q3 q4 q5 -> k0                 (all q heads share 1 kv head)
```

For comparison, Qwen3-4B has 32 q heads and 8 kv heads, so every 4 q heads share one k and v.

<div class="viz" data-viz="gqa"></div>

**Experiment.** The `c_attn` layer now produces q (384 numbers) plus k and v (`n_kv_head` × 64 numbers each): 1,152 numbers for MHA, 640 for GQA-2, and 512 for MQA. `attention_core` calls SDPA with `enable_gqa=True` when the number of kv heads differs from the number of q heads. Two checks run first (Measured): the result of `enable_gqa=True` is identical to copying k, v to every head with `repeat_interleave` (difference 0.0), and the new class with `n_kv_head=None` gives val loss 2.9034 for the Module 2B checkpoint. So MHA does not need retraining. GQA-2 and MQA are then trained for 3,000 steps with seed 42 and exactly the same settings as Module 2B.

??? example "Code for step 4: model with n_kv_head, checks A and B"

    ```python
    # ── 1. Config baru: n_kv_head (langkah 4) + window (langkah 5, sekarang belum dipakai) ──
    #   n_kv_head : None = sama dengan n_head (MHA); 2 = GQA; 1 = MQA. n_head harus habis dibagi n_kv_head
    #   window, window_pattern : untuk sliding window di langkah 5
    @dataclass
    class GPTConfig:
        vocab_size: int = VOCAB_SIZE
        block_size: int = BLOCK_SIZE
        n_layer: int = 6
        n_head: int = 6
        n_embd: int = 384
        pos: str = "rope"
        n_kv_head: int = None
        window: int = None
        window_pattern: str = "all"

    # ── 2. Attention dengan n_kv_head ──
    #   c_attn : 384 → q (384) + k (n_kv × 64) + v (n_kv × 64)
    #            MHA: 384 + 384 + 384 = 1152 | GQA-2: 384 + 128 + 128 = 640 | MQA: 384 + 64 + 64 = 512
    #   q : [B, 6, T, 64];  k, v : [B, n_kv, T, 64]
    #   self.window : dipakai langkah 5 (layer terakhir jadi global kalau window_pattern = "hybrid")
    class CausalSelfAttention(nn.Module):
        def __init__(self, cfg, layer_idx=0):
            super().__init__()
            self.n_head, self.pos = cfg.n_head, cfg.pos
            self.n_kv_head = cfg.n_kv_head or cfg.n_head
            assert self.n_head % self.n_kv_head == 0, "n_head harus habis dibagi n_kv_head"
            self.hd = cfg.n_embd // cfg.n_head
            self.c_attn = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * self.n_kv_head * self.hd, bias=False)
            self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(cfg.block_size, cfg.block_size)))
            global_layer = cfg.window_pattern == "hybrid" and layer_idx == cfg.n_layer - 1
            self.window = None if global_layer else cfg.window

        def forward(self, x):
            B, T, C = x.shape
            kv = self.n_kv_head * self.hd
            q, k, v = self.c_attn(x).split([C, kv, kv], dim=2)
            q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
            k = k.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
            v = v.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
            y = attention_core(self, q, k, v)
            return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

    class Block(nn.Module):
        def __init__(self, cfg, layer_idx=0):
            super().__init__()
            self.ln_1 = nn.LayerNorm(cfg.n_embd, bias=False)
            self.attn = CausalSelfAttention(cfg, layer_idx)
            self.ln_2 = nn.LayerNorm(cfg.n_embd, bias=False)
            self.mlp = MLP(cfg.n_embd)
        def forward(self, x):
            x = x + self.attn(self.ln_1(x))
            x = x + self.mlp(self.ln_2(x))
            return x

    class GPT(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            self.h = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)])
            self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight
            self.apply(self._init_weights)
            for nama, p in self.named_parameters():
                if nama.endswith("c_proj.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))
        def _init_weights(self, m):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        def forward(self, idx, targets=None):
            x = self.wte(idx)
            for block in self.h:
                x = block(x)
            logits = self.lm_head(self.ln_f(x))
            loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    # ── 3. attention_core: RoPE + SDPA dengan enable_gqa ──
    #   enable_gqa=True: SDPA sendiri yang "membagi" 1 k/v ke beberapa head q, tanpa menyalin k/v
    def attention_core(attn, q, k, v):
        cos, sin = rope_cos_sin(q.shape[-2], q.shape[-1], q.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=(k.shape[1] != q.shape[1]))

    # ── 4. Cek A: enable_gqa = menyalin k/v ke tiap head (repeat_interleave), hasil sama ──
    #   GQA-2: head q 0,1,2 memakai kv 0; head q 3,4,5 memakai kv 1
    set_seed(0)
    q = torch.randn(2, 6, 128, 64, device=device)
    k, v = torch.randn(2, 2, 128, 64, device=device), torch.randn(2, 2, 128, 64, device=device)
    y_gqa = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
    y_salin = F.scaled_dot_product_attention(q, k.repeat_interleave(3, dim=1), v.repeat_interleave(3, dim=1), is_causal=True)
    print(f"cek A: enable_gqa vs repeat_interleave: beda maks {(y_gqa - y_salin).abs().max().item():.1e}")

    # ── 5. Cek B: kelas baru dengan n_kv_head = None (MHA) harus bisa load ckpt Modul 2B dan menghasilkan 2,9034 ──
    model_rope = load_ckpt("ckpt/modul2_rope.pt")
    print(f"cek B: MHA kelas baru, ckpt rope: val_loss {evaluate(model_rope)[0]:.4f}   ← harus 2.9034")
    ```


??? example "Code for step 4: parameters, KV cache size, and generation speed"

    ```python
    # ── 1. Parameter & ukuran KV cache untuk n_kv_head = 6, 3, 2, 1 ──
    print("varian         | n_kv | q per kv | parameter   | c_attn per layer | KV cache/token | 32k token")
    for nama, nkv in [("MHA", 6), ("GQA-3", 3), ("GQA-2", 2), ("MQA", 1)]:
        m = GPT(GPTConfig(n_kv_head=nkv))
        per_tok = kv_per_token(6, nkv, 64)
        print(f"{nama:14} | {nkv:4} | {6 // nkv:8} | {count_params(m):11,} | {384 * (384 + 2 * nkv * 64):16,} |"
              f" {per_tok / 1024:11.1f} KB | {per_tok * 32768 / 2**20:6.0f} MB")
        del m

    # ── 2. forward_cache versi GQA: k/v di-cache dengan n_kv_head head (bukan 6) ──
    @torch.no_grad()
    def forward_cache(model, idx, cache, mulai):
        x = model.wte(idx)
        B, T, C = x.shape
        for li, blk in enumerate(model.h):
            a = blk.attn
            kvd = a.n_kv_head * a.hd
            q, k, v = a.c_attn(blk.ln_1(x)).split([C, kvd, kvd], dim=2)
            q = q.view(B, T, a.n_head, a.hd).transpose(1, 2)
            k = k.view(B, T, a.n_kv_head, a.hd).transpose(1, 2)
            v = v.view(B, T, a.n_kv_head, a.hd).transpose(1, 2)
            cos, sin = rope_cos_sin(mulai + T, a.hd, x.device)
            q, k = apply_rope(q, cos[mulai:], sin[mulai:]), apply_rope(k, cos[mulai:], sin[mulai:])
            if cache[li] is not None:
                k = torch.cat([cache[li][0], k], dim=2); v = torch.cat([cache[li][1], v], dim=2)
            cache[li] = (k, v)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1), enable_gqa=(a.n_kv_head != a.n_head))
            x = x + a.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))
            x = x + blk.mlp(blk.ln_2(x))
        return model.lm_head(model.ln_f(x)), cache

    # ── 3. Generate dengan cache, batch 16 × 240 token: speed & memori cache yang BENAR-BENAR terpakai ──
    #   model belum di-training (hanya mengukur speed & memori, bukan kualitas)
    #   cache_mb : total byte semua tensor k, v di cache setelah selesai
    @torch.no_grad()
    def measure_generate(model, B=16, n_baru=240):
        ids = prompt_ids.repeat(B, 1)
        cache = [None] * len(model.h)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        logits, cache = forward_cache(model, ids, cache, 0)
        for _ in range(n_baru):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            logits, cache = forward_cache(model, nxt, cache, ids.shape[1])
            ids = torch.cat([ids, nxt], dim=1)
        torch.cuda.synchronize()
        cache_mb = sum(k.numel() * k.element_size() + v.numel() * v.element_size() for k, v in cache) / 2**20
        return B * n_baru / (time.perf_counter() - t0), cache_mb

    print()
    for nama, nkv in [("MHA", 6), ("GQA-2", 2), ("MQA", 1)]:
        set_seed(42)
        m = GPT(GPTConfig(n_kv_head=nkv)).to(device).eval()
        measure_generate(m, n_baru=10)                                       # warmup
        tps, mb = measure_generate(m)
        print(f"{nama:6}: {tps:7,.0f} token/s (batch 16) | KV cache {mb:5.1f} MB (fp32, 16 seq × 256 token)")
        del m; torch.cuda.empty_cache()
    ```


**Parameters and KV cache size (Formula and Measured):**

| Variant | `n_kv_head` | q heads per kv head | Parameters | `c_attn` per layer | KV cache per token (bf16) | 32,768 tokens |
|---|---|---|---|---|---|---|
| MHA | 6 | 1 | 12,158,208 | 442,368 | 9.0 KB | 288 MB |
| GQA-3 | 3 | 2 | 11,273,472 | 294,912 | 4.5 KB | 144 MB |
| GQA-2 | 2 | 3 | 10,978,560 | 245,760 | 3.0 KB | 96 MB |
| MQA | 1 | 6 | 10,683,648 | 196,608 | 1.5 KB | 48 MB |

When generating with batch 16 and untrained models, the KV cache actually used (fp32, 16 sequences × 256 tokens) is 72.0 MB for MHA, 24.0 MB for GQA-2, and 12.0 MB for MQA (Measured). The MHA number matches the formula exactly: 16 × 256 × 6 layers × 2 × 6 heads × 64 × 4 bytes = 75,497,472 bytes = 72 MB.

The generation speed from the same cell cannot be trusted for MHA. The saved output gives MHA 1,617 tok/s, GQA-2 5,190 tok/s, and MQA 4,376 tok/s. An earlier run (4 December) gave 4,515, 5,284, and 5,195 tok/s. MHA differs by almost 3 times between runs; MHA is measured first with a warmup of only 10 tokens, so its number was probably disturbed by start-up costs (Estimate). All we can conclude is that GQA-2 is not slower than MHA.

??? example "Code for step 4: training GQA-2 and MQA"

    ```python
    # ── Training GQA-2 dan MQA, setting SAMA PERSIS dengan RoPE MHA di Modul 2B (seed 42, 3.000 step) ──
    #   MHA tidak di-training ulang: memakai hasil Modul 2B (val 2,9034), kodenya terbukti sama (cek B di 4a)
    hasil_attn = {}
    for nama, nkv in [("gqa2", 2), ("mqa", 1)]:
        m, _, hasil = train_model(GPTConfig(n_kv_head=nkv), nama=nama)
        hasil["n_kv_head"] = nkv
        log_result(hasil)
        torch.save({"cfg": m.cfg.__dict__, "state": m.state_dict()}, f"ckpt/modul3_{nama}.pt")
        hasil_attn[nama] = hasil
        del m; torch.cuda.empty_cache()
        print(f"tersimpan: ckpt/modul3_{nama}.pt\n")
    ```


??? example "Code for step 4: comparison table"

    ```python
    # ── Tabel: MHA (Modul 2B) vs GQA-2 vs MQA ──
    mha = {"val_loss": 2.9034, "bpb": 1.2636, "tok_per_s": 105562, "peak_mb": 1491}    # results/modul2.csv baris rope
    print("varian | n_kv | parameter   | val_loss | bpb    | selisih vs MHA | training tok/s | KV cache/token")
    for nama, nkv, h in [("MHA", 6, mha), ("GQA-2", 2, hasil_attn["gqa2"]), ("MQA", 1, hasil_attn["mqa"])]:
        p = count_params(GPT(GPTConfig(n_kv_head=nkv)))
        print(f"{nama:6} | {nkv:4} | {p:11,} | {h['val_loss']:8.4f} | {h['bpb']:.4f} | {h['val_loss'] - mha['val_loss']:+14.4f} |"
              f" {h['tok_per_s']:14,} | {kv_per_token(6, nkv, 64) / 1024:7.1f} KB")
    ```


**Training result (Measured):**

| Variant | `n_kv_head` | Parameters | val loss | bpb | Difference from MHA | Training speed | Peak memory | KV cache per token |
|---|---|---|---|---|---|---|---|---|
| MHA (Module 2B) | 6 | 12,158,208 | 2.9034 | 1.2636 | 0 | 105,562 tok/s | 1,491 MB | 9.0 KB |
| GQA-2 | 2 | 10,978,560 | 2.8961 | 1.2604 | −0.0073 | 116,795 tok/s | 1,315 MB | 3.0 KB |
| MQA | 1 | 10,683,648 | 2.8944 | 1.2597 | −0.0090 | 119,912 tok/s | 1,297 MB | 1.5 KB |

![Val loss of the attention variants: MHA, GQA, MQA, sliding window, hybrid, and MHA with QK-norm](../assets/charts/modul3_kv.svg)

This chart shows the val loss of every variant trained in this module. The dashed line is the MHA baseline, and a dot inside the grey band (±0.02) counts as a tie with it. QK-norm is an addition inside attention, tested here on top of MHA. The sliding window variants are covered in Step 5 and QK-norm in Step 6.

**How to read the result:**

- The differences −0.0073 and −0.0090 are smaller than the ±0.02 tie threshold, so with one seed the three are a tie. This result does not mean GQA or MQA is better.
- The KV cache is 3 times (GQA-2) and 6 times (MQA) smaller, and there are about 10% fewer parameters, with no measurable loss of quality.
- Our guess is that this model is too small (6 heads, `n_embd` 384) and its training too short to be limited by the number of kv heads (Estimate).
- In large models the result can differ. The GQA paper (Ainslie et al., 2023) reports that MQA starts to lose quality and sometimes makes training less stable, while GQA nearly matches MHA (Literature). That is why GQA is today's standard: Llama 2 70B, Llama 3, Qwen3, and Mistral 7B use it, while PaLM and Falcon 7B use MQA (Literature).
- The MHA training speed was measured in the Module 2B session, while GQA and MQA were measured in the Module 3 session. The direction makes sense (`c_attn` is smaller), but the size of the gap can be affected by the state of the GPU.

## Step 5: sliding window

GQA shrinks the KV cache per token. Another way is to limit how many tokens are seen. With a **sliding window** of size W, every token only sees the last W tokens, including itself. An example sentence of 8 tokens with W = 3:

```text
token   :  Pada  musim  2015  ,  Leganés  memperoleh  untuk  pertama
position:   0     1      2    3     4         5         6       7
```

| Token being processed | Full attention sees | Sliding window (W = 3) sees |
|---|---|---|
| position 2 (`2015`) | positions 0, 1, 2 | positions 0, 1, 2 |
| position 5 (`memperoleh`) | positions 0 to 5 (6 tokens) | positions 3, 4, 5 |
| position 7 (`pertama`) | positions 0 to 7 (8 tokens) | positions 5, 6, 7; `Pada musim 2015` is not visible |

The window slides along with the token being processed. The gain: the KV cache stops growing at W tokens, and the attention work is ∝ T × W instead of T × T. Mistral 7B uses W = 4,096 (Literature); for a 32,768-token text, its KV cache only holds 4,096 tokens, 8 times smaller (Formula).

The loss: the token at position 7 cannot see `Pada musim 2015` directly. There are two ways around this:

1. **Stacked layers.** In layer 1, token 5 sees tokens 3–5 and carries their information; in layer 2, token 7 sees token 5. Information can travel back W tokens per layer. With 6 layers and W = 64, the maximum reach is 6 × 64 = 384 tokens (Formula), but as with a chain of messages, more information is lost the further it travels.
2. **Hybrid.** Most layers use a sliding window (local layers), and a few layers see all tokens (global layers). Gemma 3 uses 5 local layers for every 1 global layer (Literature). In this lab the small version is: layers 0–4 window 64, layer 5 full attention.

<div class="viz" data-viz="mask" data-mode="window"></div>

**Mask.** `window_mask(T, W)` builds a T × T table: token i may see token j if j ≤ i and i − j < W. For T = 8 and W = 3 the result is a diagonal band 3 wide, and row 7 has 1 only in columns 5, 6, and 7 (Measured). A hand-made mask stops PyTorch from using the flash backend, as with ALiBi in Module 2B, so in this lab the sliding window speeds nothing up; only quality is measured. The real FlashAttention kernel has a `window_size` option that skips blocks outside the window directly.

??? example "Code for step 5: sliding window mask"

    ```python
    # ── Mask sliding window: token i melihat token j kalau j ≤ i DAN i − j < W ──
    #   window_mask(T, W) : bool [T, T], True = boleh melihat
    _window_cache = {}
    def window_mask(T, W, device):
        kunci = (T, W, str(device))
        if kunci not in _window_cache:
            i = torch.arange(T, device=device)[:, None]
            j = torch.arange(T, device=device)[None, :]
            _window_cache[kunci] = (j <= i) & (i - j < W)
        return _window_cache[kunci]

    # ── attention_core versi langkah 5: kalau attn.window ada → memakai mask window ──
    #   window None (atau ≥ T) → causal biasa (flash). Ada window → attn_mask (kernel bukan flash)
    def attention_core(attn, q, k, v):
        cos, sin = rope_cos_sin(q.shape[-2], q.shape[-1], q.device)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        gqa = k.shape[1] != q.shape[1]
        T = q.shape[-2]
        if attn.window is None or attn.window >= T:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=gqa)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(T, attn.window, q.device), enable_gqa=gqa)

    # ── Lihat mask kecil: T = 8, W = 3 ──
    print("T=8, W=3 (1 = boleh lihat):")
    print(window_mask(8, 3, "cpu").int())

    # ── Jangkauan teoretis: tiap layer bisa "lompat" W token → L layer bisa sampai L × W ──
    for W in [32, 64, 128]:
        print(f"W = {W:3}: 1 layer lihat {W} token | 6 layer (bertumpuk) bisa sampai {6 * W} token")
    ```


**Experiment 1: a window on a model trained without one.** The Module 2B RoPE model was trained with full attention. If at evaluation time it is forced to see only the last W tokens, the rise in val loss shows how much the model uses tokens further back than W.

??? example "Code for step 5: a window on a model trained without one"

    ```python
    # ── Tanpa training: pasang window ke model RoPE yang SUDAH di-training (tanpa window) ──
    #   Ini mengukur: "seberapa banyak loss bergantung pada token yang lebih jauh dari W?"
    #   set_window(model, W) : ubah window semua layer (None = melihat semua)
    def set_window(model, W):
        for blk in model.h:
            blk.attn.window = W

    hasil_w = {}
    for W in [8, 16, 32, 64, 128, None]:
        set_window(model_rope, W)
        vl, _ = evaluate(model_rope)
        hasil_w[W] = vl
        print(f"W = {str(W):4}: val_loss {vl:.4f}   ({vl - 2.9034:+.4f} vs tanpa window)")
    set_window(model_rope, None)

    plt.figure(figsize=(6, 3.2))
    xs = [8, 16, 32, 64, 128, 256]
    plt.plot(xs, [hasil_w[w if w != 256 else None] for w in xs], "o-")
    plt.xscale("log", base=2); plt.xlabel("window W (256 = tanpa window)"); plt.ylabel("val loss")
    plt.grid(alpha=0.3); plt.title("model tanpa window, dites pakai window"); plt.show()
    ```


**Result (Measured):**

| W | val loss | Difference from no window |
|---|---|---|
| 8 | 3.4648 | +0.5614 |
| 16 | 3.2530 | +0.3496 |
| 32 | 3.0921 | +0.1887 |
| 64 | 2.9770 | +0.0736 |
| 128 | 2.9182 | +0.0148 |
| no window (256) | 2.9034 | 0 |

**How to read the result:** each time W doubles, the rise in loss falls by about half or more. With W = 128 (half the context length), the loss rises by only 0.015: almost all the information the model uses lies in the last 128 tokens. This agrees with Module 2B: the loss at position 100 is 2.947 and at position 255 it is 2.901 (Measured in Module 2B), so the extra context from token 100 to 255 lowers the loss by only 0.05.

**Experiment 2: training with a window from the start.** Two models are trained for 3,000 steps with seed 42 and the Module 2B settings: `window64` (every layer uses window 64) and `hybrid64` (layers 0–4 window 64, layer 5 global).

??? example "Code for step 5: training window64 and hybrid64"

    ```python
    # ── Training dengan window W = 64: semua layer local vs hybrid (5 local + 1 global, ala Gemma 3) ──
    #   window_pattern="hybrid": layer terakhir (layer 5) tanpa window → bisa melihat semua 256 token
    for nama, pola in [("window64", "all"), ("hybrid64", "hybrid")]:
        m, _, hasil = train_model(GPTConfig(window=64, window_pattern=pola), nama=nama)
        hasil["window"], hasil["pattern"] = 64, pola
        log_result(hasil)
        torch.save({"cfg": m.cfg.__dict__, "state": m.state_dict()}, f"ckpt/modul3_{nama}.pt")
        hasil_attn[nama] = hasil
        del m; torch.cuda.empty_cache()
        print(f"tersimpan: ckpt/modul3_{nama}.pt\n")
    ```


??? example "Code for step 5: comparison table"

    ```python
    # ── Tabel: full attention vs window 64 (semua layer) vs hybrid ──
    print("varian               | val_loss | selisih vs full | training tok/s | KV cache maks per seq")
    baris = [("full (RoPE MHA)", mha, "256 token × 6 layer"),
             ("window 64 (semua)", hasil_attn["window64"], "64 token × 6 layer"),
             ("hybrid (5×64 + 1 full)", hasil_attn["hybrid64"], "64 × 5 + 256 × 1")]
    for nama, h, kv in baris:
        print(f"{nama:22} | {h['val_loss']:8.4f} | {h['val_loss'] - mha['val_loss']:+15.4f} | {h['tok_per_s']:14,} | {kv}")
    print(f"\nwindow 64 tanpa training (5b): {hasil_w[64]:.4f}  → training dengan window memperbaiki {hasil_w[64] - hasil_attn['window64']['val_loss']:+.4f}")
    ```


**Result (Measured):**

| Variant | val loss | bpb | Difference from full | Training speed | Peak memory |
|---|---|---|---|---|---|
| full attention (RoPE MHA, Module 2B) | 2.9034 | 1.2636 | 0 | 105,562 tok/s | 1,491 MB |
| window 64, all layers | 2.9594 | 1.288 | +0.0560 | 97,794 tok/s | 1,367 MB |
| hybrid (5 layers window 64 + 1 full layer) | 2.9016 | 1.263 | −0.0018 | 96,297 tok/s | 1,371 MB |

Window 64 without training (experiment 1) gives 2.9770; with training from the start 2.9594, an improvement of 0.0176.

**How to read the result:**

- Window 64 in all layers raises the loss by 0.056, above the ±0.02 tie threshold. Training with the window from the start only reduces this loss a little.
- Hybrid gives 2.9016, practically the same as full attention. One global layer out of six is enough to remove the window's loss. This agrees with Gemma 3 and gpt-oss, which mix local layers and global layers (Literature).
- Training speed is 7–9% lower than full attention (97,794 / 105,562 = 0.93; 96,297 / 105,562 = 0.91) because the hand-made mask uses a kernel other than flash. The full attention number comes from the Module 2B session.

**KV cache per sequence (Formula).** One token in one layer of the lab model uses 2 × 6 heads × 64 × 2 bytes = 1,536 bytes = 1.5 KB in bf16.

| Context length | Full | Window 64 | Hybrid |
|---|---|---|---|
| 256 tokens (training in this lab) | 256 × 6 × 1.5 KB = 2.25 MB | 64 × 6 × 1.5 KB = 0.56 MB (−75%) | (64 × 5 + 256) × 1.5 KB = 0.84 MB (−62%) |
| 32,768 tokens (lab model, hypothetically) | 288 MB | 0.56 MB (constant) | (64 × 5 + 32,768) × 1.5 KB = 48.5 MB (−83%) |
| Qwen3-4B, 32,768 tokens, W = 4,096, hybrid 5:1 (30 local + 6 global layers) | 4.5 GB | 0.56 GB (−88%) | 1.22 GB (−73%) |

With a pure window, memory stops growing after W tokens. With hybrid, memory still grows, but only in the global layers.

**Attention work (Formula).** For T = 256 and W = 64: full attention computes 256 × 257 / 2 = 32,896 token pairs; the window computes 64 × 65 / 2 + (256 − 64) × 64 = 14,368 pairs, 44% of full. For T = 32,768 and W = 4,096: the window computes 125,831,168 pairs and full 536,887,296 pairs, so the window is only 23% of full. This saving only shows with a kernel that skips blocks outside the window (FlashAttention with `window_size`, or vLLM).

## Step 6: QK-norm

The attention score is q · k / √64. During training, the length of the q and k vectors can keep growing, especially with a large learning rate. The scores grow with them, and softmax becomes almost one-hot: almost all weight falls on one token. In this state the attention gradient becomes nearly 0 or very large, and training can suffer loss spikes or a loss that stays stuck high.

**QK-norm** normalizes q and k of every head with **RMSNorm** before the score is computed. RMSNorm divides a vector x by √(mean of x²), then multiplies it by gamma (64 numbers trained along with the model, initially 1). After the division the mean of the squared elements is 1, so the length of a 64-number vector becomes √64 = 8. With q and k each of length 8, the largest absolute score is 8 × 8 / √64 = 8 (Formula).

```text
without QK-norm: q, k from c_attn(x)            -> RoPE -> score
with QK-norm:    q, k from c_attn(x) -> RMSNorm -> RoPE -> score
```

QK-norm is used in OLMo 2, Qwen3, and Gemma 3 (Literature). Its cost is 6 layers × 2 (q and k) × 64 gamma = 768 extra parameters (Formula). Normalization formulas are covered in full in [Module 4](modul4.md).

<div class="viz" data-viz="qknorm"></div>

??? example "Code for step 6: attention with a QK-norm option"

    ```python
    # ── 1. Config + attention dengan opsi QK-norm ──
    #   qk_norm=True: q dan k tiap head di-RMSNorm (64 angka) SEBELUM RoPE dan skor q·k
    #   q_norm, k_norm : nn.RMSNorm(64), masing-masing punya 64 weight (gamma) yang dipelajari
    @dataclass
    class GPTConfig:
        vocab_size: int = VOCAB_SIZE
        block_size: int = BLOCK_SIZE
        n_layer: int = 6
        n_head: int = 6
        n_embd: int = 384
        pos: str = "rope"
        n_kv_head: int = None
        window: int = None
        window_pattern: str = "all"
        qk_norm: bool = False

    class CausalSelfAttention(nn.Module):
        def __init__(self, cfg, layer_idx=0):
            super().__init__()
            self.n_head, self.pos = cfg.n_head, cfg.pos
            self.n_kv_head = cfg.n_kv_head or cfg.n_head
            self.hd = cfg.n_embd // cfg.n_head
            self.c_attn = nn.Linear(cfg.n_embd, cfg.n_embd + 2 * self.n_kv_head * self.hd, bias=False)
            self.c_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(cfg.block_size, cfg.block_size)))
            global_layer = cfg.window_pattern == "hybrid" and layer_idx == cfg.n_layer - 1
            self.window = None if global_layer else cfg.window
            self.qk_norm = cfg.qk_norm
            if self.qk_norm:
                self.q_norm = nn.RMSNorm(self.hd)
                self.k_norm = nn.RMSNorm(self.hd)

        def forward(self, x):
            B, T, C = x.shape
            kv = self.n_kv_head * self.hd
            q, k, v = self.c_attn(x).split([C, kv, kv], dim=2)
            q = q.view(B, T, self.n_head, self.hd).transpose(1, 2)
            k = k.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
            v = v.view(B, T, self.n_kv_head, self.hd).transpose(1, 2)
            if self.qk_norm:                                   # ← satu-satunya tambahan
                q, k = self.q_norm(q), self.k_norm(k)
            y = attention_core(self, q, k, v)
            return self.c_proj(y.transpose(1, 2).contiguous().view(B, T, C))

    # Block dan GPT dari 4a otomatis memakai kelas di atas (nama kelas dicari waktu model dibuat)

    # ── 2. Cek: parameter tambahan & ckpt lama masih berjalan ──
    m0, m1 = GPT(GPTConfig()), GPT(GPTConfig(qk_norm=True))
    print(f"tanpa QK-norm: {count_params(m0):,} | dengan QK-norm: {count_params(m1):,} (+{count_params(m1) - count_params(m0)} = 6 layer × 2 × 64)")
    del m0, m1
    model_rope = load_ckpt("ckpt/modul2_rope.pt")
    print(f"ckpt rope (kelas baru, qk_norm=False): val_loss {evaluate(model_rope)[0]:.4f}   ← harus 2.9034")

    # ── 3. Efek RMSNorm ke panjang vektor q: semua jadi ±√64 = 8 ──
    set_seed(0)
    qx = torch.randn(4, 64, device=device) * torch.tensor([[0.1], [1.0], [10.0], [100.0]], device=device)
    print("\npanjang q sebelum RMSNorm:", qx.norm(dim=-1).cpu().numpy().round(1))
    print("panjang q sesudah RMSNorm:", nn.RMSNorm(64).to(device)(qx).norm(dim=-1).detach().cpu().numpy().round(1))
    ```


**Check (Measured).** The model's parameters rise from 12,158,208 to 12,158,976 (+768). The Module 2B checkpoint loaded with the new class still gives val loss 2.9034. Four random q vectors with lengths 0.7, 7.9, 72.3, and 918.5 all have length 8 after RMSNorm.

**Experiment 1: high learning rate stress test.** In a small model with a normal learning rate (1e-3 = 0.001), training is already stable, so the problem has to be provoked. Four short training runs: without and with QK-norm, each at a max lr of 0.01 and 0.03 (10 and 30 times normal), 1,000 steps with a 100-step warmup then cosine down to lr / 10, seed 42. At the end of each run, the function `measure_max_logit` records the max score in every layer on the first 8 chunks of the validation data.

Before running, we estimated that the max score without QK-norm would be "in the tens" and with QK-norm below 10–20, while a normal model would sit around 5–20 per layer (Estimate).

??? example "Code for step 6: measure_max_logit and the stress test"

    ```python
    # ── measure_max_logit(model): skor attention terbesar |q·k|/√64 di tiap layer, pada 1 batch val ──
    #   Caranya: attention_core sementara diganti versi yang "mencatat" skor maksimal, lalu dikembalikan.
    #   Skor besar (misal > 30) = softmax hampir one-hot, tanda attention mulai "kaku" / tidak stabil.
    @torch.no_grad()
    def measure_max_logit(model):
        global attention_core
        asli = attention_core
        catatan = []
        def core_catat(attn, q, k, v):
            cos, sin = rope_cos_sin(q.shape[-2], q.shape[-1], q.device)
            qr, kr = apply_rope(q, cos, sin).float(), apply_rope(k, cos, sin).float()
            catatan.append(((qr @ kr.transpose(-2, -1)) / math.sqrt(q.shape[-1])).abs().max().item())
            return asli(attn, q, k, v)
        attention_core = core_catat
        try:
            xv = torch.from_numpy(val_data[:BLOCK_SIZE * 8].astype(np.int64)).view(8, BLOCK_SIZE).to(device)
            model.eval(); model(xv); model.train()
        finally:
            attention_core = asli
        return catatan                                     # list 6 angka, satu per layer

    # ── run_lr_test: training pendek (1.000 step) dengan learning rate tertentu ──
    #   ganti sementara LR_MAX, LR_MIN, WARMUP, MAX_STEPS (dipakai get_lr), lalu dikembalikan
    def run_lr_test(cfg, nama, lr, steps=1000):
        global LR_MAX, LR_MIN, WARMUP, MAX_STEPS
        simpan = (LR_MAX, LR_MIN, WARMUP, MAX_STEPS)
        LR_MAX, LR_MIN, WARMUP, MAX_STEPS = lr, lr / 10, 100, steps
        try:
            m, riw, hasil = train_model(cfg, nama=nama, max_steps=steps, eval_every=250, log_every=250)
        finally:
            LR_MAX, LR_MIN, WARMUP, MAX_STEPS = simpan
        hasil["lr"] = lr
        hasil["max_logit"] = round(max(measure_max_logit(m)), 1)
        return m, riw, hasil

    # ── 4 training pendek: (tanpa / dengan QK-norm) × (LR 1e-2, 3e-2) ──
    #   LR normal kita 1e-3 → ini 10× dan 30× lebih besar, sengaja dibuat "berbahaya"
    hasil_qk = {}
    for lr in [1e-2, 3e-2]:
        for qk in [False, True]:
            nama = f"{'qknorm' if qk else 'base'}_lr{lr:g}"
            print(f"\n=== {nama} ===")
            m, riw, h = run_lr_test(GPTConfig(qk_norm=qk), nama, lr)
            log_result(h, path="results/modul3_qknorm.csv")
            hasil_qk[(qk, lr)] = (h, riw)
            del m; torch.cuda.empty_cache()
    ```


??? example "Code for step 6: table, chart, and the baseline model's max score"

    ```python
    # ── Tabel + grafik: val loss selama training, tanpa vs dengan QK-norm ──
    print("LR     | QK-norm | val_loss akhir | skor attention maks")
    for lr in [1e-2, 3e-2]:
        for qk in [False, True]:
            h, _ = hasil_qk[(qk, lr)]
            print(f"{lr:<6g} | {str(qk):7} | {h['val_loss']:14.4f} | {h['max_logit']:8.1f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for a, lr in zip(ax, [1e-2, 3e-2]):
        for qk in [False, True]:
            _, riw = hasil_qk[(qk, lr)]
            a.plot(riw["step"], riw["train_loss"], "o-", label=f"QK-norm={qk}")
        a.set_title(f"LR = {lr:g} (normal: 1e-3)"); a.set_xlabel("step"); a.grid(alpha=0.3); a.legend()
    ax[0].set_ylabel("train loss"); ax[0].set_ylim(2.5, 8.5); plt.tight_layout(); plt.show()

    # ── Skor attention maks model normal (Modul 2B, LR 1e-3, tanpa QK-norm) sebagai patokan ──
    print("patokan, rope Modul 2B (LR 1e-3):", [round(x, 1) for x in measure_max_logit(model_rope)])
    ```


**Result (Measured, seed 42, 1,000 steps):**

| lr | QK-norm | final val loss | Max score | grad_norm at steps 250–999 | Training speed | Peak memory |
|---|---|---|---|---|---|---|
| 0.01 | no | 4.9864 | 5,907.9 | 0.73–1.46 | 88,078 tok/s | 1,393 MB |
| 0.01 | yes | 3.7534 | 16.8 | 0.15–0.17 | 78,025 tok/s | 1,541 MB |
| 0.03 | no | 5.9127 | 44,160.6 | 0.93–2.39 | 87,652 tok/s | 1,394 MB |
| 0.03 | yes | 3.7923 | 19.5 | 0.11–0.33 | 79,034 tok/s | 1,541 MB |

Baseline, the Module 2B RoPE model (lr 1e-3, without QK-norm), max score per layer: 12.3, 36.1, 37.6, 20.7, 39.6, 22.2.

![High learning rate stress test](../assets/charts/modul3_qknorm.svg)

**How to read the result:**

- There is no `nan` in any of the four runs. Without QK-norm the loss does not explode, but it stays stuck high: 4.99 at lr 0.01 and 5.91 at lr 0.03. With QK-norm, both learning rates end at 3.75–3.79. These numbers come after 1,000 steps, so they are naturally still above the 3,000-step result at the normal learning rate (2.90).
- The direction of the estimate was right, but the scale was far off. Without QK-norm, the max score reaches thousands to tens of thousands. With scores that large softmax is practically one-hot: every token sees only one other token, so the loss stays stuck high.
- The estimate for the normal model was also too low: its max score reaches 39.6.
- With QK-norm, the max score is 16.8–19.5. That is above the limit of 8 because the gamma in `q_norm` and `k_norm` is trained and grows. grad_norm with QK-norm is about 10 times smaller and much more even.

**Experiment 2: full training at the normal learning rate.** QK-norm is only worth using if it does not lower quality under normal conditions. A model with QK-norm is trained for 3,000 steps, lr 1e-3, seed 42, the same settings as Module 2B. Our estimate before running: a tie with 2.9034 (Estimate).

??? example "Code for step 6: full training with QK-norm"

    ```python
    # ── Training penuh 3.000 step dengan QK-norm, LR normal (1e-3): apakah kualitasnya turun? ──
    m, _, hasil = train_model(GPTConfig(qk_norm=True), nama="qknorm")
    log_result(hasil)
    torch.save({"cfg": m.cfg.__dict__, "state": m.state_dict()}, "ckpt/modul3_qknorm.pt")
    print("tersimpan: ckpt/modul3_qknorm.pt")
    print(f"\nval loss: tanpa QK-norm (Modul 2B) 2.9034 | dengan QK-norm {hasil['val_loss']:.4f} ({hasil['val_loss'] - 2.9034:+.4f})")
    print("skor attention maks per layer:", [round(x, 1) for x in measure_max_logit(m)])
    del m; torch.cuda.empty_cache()
    ```


**Result (Measured):**

| | Without QK-norm | With QK-norm |
|---|---|---|
| val loss, lr 1e-3, 3,000 steps | 2.9034 (Module 2B) | 2.8557 (−0.0477) |
| bpb | 1.2636 | 1.2428 |
| max score per layer, lr 1e-3 | 12.3 to 39.6 | 10.0 to 12.4 |
| training speed (same session, high-lr runs) | about 88,000 tok/s | about 79,000 tok/s (−10%) |
| peak memory (same session, high-lr runs) | 1,393 MB | 1,541 MB (+148 MB) |
| extra parameters | | +768 |

**How to read the result:**

- The "tie" estimate turned out wrong: QK-norm is better by 0.048, above the ±0.02 threshold. With only one seed, the safe conclusion is "not worse, probably slightly better". Saying it is better would take 2–3 more seeds.
- This full run trained at 79,790 tok/s with a peak memory of 1,540 MB. The MHA number of 105,562 tok/s comes from the Module 2B session, so a direct comparison is not fair. The fair comparison is the high-lr runs in experiment 1, which ran in the same session: speed drops by about 10%. The cause is that `nn.RMSNorm` runs as a separate kernel for q and k in every layer; in large-scale training this operation is usually merged into a fused kernel (Estimate).
- Peak memory rises by 148 MB because RMSNorm stores extra activations for the backward pass.

## Summary

All results come from the 12.2 million parameter lab model, RoPE, context length 256, 3,000 steps, one seed.

1. **FlashAttention turns attention memory from ∝ T² into ∝ T.** At T = 2,048, manual takes 112.44 ms and 3,149 MB, flash 6.53 ms and 169 MB (17.2 times faster, 18.6 times less memory). Manual at T = 4,096 runs 36 times slower (likely cause: sysmem fallback) and fails with OOM at T = 8,192.
2. **FlashAttention is exact.** Our mini version differs from manual by 5.4 × 10⁻⁷ in fp32 and 6.7 × 10⁻¹⁶ in fp64, and computes only 136 of 256 blocks at T = 1,024.
3. **A KV cache makes generation 3.0 times faster** (96.3 to 293.1 tok/s) with exactly the same tokens. The cost is memory: Qwen3-4B needs 4.5 GB per user at 32,768 tokens (Formula).
4. **GQA and MQA shrink the KV cache 3 and 6 times with no measurable loss of quality:** val loss 2.8961 and 2.8944, a tie with MHA 2.9034.
5. **A sliding window in every layer hurts, hybrid does not:** window 64 gives 2.9594 (+0.056), hybrid 2.9016.
6. **QK-norm locks the scale of attention scores.** At lr 0.03, val loss is 3.7923 with QK-norm and 5.9127 without, with max scores of 19.5 and 44,160.6. At the normal lr it gives 2.8557, not worse than 2.9034, at a cost of 768 parameters and about 10% speed without a fused kernel.

**Recommendations for building your own model:**

| Component | Recommendation | Reason |
|---|---|---|
| Attention kernel | FlashAttention through PyTorch SDPA for training, vLLM for serving | exact, and required for long context lengths (Steps 1 and 2) |
| kv heads | GQA with 4–8 q heads per kv head | KV cache 4–8 times smaller with no measurable loss of quality (Step 4); used by Llama 3 and Qwen3 (Literature) |
| Long context length | start with full attention; use hybrid local and global layers if the KV cache becomes a problem | hybrid matched full attention in this lab, with a much smaller KV cache (Step 5) |
| Training stability | QK-norm | cheap, and training keeps going at 30 times the normal lr (Step 6); used by OLMo 2, Qwen3, Gemma 3 (Literature) |
| Serving | vLLM (PagedAttention and KV cache) | the KV cache size sets the number of users per GPU (Step 3) |

!!! note "Limitations"
    A small model and one seed, so the effects of GQA, MQA, and QK-norm in large models can differ. The sliding window uses a hand-made mask, so its speed in this lab is slower than in production. The MHA training speed was measured in the Module 2B session, so the cost of QK-norm is compared within one session. The MHA generation speed in Step 4 (1,617 tok/s) is probably a warmup anomaly and is not used for conclusions.

## Exercises

1. Compute the size of one bf16 score table of shape `[B, h, T, T]` for B = 4, h = 8, and T = 4,096.
2. In Step 1, FlashAttention memory is ∝ T, but its time is still ∝ T². Why?
3. In Step 2, the correction factor is 1.000 in block 1 and block 2. What does that say about where the largest score is, and how could we see a correction factor below 1?
4. Compute the KV cache per token (bf16) for a model with 32 layers, 32 q heads, 8 kv heads, and head_dim 128. How large is the KV cache for 8,192 tokens?
5. GQA-2 gives val loss 2.8961 and MHA 2.9034. Can we conclude that GQA-2 is better? What would we need to do to find out?

<details>
<summary>Answer</summary>

1. 4 × 8 × 4,096 × 4,096 = 536,870,912 numbers; × 2 bytes = 1,073,741,824 bytes = 1,024 MB = 1 GB.
2. FlashAttention still computes every q · k score; there are still T × T scores, so the work is ∝ T². It only avoids storing the T × T table in VRAM. The memory that remains is q, k, v, the output, and their gradients, all ∝ T.
3. The largest score (3.082) was already in block 0, so the running max never rose again and the correction factor e^(m_old − m_new) = e⁰ = 1. To see a factor below 1, change the seed in `set_seed(0)` in the online softmax cell until the largest score falls in block 1 or 2, or sort `skor` from small to large before the loop.
4. 2 × 32 × 8 × 128 × 2 bytes = 131,072 bytes = 128 KB per token. For 8,192 tokens: 131,072 × 8,192 = 1,073,741,824 bytes = 1 GB.
5. Not yet. The difference is 0.0073, smaller than the ±0.02 threshold, and each variant was run with only one seed. Run MHA and GQA-2 with 2–3 seeds, then compare the mean difference with the variation between seeds.

</details>

## Further reading

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Chapter 3, *Coding attention mechanisms*: self-attention, causal mask, multi-head attention | builds attention step by step in PyTorch; the basis before Step 1 |
| Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Chapter 3, *Looking Inside Large Language Models*: the KV cache and attention improvements, including grouped-query attention and FlashAttention | clear visual explanations of attention and the KV cache |
| Chip Huyen, *AI Engineering*, O'Reilly, 2025 | the chapter on inference optimization: the KV cache and attention mechanism optimizations | explains why the KV cache sets the cost of serving, from the point of view of someone using a model |
| Stas Bekman, *Machine Learning Engineering Open Book*, free at [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | the parts on inference and training stability | practical notes from experience training and running large LLMs |
| PyTorch documentation, [`torch.nn.functional.scaled_dot_product_attention`](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | the arguments `is_causal`, `attn_mask`, `enable_gqa`, and backend selection | the official source for the SDPA function used throughout the module |
| Theory page [Attention at inference time](../teori/sistem.md) | roofline, prefill and decode, KV cache, GQA and MLA, FlashAttention, PagedAttention | continues directly from Steps 3 and 4 |
| Tri Dao et al., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) | the algorithm (tiling, recompute) and the explanation of HBM and SRAM | the original FlashAttention source; its memory hierarchy figure helps with Step 2 |
| Tri Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | loop order and work partitioning | the difference between versions 1 and 2 |
| Jay Shah et al., *FlashAttention-3*, 2024, [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | Hopper-specific features and FP8 | for those using H100 GPUs |
| Maxim Milakov and Natalia Gimelshein, *Online normalizer calculation for softmax*, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867) | the online softmax formula | the original source of the correction factor trick; short |
| Noam Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*, 2019, [arXiv:1911.02150](https://arxiv.org/abs/1911.02150) | multi-query attention and the analysis of decode cost | the original source of MQA |
| Joshua Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023, [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) | quality and speed comparison of MHA, GQA, MQA | the original source of GQA and of the quality claim in Step 4 |
| Woosuk Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, 2023, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | KV cache memory waste and the block solution | the original source of PagedAttention and vLLM |
| Albert Jiang et al., *Mistral 7B*, 2023, [arXiv:2310.06825](https://arxiv.org/abs/2310.06825) | sliding window attention | a real example of the sliding window in Step 5 |
| Team OLMo, *2 OLMo 2 Furious*, 2025, [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | training stability, including QK-norm | the effect of QK-norm on the training stability of an open model |
| Mostafa Dehghani et al., *Scaling Vision Transformers to 22 Billion Parameters*, 2023, [arXiv:2302.05442](https://arxiv.org/abs/2302.05442) | attention scores growing without limit and normalizing q, k | one of the early sources of QK-norm for large models |

## Download

- [Module 3 notebook (.ipynb)](../downloads/modul3.ipynb), without outputs.
- Prerequisites: run [Module 1](modul1.md), [Module 2A](modul2a.md), and [Module 2B](modul2b.md) first. This notebook uses `tokenizer/bpe_idwiki_4000.json`, `data/*.bin`, `data/meta.json`, and `ckpt/modul2_rope.pt`. Results are logged to `results/modul3.csv`, `results/modul3_biaya.csv`, and `results/modul3_qknorm.csv`; new checkpoints are saved as `ckpt/modul3_*.pt`.
- Packages: a CUDA build of `torch` that has the `enable_gqa` argument in `F.scaled_dot_product_attention` (this lab uses 2.14.0+cu130), `numpy`, `pandas`, `matplotlib`, `regex`.
- Time on the RTX 4050 Laptop: 9 training runs, 3.5 + 3.4 + 4.2 + 4.3 + 1.6 + 1.7 + 1.6 + 1.7 + 5.1 = 27.1 minutes (Measured), plus about one minute of benchmarks in Step 1.
- The KV cache size table reads the `config.json` of Qwen3-4B and Qwen3.5-4B from the Hugging Face cache if it is there; if not, the notebook uses the official numbers written in its code.
- Step 1 deliberately pushes the GPU until it runs out of memory. On Windows with WSL2, this step can make the system slow for a while.
- Run the cells from top to bottom. Some steps redefine `attention_core` and the model classes; if the kernel restarts, start again from Step 0.

Author: M Farhan Tandia · Licence CC BY 4.0
