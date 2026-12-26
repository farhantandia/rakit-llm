# Module 2B · Positional encoding

In [Module 2A](modul2a.md), we built a 12.3-million-parameter mini GPT with a learned position table (as in GPT-2) and reached a val loss of 2.993. That fixed table has one clear limitation: it breaks as soon as the input exceeds its training length. Module 2B fixes that limitation by comparing the learned table against three modern position methods (Sinusoidal, RoPE, and ALiBi) using the exact same architecture, data, and training setup; only `GPTConfig(pos=...)` changes.

**Positional encoding** is the mechanism that tells a model the order of its tokens. This information must be injected explicitly because attention scores pairs of tokens from their vector contents alone, ignoring order. Take the two sentences "dog bites man" and "man bites dog". Both contain the same three tokens. Without position information, attention gives "dog" and "bites" the same score in both sentences, so the model cannot tell who bit whom.

| Method | Where position enters | Learned during training? | Used in (Literature) |
|---|---|---|---|
| Learned (Module 2A) | a position vector is added to the token embedding, once at the input | yes, as a table | GPT-2, BERT |
| Sinusoidal (Step 6) | a position vector is added to the token embedding, once at the input | no, computed from a sin and cos formula | the original Transformer (Vaswani et al., 2017) |
| RoPE (Step 7) | query and key are **rotated** according to their position, in every layer | no, computed from a rotation formula | Llama, Qwen, Mistral, DeepSeek, and most recent LLMs |
| ALiBi (Step 8) | the attention score is **reduced** in proportion to distance, in every layer | no, the slopes are fixed | BLOOM, MPT |

```mermaid
flowchart LR
  E[token embedding] --> X["x"]
  P1[learned / sinusoidal<br/>added to x] -.-> X
  X --> Q[q, k, v]
  P2[RoPE<br/>rotates q and k] -.-> Q
  Q --> S["score = q·k / √d"]
  P3[ALiBi<br/>score − slope × distance] -.-> S
  S --> SM[softmax] --> O[attention output]
```

Learned and sinusoidal are called **absolute** positions: each token gets a vector based on its position number. RoPE and ALiBi are called **relative** positions: only the distance between tokens reaches the attention score.

## Goals

After this module we can:

1. Explain why attention does not know about order, and how absolute and relative positions differ.
2. Write the four position methods (learned, sinusoidal, RoPE, ALiBi) ourselves and plug them into the same model without changing the model class.
3. Show with numbers that the RoPE attention score depends only on the distance between tokens.
4. Compare the four methods on val loss, bits per byte, speed, and peak memory.
5. Measure what happens when a model trained with a context length of 256 tokens is used on texts of 512 and 1,024 tokens (extrapolation).
6. Fix RoPE extrapolation with YaRN, without training again.
7. Tell a model that merely does not break on long texts apart from a model that can actually pull information from distant tokens, using a copy test.

## Why it matters

Training with a long context length is expensive: the cost of attention grows with the square of the text length (T²). So models are usually trained on texts shorter than the ones they later have to read, such as technical documents dozens of pages long. The position method decides whether the model still works when the text is longer than the training length. Open models handle this in ways we can test again at small scale: Llama 3 uses RoPE with base 500,000, and Qwen3 uses YaRN to extend the context length from about 32 thousand to about 128 thousand tokens (Literature). This module shows that the four methods behave very differently beyond the training length, and that val loss alone can mislead.

## Prerequisites

- **Outputs of [Module 2A](modul2a.md):** `tokenizer/bpe_idwiki_4000.json` (a vocabulary of 4,000 tokens plus 1 end-of-document token), `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json`, the checkpoint `ckpt/modul2_learned.pt`, and `results/modul2.csv`.
- **Knowledge:** the content of Module 2A, especially embeddings, attention with query, key, and value, and how to read val loss and bits per byte. A little trigonometry (sin, cos, angles in radians) helps in Steps 6 and 7; each formula is explained where it appears.
- **To run the notebook:** an NVIDIA GPU with CUDA. The highest peak memory of a single training run in this module is 1,491 MB (Measured), so a 6 GB GPU is enough. Packages and run time are in the Download section.

Step numbers **continue from Module 2A**, which covers Steps 1–5. This module starts at Step 6.

### Setup code

The notebook runs in a fresh kernel. Five setup cells (S1–S5) copy all the tools from Module 2A, so the notebook stands on its own. One important change is in S3: all position-related code moves into two functions, `absolute_position(model, T, device)` for the vector added to the token embedding, and `attention_core(attn, q, k, v)` for the core of attention. Python looks up a function by name when it is called, so when Step 6, 7, or 8 redefines one of these functions, every model created afterwards uses the new version without any change to the `GPT` class.

Cell S5 loads `ckpt/modul2_learned.pt` and evaluates it. The result is a val loss of 2.9932 and a bpb of 1.3027, identical to Module 2A to four decimals (Measured). So the code in this notebook behaves exactly like Module 2A, and every comparison in this module is fair.

The code of the five setup cells:

??? example "Setup code S1: measuring tools from Module 0"

    ```python
    # ═══ Setup 1: alat ukur (Modul 0) ═══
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

    # log ke CSV yang SAMA dengan Modul 2A → semua metode posisi ada di satu tabel
    LOG = "results/modul2.csv"
    def log_result(row, path=LOG):
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru: w.writeheader()
            w.writerow(row)

    print(sys.executable, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
    ```

??? example "Setup code S2: tokenizer and data"

    ```python
    # ═══ Setup 2: tokenizer dan data (Modul 2A langkah 1–2) ═══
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

??? example "Setup code S3: the GPT model with absolute_position and attention_core"

    ```python
    # ═══ Setup 3: model GPT (Modul 2A langkah 3–4) ═══
    # Isi kelasnya sama dengan Modul 2A. Bedanya: semua yang berhubungan dengan POSISI dipindah
    # ke 2 fungsi terpisah, supaya di Bagian B cukup fungsi ini yang ditulis ulang:
    #   absolute_position(model, T, device) → vektor posisi yang DITAMBAHKAN ke embedding token
    #                                       (learned, dan nanti sinusoidal di langkah 6)
    #   attention_core(attn, q, k, v)   → inti attention; nanti RoPE (langkah 7) dan
    #                                       ALiBi (langkah 8) bekerja di sini
    # `pos` dari config diteruskan GPT → Block → CausalSelfAttention supaya attention tahu metodenya.
    from dataclasses import dataclass

    def absolute_position(model, T, device):
        if model.cfg.pos == "learned":
            return model.wpe(torch.arange(T, device=device))       # [T, 384]
        return 0                                                    # metode lain: belum ada / tidak menambah

    def attention_core(attn, q, k, v):
        # q, k, v : [B, 6, T, 64] → y : [B, 6, T, 64]
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    @dataclass
    class GPTConfig:
        vocab_size: int = VOCAB_SIZE    # 4001
        block_size: int = BLOCK_SIZE    # 256
        n_layer: int = 6
        n_head: int = 6
        n_embd: int = 384
        pos: str = "learned"            # cara memberi informasi posisi

    class CausalSelfAttention(nn.Module):
        def __init__(self, n_embd, n_head, block_size, pos="learned"):
            super().__init__()
            self.n_head, self.pos = n_head, pos
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

        def forward(self, x):
            B, T, C = x.shape
            q, k, v = self.c_attn(x).split(C, dim=2)
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # [B, h, T, 64]
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            y = attention_core(self, q, k, v)                                 # [B, h, T, 64]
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
        def __init__(self, n_embd, n_head, block_size, pos="learned"):
            super().__init__()
            self.ln_1 = nn.LayerNorm(n_embd, bias=False)
            self.attn = CausalSelfAttention(n_embd, n_head, block_size, pos)
            self.ln_2 = nn.LayerNorm(n_embd, bias=False)
            self.mlp = MLP(n_embd)
        def forward(self, x):
            x = x + self.attn(self.ln_1(x))        # residual + attention
            x = x + self.mlp(self.ln_2(x))         # residual + MLP
            return x

    class GPT(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            if cfg.pos == "learned":
                self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
            self.h = nn.ModuleList([Block(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.pos)
                                    for _ in range(cfg.n_layer)])
            self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight                     # weight tying
            self.apply(self._init_weights)
            for nama, p in self.named_parameters():
                if nama.endswith("c_proj.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        def _init_weights(self, m):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx, targets=None):
            B, T = idx.shape
            x = self.wte(idx) + absolute_position(self, T, idx.device)   # [B, T, 384]
            for block in self.h:
                x = block(x)
            logits = self.lm_head(self.ln_f(x))
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    count_params = lambda m: sum(p.numel() for p in m.parameters())
    print(f"GPT learned: {count_params(GPT(GPTConfig())):,} parameter")
    ```

??? example "Setup code S4: training, evaluate, and generate"

    ```python
    # ═══ Setup 4: training, evaluate, generate (Modul 2A langkah 5) ═══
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
    ```

??? example "Setup code S5: check the learned checkpoint"

    ```python
    # ═══ Setup 5: cek apakah checkpoint learned dari Modul 2A harus memberi angka yang sama ═══
    model_learned = load_ckpt("ckpt/modul2_learned.pt")
    vl, bpb = evaluate(model_learned)
    print(f"learned (dari ckpt): val_loss {vl:.4f} | bpb {bpb:.4f}   ← Modul 2A: 2.9932 | 1.3027")

    # ── Hasil yang sudah tercatat di results/modul2.csv ──
    print()
    print(pd.read_csv(LOG)[["nama", "pos", "steps", "val_loss", "bpb", "tok_per_s", "peak_mb", "menit"]])
    ```

## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 6 | Is position from the sinusoidal formula as good as a learned table? | yes: sinusoidal 3.000, learned 2.993 |
| 7 | How does RoPE make the attention score depend only on distance? | the same score (−4.9559) at positions 5, 50, 200, and 1,000; val loss 2.903 |
| 8 | How does ALiBi put a distance penalty straight into the score? | val loss 2.895, tied with RoPE |
| 9 | What happens on texts of 512 and 1,024 tokens? | sinusoidal (4.458) and RoPE (3.926) break at T = 1,024; ALiBi stays stable (2.790) |
| 10 | Can RoPE be fixed without training again? | yes, with YaRN: loss at positions 256 and above drops from 4.277 to 2.844 |
| 11 | Does ALiBi really read distant tokens? | no: at distance 900 ALiBi fails to copy (2.955 against 2.953 without a copy); RoPE + YaRN still can (2.651) |
| 12 | Which method do we pick, and why? | RoPE with a planned context length strategy |

!!! note "Number labels"
    Every number carries a label for where it comes from: **Measured** (produced by running this notebook or Module 2A), **Formula** (computed from a formula), **Estimate** (a rough guess), and **Literature** (from a paper or model documentation). The full explanation is on the [home page](../index.md).

## Glossary

Technical terms are kept in English because that is how they appear in papers, code, and documentation.

| Term | Meaning | Example in this module |
|---|---|---|
| Token, position | A token is a piece of text produced by the tokenizer. Position is the token's index inside the chunk, starting at 0. | the first token is at position 0 |
| Chunk, context length | A chunk is a piece of text T tokens long. Context length is the maximum number of tokens the model reads at once. | 256 tokens during training |
| Training length, test length | The chunk length when the model is trained and when it is tested. In Step 9 the two are made different on purpose. | train 256, test 512 and 1,024 |
| Embedding | A vector of numbers that stands for a token, taken from the `wte` table. | one token becomes 384 numbers |
| Positional encoding | Any way of giving the model information about token order. | learned, sinusoidal, RoPE, ALiBi |
| Absolute position | Each token gets a vector based on its position number; the model has to infer distance by itself. | learned, sinusoidal |
| Relative position | Only the distance between tokens enters the computation. | RoPE, ALiBi |
| Learned positional embedding | A position table with one vector per position, whose values are changed by training. | the `wpe` table [256, 384], 98,304 numbers |
| Sinusoidal | Position vectors computed from a sin and cos formula with a different frequency in each pair of dimensions. | the `sinusoidal()` function |
| Frequency, period | Frequency: how many radians the angle grows each time the position goes up by one. Period: the number of tokens until the angle completes a full turn (2π radians), which is 2π / frequency. | 1 rad/token, period 6.3 tokens |
| Radian | A unit of angle. One full turn = 2π ≈ 6.283 radians. | |
| Base | The number in the sinusoidal and RoPE frequency formula that sets how slowly the last pair of dimensions turns. | 10,000 |
| Query, key, value (q, k, v) | Three vectors per token in attention. The score q·k decides how much attention is paid; v is the content that is taken. | `[B, 6, T, 64]` |
| Head, head_dim | Attention is split into several parallel heads; head_dim is the vector size per head. | 6 heads × 64 |
| Dot product, cosine similarity | The dot product is the sum of the element-wise products of two vectors. Cosine similarity is the dot product after both vectors are normalised, from −1 to 1. | similarity of positions 0 and 1: 0.973 |
| RoPE (Rotary Position Embedding) | A position method that rotates q and k according to their position, in every layer, before the score is computed. | Step 7 |
| Rotation | Turning a 2-dimensional vector by some angle. The vector's length does not change, only its direction. | `rotate2d()` |
| ALiBi (Attention with Linear Biases) | A position method that subtracts slope × distance from the attention score. | Step 8 |
| Bias, slope | A bias is a number added to the score before softmax. The slope is the size of the penalty per token of distance, different for each head and not learned. | slopes 0.5 to 0.0039 |
| Softmax, attention weight | Softmax turns a row of scores into positive weights that sum to 1; the results are called attention weights. | |
| Causal mask | The rule that a token may only see tokens at the same or earlier positions; future tokens get a score of −inf. | `is_causal=True` |
| Flash attention | A fast, memory-saving way to compute attention on the GPU, through `F.scaled_dot_product_attention`. | |
| Logits | The model's raw score for every token in the vocabulary, before softmax. | `[B, T, 4001]` |
| Loss, val loss | Loss (cross-entropy) measures how wrong the next-token guess is. Val loss is computed on the validation data. | 2.993 |
| Bits per byte (bpb) | Loss in bits for each byte of the original text: val loss / ln 2 / bytes per token. | 1.303 |
| Unigram loss | The loss of a model that only knows how often each token occurs, without context. | 6.901 (Module 2A) |
| Loss per position | The average loss at position 0, position 1, and so on inside the chunk. | Step 9 |
| Extrapolation | Using a model on texts longer than the training length. | train 256, test 1,024 |
| Interpolation | New positions are mapped back into the range of positions seen during training. | Position Interpolation, YaRN |
| YaRN | A technique that changes the RoPE frequencies so the model can read longer texts, without changing any weights. | Step 10 |
| Factor s, mscale | s is the ratio of the target length to the training length. mscale is the multiplier on cos and sin in YaRN. | s = 4, mscale 1.1386 |
| Copy test | A synthetic test: a piece of text is repeated after a distance of D tokens. A model that can see that far back predicts the copy with low loss. | Step 11 |
| Sliding window | Reading a long text by cutting it into pieces of 256 tokens. In this notebook the chunks do not overlap. | Step 9 |
| Checkpoint | A file holding all model weights and the model config. | `ckpt/modul2_rope.pt` |
| Weight, parameter | The numbers inside the model that the optimizer changes during training. | 12,256,512 parameters |
| Gradient, `grad_norm` | A gradient is the direction and size of the change for each weight; `grad_norm` measures the overall size of the gradient. | 0.37 |
| Step | One weight update. | 3,000 steps |
| Activation | An intermediate result inside the model during the forward pass; kept to compute gradients. | |
| Peak memory, throughput | Peak memory is the highest GPU memory use. Throughput is the number of tokens processed per second. | 1,491 MB; 134,002 tok/s |
| Standard deviation (std), variance | A measure of how spread out numbers are around their mean. Variance = std². | sinusoidal std 0.638 |
| LayerNorm | An operation that normalises each token vector. | |
| Cache | A stored result so that it is not computed again. | `_rope_cache` |
| Seed | The starting number of the random number generator; the same seed gives the same random sequence. | seed 42 |
| Rounding | Rounding error, because a number format only stores a limited number of digits. | a difference of 0.0001 at position 1,000 |

## Step 6: sinusoidal

**Concept.** The learned model stores one vector of 384 numbers for each position 0 to 255, and the values are learned. The sinusoidal method from the original Transformer paper replaces it with a fixed formula:

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

*pos* is the position number, *d* = 384 is the number of dimensions, and *i* is the index of the dimension pair (0 to 191). Even columns hold sin, odd columns hold cos with the same frequency. Each (sin, cos) pair can be pictured as a clock hand turning at its own speed. The first pair turns 1 radian per token, like a second hand, so it separates neighbouring positions. The last pair turns very slowly, so it separates positions that are far apart. The table has no parameters, so the 98,304 numbers of the `wpe` table disappear from the model.

### The sinusoidal table and its periods

**Experiment.** The function `sinusoidal(T, d)` computes the `[256, 384]` table in one go, and the periods of a few dimensions are printed.

??? example "Code for step 6: the sinusoidal function and its periods"

    ```python
    # ── sinusoidal(T, d): tabel posisi [T, d] dari RUMUS, tanpa parameter ──
    #   pos   : [T, 1]   nomor posisi 0, 1, 2, ..., T-1
    #   i     : [d/2]    nomor dimensi genap 0, 2, 4, ..., 382
    #   freq  : [d/2]    speed putar tiap pasangan dimensi = 1 / 10000^(i/d)
    #                    dimensi 0: 1 radian per token (cepat) … dimensi 382: 0,0001 radian per token (lambat)
    #   sudut : [T, d/2] pos × freq
    #   pe    : [T, d]   kolom genap = sin(sudut), kolom ganjil = cos(sudut)
    def sinusoidal(T, d, base=10000.0):
        pos = torch.arange(T, dtype=torch.float32)[:, None]
        i = torch.arange(0, d, 2, dtype=torch.float32)
        freq = 1.0 / base ** (i / d)
        sudut = pos * freq
        pe = torch.zeros(T, d)
        pe[:, 0::2] = torch.sin(sudut)
        pe[:, 1::2] = torch.cos(sudut)
        return pe

    N_EMBD = 384
    pe = sinusoidal(256, N_EMBD)
    print("pe:", tuple(pe.shape), "| parameter: 0 (tidak ada yang dipelajari)")

    # ── 1. Isi tabel: 4 posisi pertama, 6 dimensi pertama ──
    print("\n         dim0    dim1    dim2    dim3    dim4    dim5")
    for p in range(4):
        print(f"posisi {p}:", "  ".join(f"{v:+.3f}" for v in pe[p, :6].tolist()))

    # ── 2. Panjang gelombang tiap pasangan dimensi: setelah berapa token polanya berulang ──
    #   panjang = 2π / freq
    for i in [0, 60, 120, 200, 382]:
        freq = 1.0 / 10000 ** (i / N_EMBD)
        print(f"dimensi {i:3}: berulang setiap {2 * math.pi / freq:10,.1f} token")

    # ── 3. Gambar: (kiri) tabel penuh sebagai heatmap, (kanan) 4 dimensi sebagai gelombang, 128 posisi pertama ──
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    ax[0].imshow(pe.T, aspect="auto", cmap="RdBu", vmin=-1, vmax=1)
    ax[0].set_xlabel("posisi"); ax[0].set_ylabel("dimensi"); ax[0].set_title("sinusoidal [256 posisi × 384 dimensi]")
    for dim in [0, 60, 120, 200]:                       # dari cepat ke lambat
        ax[1].plot(pe[:128, dim], label=f"dim {dim}")
    ax[1].set_xlabel("posisi (0–127)"); ax[1].set_title("satu dimensi = satu gelombang"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.show()
    ```

**Result (Measured).**

| Position | dim0 | dim1 | dim2 | dim3 |
|---|---|---|---|---|
| 0 | +0.000 | +1.000 | +0.000 | +1.000 |
| 1 | +0.841 | +0.540 | +0.815 | +0.579 |
| 2 | +0.909 | −0.416 | +0.944 | −0.329 |

| Dimension | 0 | 60 | 120 | 200 | 382 |
|---|---|---|---|---|---|
| Period | 6.3 tokens | 26.5 tokens | 111.7 tokens | 761.2 tokens | 59,888.9 tokens |

**How to read the result:**

- Position 0 is always (0, 1, 0, 1, ...) because sin 0 = 0 and cos 0 = 1. Position 1 in dim0 is sin(1) = 0.841.
- In dim2 the frequency is 1 / 10000^(2/384) = 0.953 radians per token, so the value is sin(0.953) = 0.815 (Formula). The second pair turns slightly more slowly.
- The period of dim0 is 2π / 1 = 6.3 tokens, while dim382 is almost 60,000 tokens. Dimensions from about 250 upwards barely change across 256 positions, because their periods are much longer than 256.

### Three properties of sinusoidal

**Concept.** Three properties make this formula suitable for positions: every position is unique; the further apart two positions are, the less similar they are; and the dot product of two position vectors depends only on their distance. The last property comes from a trigonometric identity for one pair with frequency $\omega$:

$$\sin(\omega p)\sin(\omega(p+k)) + \cos(\omega p)\cos(\omega(p+k)) = \cos(\omega k)$$

The result depends only on the distance $k$, not on the location $p$.

**Experiment.** The Euclidean distance between every pair of positions is computed, then `pe[p] · pe[p+5]` for several *p* on a table of 2,000 positions, and the cosine similarity between position 0 and position *k*.

??? example "Code for step 6: three properties of sinusoidal"

    ```python
    # ── Sifat 1: setiap posisi punya vektor yang berbeda ──
    #   jarak : [256, 256] jarak Euclid antar semua pasangan posisi
    jarak = torch.cdist(pe, pe)
    jarak.fill_diagonal_(float("inf"))
    print(f"jarak terkecil antara 2 posisi berbeda: {jarak.min():.3f}  (> 0 → tidak ada yang kembar)")

    # ── Sifat 2: kemiripan hanya bergantung pada JARAK antar posisi, bukan letaknya ──
    #   pe[p] · pe[p + k] = Σ cos(freq × k)  → sama untuk semua p
    pe_panjang = sinusoidal(2000, N_EMBD)      # rumus bisa dihitung untuk posisi berapa pun
    print("\ndot product pe[p] · pe[p + 5]:")
    for p in [0, 50, 200, 1000]:
        print(f"  p = {p:4}: {(pe_panjang[p] @ pe_panjang[p + 5]).item():.3f}")

    # ── Sifat 3: makin jauh, makin tidak mirip ──
    #   cos[k] : kemiripan posisi 0 dengan posisi k
    cos = F.cosine_similarity(pe_panjang[:1], pe_panjang, dim=-1)
    for k in [0, 1, 2, 5, 10, 50, 100, 500]:
        print(f"mirip(posisi 0, posisi {k:3}) = {cos[k]:+.3f}")

    # ── Gambar: kemiripan antar semua posisi (0..255) ──
    #   diagonal = 1 (dirinya sendiri); pita terang di sekitar diagonal = posisi berdekatan mirip
    pn = F.normalize(pe, dim=-1)
    plt.figure(figsize=(4.5, 4))
    plt.imshow(pn @ pn.T, cmap="viridis"); plt.colorbar()
    plt.title("cosine antar posisi (sinusoidal)"); plt.xlabel("posisi"); plt.ylabel("posisi")
    plt.show()
    ```

**Result (Measured).** The smallest distance between two different positions is 3.235, so no two positions are identical. `pe[p] · pe[p+5]` = 142.116 for p = 0, 50, 200, and 1,000.

| k | 0 | 1 | 2 | 5 | 10 | 50 | 100 | 500 |
|---|---|---|---|---|---|---|---|---|
| Cosine similarity of position 0 and position k | 1.000 | 0.973 | 0.904 | 0.740 | 0.678 | 0.512 | 0.439 | 0.277 |

**How to read the result:** the same 142.116 at all four locations shows that the dot product depends only on distance. Position 1,000 can be computed, even though the model will only be trained up to position 255. Similarity falls slowly and is still 0.277 at distance 500, because the slow dimensions are almost constant and keep all positions somewhat alike.

### Plugging in sinusoidal at the right scale

**Concept.** The position vector is added to the token embedding, so the two must be of comparable size. Token embeddings are initialised with std 0.02 (the GPT-2 scheme), while sinusoidal values range from −1 to 1. If the position std is about 32 times the token std, its variance is 32² ≈ 1,024 times larger, so about 1,024 / 1,025 = 99.9% of the input vector is position (Formula). The fix: multiply the sinusoidal table by `SKALA_SIN` = 0.02 / sinusoidal std. The original Transformer paper solved the same problem by multiplying the token embedding by √d.

**Experiment.** `absolute_position()` is redefined with a `"sinusoidal"` branch: the cached table is multiplied by `SKALA_SIN`. A sinusoidal model is created, and its parameter count and initial loss are printed.

??? example "Code for step 6: SKALA_SIN and the sinusoidal branch in absolute_position"

    ```python
    # ── 1. Skala: samakan std posisi dengan std embedding token ──
    #   embedding token diinisialisasi N(0; 0,02) → std 0,02
    #   sinusoidal bernilai −1..1 → std ±0,707, yaitu ±35× lebih besar
    #   SKALA_SIN : pengali supaya std sinusoidal juga 0,02
    SKALA_SIN = 0.02 / sinusoidal(256, N_EMBD).std().item()
    print(f"std sinusoidal = {sinusoidal(256, N_EMBD).std():.3f} | SKALA_SIN = {SKALA_SIN:.4f}")

    # ── 2. Cache: tabel cukup dihitung SEKALI per (T, device), lalu dipakai ulang ──
    _cache_pe = {}
    def sinusoidal_cached(T, d, device):
        kunci = (T, d, str(device))
        if kunci not in _cache_pe:
            _cache_pe[kunci] = sinusoidal(T, d).to(device)
        return _cache_pe[kunci]

    # ── 3. Tulis ulang absolute_position(): tambah cabang "sinusoidal" ──
    #   GPT.forward() memanggil fungsi ini → tidak ada kelas yang perlu diubah
    #   (bagian "learned" sama persis dengan Setup 3)
    def absolute_position(model, T, device):
        if model.cfg.pos == "learned":
            return model.wpe(torch.arange(T, device=device))
        if model.cfg.pos == "sinusoidal":
            return SKALA_SIN * sinusoidal_cached(T, model.cfg.n_embd, device)    # [T, 384], bukan parameter
        return 0

    # ── 4. Cek: jumlah parameter dan loss awal ──
    set_seed(42)
    m_sin = GPT(GPTConfig(pos="sinusoidal")).to(device)
    xb, yb = get_batch("train")
    with torch.no_grad():
        _, loss0 = m_sin(xb, yb)
    print(f"parameter learned    : {count_params(GPT(GPTConfig(pos='learned'))):,}")
    print(f"parameter sinusoidal : {count_params(m_sin):,}   (tanpa wpe: −{256 * N_EMBD:,})")
    print(f"loss awal sinusoidal : {loss0.item():.3f}   (≈ ln 4001 = {math.log(VOCAB_SIZE):.3f})")
    del m_sin
    ```

**Result (Measured).**

| Measure | Value |
|---|---|
| sinusoidal std | 0.638 |
| `SKALA_SIN` | 0.0314 |
| learned parameters | 12,256,512 |
| sinusoidal parameters | 12,158,208 (98,304 fewer, the `wpe` table) |
| sinusoidal initial loss | 8.364 |

**How to read the result:** the position std of 0.638 is about 32 times the token std (0.638 / 0.02 = 31.9; Formula). The initial loss of 8.364 is close to ln 4,001 = 8.294, the loss of a model that gives every token the same probability. The measured std is lower than the std of a pure sine wave (0.707), because the slow dimensions are almost constant across 256 positions.

### Experiment: how much the scale matters

**Experiment.** Two sinusoidal models are trained for 600 steps each: one with the original formula (×1), one with `SKALA_SIN` (×0.031). Val loss is measured every 100 steps on 20 validation batches. The results are not written to the CSV.

??? example "Code for step 6: the 600-step scale experiment"

    ```python
    # ── Eksperimen skala: 600 step, rumus asli (×1) vs diskalakan (×SKALA_SIN) ──
    #   Hanya untuk melihat arah awal training; tidak disimpan ke CSV.
    #   skala_benar : disimpan dulu supaya bisa dikembalikan setelah eksperimen
    skala_benar = SKALA_SIN
    curves = {}
    for nama_s, s in [("×1 (rumus asli)", 1.0), (f"×{skala_benar:.3f}", skala_benar)]:
        SKALA_SIN = s
        print(f"\n=== sinusoidal {nama_s} ===")
        m, riw, _ = train_model(GPTConfig(pos="sinusoidal"), nama="scale_test", max_steps=600, eval_every=100, log_every=200)
        curves[nama_s] = riw
        del m; torch.cuda.empty_cache()
    SKALA_SIN = skala_benar                      # kembalikan ke skala yang benar

    plt.figure(figsize=(6.5, 3.2))
    for nama_s, riw in curves.items():
        plt.plot(riw["val_step"], riw["val_loss"], "o-", label=nama_s)
    plt.axhline(6.901, color="gray", ls="--", label="unigram 6,90")
    plt.xlabel("step"); plt.ylabel("val loss"); plt.legend(); plt.grid(alpha=0.3)
    plt.title("sinusoidal: pengaruh skala (600 step)"); plt.show()
    ```

**Result (Measured).**

| Step | ×1 (original formula) | ×0.031 |
|---|---|---|
| 100 | 6.910 | 5.841 |
| 300 | 6.912 | 4.596 |
| 500 | 6.906 | 4.245 |
| 599 | 6.901 | 4.139 |
| full validation data, final | 6.918 (bpb 3.011) | 4.054 (bpb 1.764) |

**How to read the result:**

- The original formula gets stuck at 6.9, the same as the unigram loss (6.901). The ×1 model only learns word frequencies and does not use context, because the token information in the input is drowned out by position.
- The `grad_norm` of the ×1 model is about 0.26–0.37, while the ×0.031 model is about 0.83–1.17 (Measured). Small gradients are a sign that the signal to the token embedding is very weak.

!!! warning "Common pitfall: scale"
    Using the formula from the paper is not enough. The sinusoidal scale has to match the rest of the model, here the embedding initialisation of 0.02. A mistake like this raises no error; the only sign is a loss curve stuck at the unigram level.

### Full training and comparison with learned

**Experiment.** Exactly the same `train_model()` as in Module 2A (3,000 steps, seed 42) runs with `pos="sinusoidal"`. The checkpoint is saved to `ckpt/modul2_sinusoidal.pt`. Then the similarity between positions in the trained `wpe` table (the learned model) is compared with the sinusoidal formula.

??? example "Code for step 6: full sinusoidal training"

    ```python
    # ── Training penuh: sinusoidal (skala benar), setting SAMA PERSIS dengan learned ──
    model_sin, riwayat_sin, hasil_sin = train_model(GPTConfig(pos="sinusoidal"), nama="sinusoidal")
    log_result(hasil_sin)
    os.makedirs("ckpt", exist_ok=True)
    torch.save({"cfg": model_sin.cfg.__dict__, "state": model_sin.state_dict()}, "ckpt/modul2_sinusoidal.pt")
    print("tersimpan: ckpt/modul2_sinusoidal.pt")
    ```

??? example "Code for step 6: results table, generate, and similarity of the wpe table"

    ```python
    # ── 1. Tabel hasil: semua run yang tercatat ──
    print(pd.read_csv(LOG)[["nama", "pos", "steps", "val_loss", "bpb", "tok_per_s", "peak_mb", "menit"]].to_string(index=False))

    # ── 2. Generate dengan prompt yang sama seperti Modul 2A ──
    for prompt in ["Pembangkit listrik tenaga uap", "Pada tahun 1945,"]:
        print("─" * 70)
        print(generate(model_sin, prompt))

    # ── 3. Apa yang dipelajari tabel wpe di model learned? Bandingkan dengan sinusoidal ──
    #   kemiripan (cosine) antar semua posisi 0..255
    #   kiri : wpe hasil training (Modul 2A)   kanan : rumus sinusoidal
    wpe = F.normalize(model_learned.wpe.weight.detach().float(), dim=-1)
    sin_n = F.normalize(sinusoidal(256, N_EMBD), dim=-1).to(device)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, M, judul in [(ax[0], wpe @ wpe.T, "learned (hasil training)"), (ax[1], sin_n @ sin_n.T, "sinusoidal (rumus)")]:
        im = a.imshow(M.cpu(), cmap="viridis", vmin=-0.2, vmax=1); a.set_title(judul); a.set_xlabel("posisi")
    ax[0].set_ylabel("posisi"); fig.colorbar(im, ax=ax); plt.show()

    for k in [1, 5, 20, 100]:
        print(f"mirip(posisi 10, posisi {10 + k:3}): learned {(wpe[10] @ wpe[10 + k]).item():+.3f} | "
              f"sinusoidal {(sin_n[10] @ sin_n[10 + k]).item():+.3f}")
    ```

**Result (Measured).**

| | learned | sinusoidal |
|---|---|---|
| val loss | 2.9932 | 3.0000 |
| bpb | 1.3027 | 1.3056 |
| val loss at step 1,000 (20 batches) | 3.832 | 3.724 |
| throughput | 114,247 tok/s | 134,002 tok/s |
| peak memory | 1,313 MB | 1,286 MB |
| time | 3.6 minutes | 3.1 minutes |

| Similarity of position 10 with position | 11 | 15 | 30 | 110 |
|---|---|---|---|---|
| learned (trained table) | +0.222 | +0.179 | +0.107 | −0.042 |
| sinusoidal | +0.973 | +0.740 | +0.615 | +0.439 |

**How to read the result:**

- The quality is the same. The val loss difference is 3.0000 − 2.9932 = 0.007, far below the tie threshold of about 0.02 for one seed. For a context length of 256, position does not need to be learned: a fixed formula works just as well, with 98,304 fewer parameters.
- The learned table looks nothing like a wave: neighbouring positions are only 0.22 alike. The model does not need smooth position vectors; it only needs positions it can tell apart, and the query and key weights learn how to use them.
- Speed cannot be compared from this table. Learned was trained in the Module 2A kernel, which holds many other tensors, and sinusoidal in a fresh kernel. A fair side-by-side speed comparison is measured in Step 8.
- Both are tested at 256 tokens. Sinusoidal can compute position 1,000, but the model never saw that vector during training. Step 9 tests whether the model still works at 512 and 1,024 tokens.

## Step 7: RoPE (Rotary Position Embedding)

**Concept.** In learned and sinusoidal, the position vector *p* is added to the token vector *x* once at the start. The attention score between the tokens at positions *m* and *n* then mixes content and position:

$$(x_m + p_m)W_q \cdot (x_n + p_n)W_k = x_m W_q \cdot x_n W_k + x_m W_q \cdot p_n W_k + p_m W_q \cdot x_n W_k + p_m W_q \cdot p_n W_k$$

These terms depend on the absolute positions *m* and *n*, not only on their distance, and the model has to learn to separate them by itself. Position information also enters only at the first layer.

RoPE (Su et al., 2021) adds nothing to `x`. In every layer, just before the score is computed, the q of the token at position *m* is rotated by *m* × θ and the k of the token at position *n* is rotated by *n* × θ. The dot product of two rotated vectors depends only on the difference of their angles:

$$\text{score}(m, n) = (R_{m\theta}\, q) \cdot (R_{n\theta}\, k) = q \cdot R_{(n-m)\theta}\, k$$

$R$ with some angle means "rotate by that angle". A numeric example (Formula): with θ = 0.3 radians per position, q at position 5 is rotated 1.5 radians and k at position 3 is rotated 0.9 radians, so the angle between them changes by 0.6 radians. If both move to positions 100 and 98, both rotate much further, but the difference stays 0.6 radians and the dot product is the same.

<div class="viz" data-viz="rope"></div>

### 2-dimensional rotation

**Experiment.** The function `rotate2d(v, a)` turns the vector (v0, v1) into (v0·cos *a* − v1·sin *a*, v0·sin *a* + v1·cos *a*). With q = (1, 2) and k = (3, 1), the score q·k is computed after q is rotated by position *m* and k by position *n*.

??? example "Code for step 7: 2-dimensional rotation"

    ```python
    # ── Rotasi 2D: memutar vektor v = (v0, v1) sebesar sudut a (radian) ──
    #   rumus:  (v0·cos a − v1·sin a,  v0·sin a + v1·cos a)
    #   memutar tidak mengubah PANJANG vektor, hanya ARAH-nya
    def rotate2d(v, a):
        c, s = math.cos(a), math.sin(a)
        return torch.tensor([v[0] * c - v[1] * s, v[0] * s + v[1] * c])

    q2 = torch.tensor([1.0, 2.0])     # "query" 2 dimensi
    k2 = torch.tensor([3.0, 1.0])     # "key" 2 dimensi
    theta = 0.3                       # sudut per posisi: token di posisi m diputar m × 0,3 radian

    print(f"panjang q: {q2.norm():.4f} → setelah diputar 1,234 rad: {rotate2d(q2, 1.234).norm():.4f}")
    print(f"q·k tanpa posisi: {(q2 @ k2).item():.4f}\n")

    # ── q di posisi m, k di posisi n: putar q sebesar m·θ dan k sebesar n·θ, lalu dot product ──
    #   tiga baris pertama jaraknya sama (2) tetapi letaknya berbeda
    for m, n in [(5, 3), (10, 8), (100, 98), (7, 3)]:
        skor = rotate2d(q2, m * theta) @ rotate2d(k2, n * theta)
        print(f"q di posisi {m:3}, k di posisi {n:3} (jarak {m - n}): skor = {skor.item():+.4f}")
    ```

**Result (Measured).** The length of q stays 2.2361 (= √5) after a rotation of 1.234 radians. The score without position is 1 × 3 + 2 × 1 = 5.

| Position of q | Position of k | Distance | Score |
|---|---|---|---|
| 5 | 3 | 2 | +1.3035 |
| 10 | 8 | 2 | +1.3035 |
| 100 | 98 | 2 | +1.3035 |
| 7 | 3 | 4 | −2.8484 |

**How to read the result:** the vector length does not change, so the content information in q and k stays intact. Distance 2 gives the same score at position 5, 10, or 100; distance 4 gives a different score. The score carries distance information, and only distance.

### RoPE for 64 dimensions

**Concept.** Each head has q and k of size 64. RoPE splits them into 32 pairs, and each pair turns at a different speed, like the sinusoidal clock hands. The frequency of pair *i* is 1 / 10000^(2i/64). This code pairs element *i* with element *i* + 32, as in the Hugging Face Llama implementation; the original paper pairs neighbouring elements. Both are equivalent because the order of dimensions is just a convention. The computation runs in float32, because the angles for large positions need better precision than bf16.

**Experiment.** `rope_cos_sin()` computes the cos and sin table per position and pair, `apply_rope()` rotates q or k, and three checks run on a random tensor of 8 positions × 64 dimensions: the vector length does not change, position 0 does not change, and position 1 does change.

??? example "Code for step 7: rope_cos_sin and apply_rope"

    ```python
    HEAD_DIM = 384 // 6        # 64: RoPE bekerja per head
    ROPE_BASE = 10000.0        # sama dengan sinusoidal

    # ── 1. Tabel cos dan sin untuk setiap (posisi, pasangan dimensi) ──
    #   freq  : [32]      speed putar tiap pasangan, 1 / 10000^(2i/64), i = 0..31
    #   pos   : [T]       posisi mulai, mulai+1, ..., mulai+T−1
    #   sudut : [T, 32]   pos × freq
    #   hasil : cos, sin masing-masing [T, 32], disimpan di cache
    #   mulai : posisi pertama (biasanya 0; dipakai untuk eksperimen "geser" di 7d)
    _rope_cache = {}
    def rope_cos_sin(T, hd, device, mulai=0):
        kunci = (T, hd, str(device), mulai)
        if kunci not in _rope_cache:
            freq = 1.0 / ROPE_BASE ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
            pos = torch.arange(mulai, mulai + T, dtype=torch.float32)
            sudut = pos[:, None] * freq[None, :]
            _rope_cache[kunci] = (sudut.cos().to(device), sudut.sin().to(device))
        return _rope_cache[kunci]

    # ── 2. Terapkan rotasi ke q atau k ──
    #   x   : [..., T, 64]. 64 angka dibagi 2 bagian: x1 = angka 0–31, x2 = angka 32–63
    #         pasangan yang diputar bersama: (x1[i], x2[i]) → 32 rotasi 2D, masing-masing dengan freq[i]
    #   rumus sama dengan rotate2d di 7a, dikerjakan untuk semua posisi dan pasangan sekaligus
    #   dihitung dalam float32 lalu dikembalikan ke dtype asal (bf16 saat training)
    def apply_rope(x, cos, sin):
        d2 = x.shape[-1] // 2
        xf = x.float()
        x1, x2 = xf[..., :d2], xf[..., d2:]
        hasil = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return hasil.to(x.dtype)

    # ── 3. Cek pada tensor acak: 8 posisi, 64 dimensi ──
    set_seed(0)
    xr = torch.randn(1, 1, 8, HEAD_DIM, device=device)        # [B=1, head=1, T=8, 64]
    cos, sin = rope_cos_sin(8, HEAD_DIM, device)
    xr_putar = apply_rope(xr, cos, sin)
    print("cos, sin:", tuple(cos.shape), "| xr:", tuple(xr.shape), "→", tuple(xr_putar.shape))
    print("panjang vektor tidak berubah   :", torch.allclose(xr.norm(dim=-1), xr_putar.norm(dim=-1), atol=1e-5))
    print("posisi 0 tidak berubah (sudut 0):", torch.equal(xr[0, 0, 0], xr_putar[0, 0, 0]))
    print("posisi 1 berubah                :", not torch.allclose(xr[0, 0, 1], xr_putar[0, 0, 1]))

    # ── 4. Speed putar: pasangan pertama cepat, pasangan terakhir sangat lambat ──
    for i in [0, 8, 16, 31]:
        f = 1.0 / ROPE_BASE ** (2 * i / HEAD_DIM)
        print(f"pasangan {i:2}: {f:.5f} rad/token → satu putaran penuh setiap {2 * math.pi / f:9,.0f} token")
    ```

**Result (Measured).** All three checks print `True`.

| Pair | Frequency | Period |
|---|---|---|
| 0 | 1.00000 rad/token | 6 tokens |
| 8 | 0.10000 rad/token | 63 tokens |
| 16 | 0.01000 rad/token | 628 tokens |
| 31 | 0.00013 rad/token | 47,117 tokens |

**How to read the result:** fast pairs separate tokens 1 or 2 positions back; slow pairs separate tokens 100 or 1,000 positions back. Large models use a base larger than 10,000; for example Llama 3 uses 500,000 and Qwen3 uses 1,000,000 (Literature), so the slowest pair turns far more slowly and contexts of hundreds of thousands of tokens can still be told apart.

### Numerical proof in 64 dimensions

**Experiment.** One random q and one random k of size 64 are placed at positions *m* and *n*. For the same distance (2) at different locations, the RoPE score is compared with the score of the additive method, (q + pe[m]) · (k + pe[n]), using the sinusoidal table.

??? example "Code for step 7: numerical proof in 64 dimensions"

    ```python
    # ── Bukti numerik di 64 dimensi: skor RoPE hanya bergantung pada JARAK ──
    #   q1, k1 : [64] satu query dan satu key acak (isi "makna"-nya tetap)
    #   Qr[m]  : q1 yang diletakkan di posisi m (diputar sesuai m),  [1100, 64]
    #   Kr[n]  : k1 yang diletakkan di posisi n,                     [1100, 64]
    #   score_rope(m, n) = Qr[m] · Kr[n]
    set_seed(0)
    L = 1100
    q1 = torch.randn(HEAD_DIM, device=device)
    k1 = torch.randn(HEAD_DIM, device=device)
    cos, sin = rope_cos_sin(L, HEAD_DIM, device)
    Qr = apply_rope(q1.expand(L, HEAD_DIM), cos, sin)
    Kr = apply_rope(k1.expand(L, HEAD_DIM), cos, sin)
    score_rope = lambda m, n: (Qr[m] @ Kr[n]).item()

    # Pembanding: cara absolut (posisi DITAMBAHKAN), memakai sinusoidal() dari Cell 6a
    #   score_added(m, n) = (q1 + pe[m]) · (k1 + pe[n])
    pe64 = sinusoidal(L, HEAD_DIM).to(device)
    score_added = lambda m, n: ((q1 + pe64[m]) @ (k1 + pe64[n])).item()

    print("1) jarak SAMA (2), letak berbeda:")
    print("   (m, n)       RoPE     ditambah")
    for m, n in [(5, 3), (50, 48), (200, 198), (1000, 998)]:
        print(f"   ({m:4},{n:4})  {score_rope(m, n):+8.4f}   {score_added(m, n):+8.4f}")

    print("\n2) RoPE, letak q tetap di 500, jarak berbeda:")
    for jarak in [0, 1, 2, 5, 20, 100, 400]:
        print(f"   jarak {jarak:3}: skor = {score_rope(500, 500 - jarak):+8.4f}")
    ```

**Result (Measured).**

| (*m*, *n*) | RoPE score | Additive score |
|---|---|---|
| (5, 3) | −4.9559 | +29.5415 |
| (50, 48) | −4.9559 | +40.1898 |
| (200, 198) | −4.9559 | +31.5535 |
| (1,000, 998) | −4.9560 | +29.5313 |

**How to read the result:** the RoPE score is −4.9559 at every location; at position 1,000 it differs by 0.0001 because of rounding of large angles in float32. The additive score moves from 29.5 to 40.2 even though the distance is the same, because the terms that mix content and position depend on *m* and *n* separately. The position information that reaches the RoPE score is purely relative.

### Plugging in RoPE and the shift experiment

**Concept.** Only q and k are rotated, not v: position should affect who gets attention, not the content that is carried. The rotation happens in every layer, and attention still uses `F.scaled_dot_product_attention` with `is_causal=True`, so the flash attention kernel can still be used. If the score depends only on distance, shifting the numbers of all positions (0–255 becomes 100–355) without changing the tokens should not change the output.

**Experiment.** `attention_core()` is redefined with a `"rope"` branch. The same RoPE model runs on the same batch twice, with the first position at 0 and at 100, and the largest difference in logits between the two runs is compared with the std of the logits.

??? example "Code for step 7: the rope branch in attention_core and the shift experiment"

    ```python
    # ── 1. Tulis ulang attention_core(): tambah cabang "rope" ──
    #   Untuk pos="rope": q dan k diputar sesuai posisinya, v TIDAK diputar, lalu attention biasa (flash).
    #   Dipanggil di SETIAP layer, jadi setiap layer menerima informasi posisi yang segar.
    #   ROPE_MULAI : posisi token pertama. Selalu 0, kecuali untuk eksperimen geser di bawah.
    ROPE_MULAI = 0

    def attention_core(attn, q, k, v):
        # q, k, v : [B, 6, T, 64]
        if attn.pos == "rope":
            T, hd = q.shape[-2], q.shape[-1]
            cos, sin = rope_cos_sin(T, hd, q.device, ROPE_MULAI)     # [T, 32] masing-masing
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # ── 2. Model RoPE: tidak ada wpe, tidak ada yang ditambahkan ke embedding ──
    #   absolute_position() mengembalikan 0 untuk pos="rope" (cabang terakhir)
    set_seed(42)
    m_rope = GPT(GPTConfig(pos="rope")).to(device)
    print(f"parameter rope       : {count_params(m_rope):,}   (sama dengan sinusoidal: RoPE juga tanpa parameter)")

    xb, yb = get_batch("train")
    with torch.no_grad():
        logits_0, loss_0 = m_rope(xb, yb)
    print(f"loss awal rope       : {loss_0.item():.3f}   (≈ ln 4001 = {math.log(VOCAB_SIZE):.3f})")

    # ── 3. Eksperimen geser: semua posisi +100 → output model harus TETAP SAMA ──
    #   Token sama, urutan sama, hanya nomor posisinya digeser (0..255 → 100..355).
    #   Karena skor RoPE hanya bergantung pada jarak, dan jarak tidak berubah, hasilnya harus sama.
    ROPE_MULAI = 100
    with torch.no_grad():
        logits_100, _ = m_rope(xb, yb)
    ROPE_MULAI = 0
    print(f"\nselisih maks logits (posisi mulai 0 vs 100): {(logits_0 - logits_100).abs().max().item():.1e}")
    print(f"skala logits (std)                         : {logits_0.std().item():.1e}")
    del m_rope, logits_0, logits_100; torch.cuda.empty_cache()
    ```

**Result (Measured).**

| Measure | Value |
|---|---|
| RoPE parameters | 12,158,208 |
| initial loss | 8.376 |
| largest logits difference, start position 0 and 100 | 2.9 × 10⁻⁶ |
| logits std | 0.39 |

**How to read the result:** the difference of 2.9 × 10⁻⁶ is about 134,000 times smaller than the scale of the logits (0.39 / 0.0000029; Formula), so it is only float32 rounding. Shifting all positions does not change the output. RoPE adds no parameters: what gets rotated is q and k, which are activations, not weights. Sinusoidal, RoPE, and ALiBi all have 12,158,208 parameters; learned has 12,256,512.

### Full training: RoPE

**Experiment.** Exactly the same `train_model()` (3,000 steps, seed 42) with `pos="rope"`. The checkpoint is saved to `ckpt/modul2_rope.pt`.

??? example "Code for step 7: full RoPE training"

    ```python
    # ── Training penuh: RoPE, setting SAMA PERSIS dengan learned dan sinusoidal ──
    model_rope, riwayat_rope, hasil_rope = train_model(GPTConfig(pos="rope"), nama="rope")
    log_result(hasil_rope)
    torch.save({"cfg": model_rope.cfg.__dict__, "state": model_rope.state_dict()}, "ckpt/modul2_rope.pt")
    print("tersimpan: ckpt/modul2_rope.pt")
    ```

??? example "Code for step 7: results table, val loss curve, and generate"

    ```python
    # ── 1. Tabel hasil semua run ──
    print(pd.read_csv(LOG)[["nama", "pos", "steps", "val_loss", "bpb", "tok_per_s", "peak_mb", "menit"]].to_string(index=False))

    # ── 2. Val loss curve: sinusoidal vs RoPE (kalau riwayat sinusoidal masih ada di kernel ini) ──
    plt.figure(figsize=(7, 3.5))
    if "riwayat_sin" in globals():
        plt.plot(riwayat_sin["val_step"], riwayat_sin["val_loss"], "o-", label="sinusoidal")
    plt.plot(riwayat_rope["val_step"], riwayat_rope["val_loss"], "o-", label="rope")
    plt.xlabel("step"); plt.ylabel("val loss (20 batch)"); plt.ylim(2.8, 5); plt.grid(alpha=0.3); plt.legend()
    plt.title("val loss selama training"); plt.show()

    # ── 3. Generate dengan prompt yang sama ──
    for prompt in ["Pembangkit listrik tenaga uap", "Pada tahun 1945,"]:
        print("─" * 70)
        print(generate(model_rope, prompt))
    ```

**Result (Measured).**

| Measure | RoPE | Sinusoidal | Learned |
|---|---|---|---|
| val loss at step 1,000 (20 batches) | 3.587 | 3.724 | 3.832 |
| val loss at step 2,000 (20 batches) | 3.096 | 3.215 | |
| val loss on the full validation data | 2.903 | 3.000 | 2.993 |
| bpb | 1.264 | 1.306 | 1.303 |
| throughput | 105,562 tok/s | 134,002 tok/s | 114,247 tok/s |
| peak memory | 1,491 MB | 1,286 MB | 1,313 MB |
| time | 3.9 minutes | 3.1 minutes | 3.6 minutes |

**How to read the result:**

- RoPE's val loss is 0.090 better than learned and 0.097 better than sinusoidal, about 13 times the gap between learned and sinusoidal (0.090 / 0.007; Formula).
- RoPE is ahead from early on: 3.587 at step 1,000, against 3.832 for learned. Distance information is already in the score, so the model does not have to discover it.
- RoPE's peak memory is 1,491 − 1,286 = 205 MB higher than sinusoidal. The float32 rotation in every layer keeps intermediate results for the backward pass. This cost is measured side by side in Step 8.

## Step 8: ALiBi (Attention with Linear Biases)

**Concept.** ALiBi (Press, Smith, and Lewis, 2021) uses no position vector and no rotation. The attention score is reduced directly in proportion to distance:

$$\text{score}(i, j) = \frac{q_i \cdot k_j}{\sqrt{64}} - m_h \times (i - j)$$

*i* is the token computing attention, *j* is the token being looked at, and *i* − *j* is the distance. $m_h$ is the **slope** for head *h*: fixed, not learned, and different for each head. The √64 divisor is not part of ALiBi; every attention method divides by √head_dim ([Module 2A](modul2a.md)). The further away a token is, the larger the score penalty. A head with a large slope attends only to the last few tokens; a head with a small slope can still look far back. The tendency to attend to nearby tokens is there from the start, whereas sinusoidal and RoPE have to learn it.

### Slopes per head

**Concept.** For a number of heads that is a power of 2, the ALiBi paper uses the geometric sequence $m_h = 2^{-8h/n}$ for *h* = 1 to *n*; for 8 heads that is 1/2, 1/4, down to 1/256. Our model has 6 heads, not a power of 2, so the official ALiBi implementation takes 4 slopes from the 4-head sequence and then adds 2 alternating slopes from the 8-head sequence.

**Experiment.** `alibi_slopes(6)` computes the slopes, then the penalty at distances 10, 100, and 255 is printed, along with the distance where the penalty reaches 1 (that is, 1 / slope). A penalty of 1 means the attention weight is multiplied by e⁻¹ ≈ 0.37 compared with a token at distance 0 with the same content score.

??? example "Code for step 8: slopes per head"

    ```python
    N_HEAD = 6

    # ── Slope ALiBi untuk setiap head ──
    #   n_head pangkat 2 (4, 8, 16, ...): m_h = 2^(−8h / n), h = 1..n   (paper ALiBi)
    #     contoh n = 8 → 1/2, 1/4, 1/8, ..., 1/256
    #   n_head bukan pangkat 2 (kita: 6): ambil slope untuk 4 head, lalu tambah 2 slope
    #     dari deret 8 head yang berselang-seling (cara implementasi resmi ALiBi)
    def alibi_slopes(n_head):
        def pow2_slopes(n):
            awal = 2 ** (-8 / n)
            return [awal ** (i + 1) for i in range(n)]
        if math.log2(n_head).is_integer():
            return pow2_slopes(n_head)
        c = 2 ** math.floor(math.log2(n_head))
        return pow2_slopes(c) + alibi_slopes(2 * c)[0::2][: n_head - c]

    slopes = alibi_slopes(N_HEAD)
    print("slope per head:", [round(s, 5) for s in slopes])

    # ── Arti setiap slope: penalti skor = slope × jarak ──
    #   penalti 1  → attention weight dikalikan e^−1 ≈ 0,37 dibanding token jarak 0 (dengan skor isi yang sama)
    #   1 / slope  → jarak di mana penalti mencapai 1
    print("\nhead | slope    | penalti di jarak 10 | jarak 100 | jarak 255 | penalti = 1 di jarak")
    for h, s in enumerate(slopes):
        print(f"  {h}  | {s:.5f}  | {10 * s:19.2f} | {100 * s:9.2f} | {255 * s:9.2f} | {1 / s:6.0f} token")
    ```

**Result (Measured).**

| Head | Slope | Penalty at distance 10 | Distance 100 | Distance 255 | Penalty 1 at distance |
|---|---|---|---|---|---|
| 0 | 0.25000 | 2.50 | 25.00 | 63.75 | 4 tokens |
| 1 | 0.06250 | 0.62 | 6.25 | 15.94 | 16 tokens |
| 2 | 0.01562 | 0.16 | 1.56 | 3.98 | 64 tokens |
| 3 | 0.00391 | 0.04 | 0.39 | 1.00 | 256 tokens |
| 4 | 0.50000 | 5.00 | 50.00 | 127.50 | 2 tokens |
| 5 | 0.12500 | 1.25 | 12.50 | 31.88 | 8 tokens |

**How to read the result:** head 4 (slope 0.5) gives a penalty of 5 to the token 10 positions back, so its weight is multiplied by e⁻⁵ ≈ 0.007 (Formula); this head effectively sees only the last few tokens. Head 3 (slope 0.0039) only gives a penalty of 1 at distance 255, so it barely cares about distance within 256 tokens.

### The bias matrix

**Concept.** The bias for every pair (*i*, *j*) is stored as a `[1, 6, T, T]` tensor: −slope × (*i* − *j*) if *j* ≤ *i*, and −inf for future tokens. The causal mask is folded into the bias, so `is_causal=True` is no longer used. It is small: 1 × 6 × 256 × 256 × 2 bytes = 786,432 bytes ≈ 0.75 MB (Formula), shared by all 6 layers.

**Experiment.** `alibi_bias()` builds the bias tensor and prints the first 6 tokens for the steepest and the flattest head.

??? example "Code for step 8: the ALiBi bias matrix"

    ```python
    # ── Matriks bias ALiBi: [1, n_head, T, T] ──
    #   jarak[i, j] = i − j      (token i melihat token j; j ≤ i)
    #   bias[h, i, j] = −slope_h × jarak[i, j]   untuk j ≤ i
    #                 = −inf                      untuk j > i  (causal mask ikut di sini)
    #   dtype mengikuti q (bf16 saat training), karena scaled_dot_product_attention mewajibkan
    #   attn_mask bertipe sama dengan q
    _alibi_cache = {}
    def alibi_bias(T, n_head, device, dtype=torch.float32):
        kunci = (T, n_head, str(device), dtype)
        if kunci not in _alibi_cache:
            m = torch.tensor(alibi_slopes(n_head), dtype=torch.float32)       # [h]
            i = torch.arange(T)[:, None]                                       # [T, 1]
            j = torch.arange(T)[None, :]                                       # [1, T]
            jarak = (i - j).float()                                            # [T, T]
            bias = -m[:, None, None] * jarak                                   # [h, T, T]
            bias = bias.masked_fill(j > i, float("-inf"))
            _alibi_cache[kunci] = bias[None].to(device=device, dtype=dtype)    # [1, h, T, T]
        return _alibi_cache[kunci]

    # ── Lihat isinya untuk 6 token: head paling curam vs paling landai ──
    b6 = alibi_bias(6, N_HEAD, "cpu")
    h_curam = int(np.argmax(slopes)); h_landai = int(np.argmin(slopes))
    for h in [h_curam, h_landai]:
        print(f"head {h} (slope {slopes[h]:.5f}):")
        print(pd.DataFrame(b6[0, h].numpy().round(3)), "\n")

    # ── Gambar 64 token untuk kedua head ──
    b64 = alibi_bias(64, N_HEAD, "cpu")[0]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for a, h in zip(ax, [h_curam, h_landai]):
        im = a.imshow(b64[h].clamp(min=-10), cmap="magma", vmin=-10, vmax=0)
        a.set_title(f"head {h}, slope {slopes[h]:.4f}"); a.set_xlabel("j (token yang dilihat)")
    ax[0].set_ylabel("i (token yang bertanya)"); fig.colorbar(im, ax=ax); plt.show()
    ```

**Result (Measured).** Head 4 (slope 0.5):

```text
     0    1    2    3    4    5
0 -0.0 -inf -inf -inf -inf -inf
1 -0.5 -0.0 -inf -inf -inf -inf
2 -1.0 -0.5 -0.0 -inf -inf -inf
3 -1.5 -1.0 -0.5 -0.0 -inf -inf
4 -2.0 -1.5 -1.0 -0.5 -0.0 -inf
5 -2.5 -2.0 -1.5 -1.0 -0.5 -0.0
```

Head 3 (slope 0.0039) has the same pattern with very small numbers: −0.004, −0.008, down to −0.020.

**How to read the result:** the diagonal is 0, each column to the left subtracts one more slope, and the upper right triangle is −inf (the future).

### The effect of the bias alone

**Experiment.** The content score q·k is assumed to be 0 for every pair, and the attention weights of the last token (position 255) to all earlier tokens are computed from the bias alone.

??? example "Code for step 8: the effect of the bias alone"

    ```python
    # ── Apa efek bias saja, sebelum model belajar apa pun? ──
    #   Andaikan skor isi q·k = 0 untuk semua pasangan (semua token sama menariknya).
    #   Attention weight token terakhir (posisi 255) ke semua token sebelumnya = softmax(bias saja).
    #   att : [6, 256], baris h = distribusi perhatian head h menurut jarak
    T = 256
    att = F.softmax(alibi_bias(T, N_HEAD, "cpu")[0, :, T - 1, :], dim=-1)   # [6, 256]
    jarak = torch.arange(T - 1, -1, -1).float()                            # jarak dari token 255 ke token j

    print("head | slope   | weight ke diri sendiri | weight 10 token terakhir | jarak rata-rata")
    for h in range(N_HEAD):
        rata = (att[h] * jarak).sum().item()
        print(f"  {h}  | {slopes[h]:.4f}  | {att[h, -1].item():21.3f} | {att[h, -10:].sum().item():23.3f} | {rata:10.1f}")

    plt.figure(figsize=(7, 3.5))
    for h in np.argsort(slopes)[::-1]:
        plt.plot(jarak, att[h], label=f"head {h} (slope {slopes[h]:.4f})")
    plt.xlabel("jarak ke token yang dilihat"); plt.ylabel("attention weight"); plt.yscale("log")
    plt.xlim(0, 255); plt.ylim(1e-5, 1); plt.grid(alpha=0.3); plt.legend(fontsize=8)
    plt.title("ALiBi tanpa isi: setiap head punya 'range' sendiri"); plt.show()
    ```

**Result (Measured).**

| Head | Slope | Weight on itself | Weight on the last 10 tokens | Mean distance |
|---|---|---|---|---|
| 0 | 0.2500 | 0.221 | 0.918 | 3.5 |
| 1 | 0.0625 | 0.061 | 0.465 | 15.5 |
| 2 | 0.0156 | 0.016 | 0.147 | 58.7 |
| 3 | 0.0039 | 0.006 | 0.061 | 106.5 |
| 4 | 0.5000 | 0.393 | 0.993 | 1.5 |
| 5 | 0.1250 | 0.118 | 0.713 | 7.5 |

**How to read the result:** head 4 puts 99.3% of its weight on the last 10 tokens, with a mean distance of 1.5 tokens. Head 3 puts only 6.1% there, with a mean distance of 106.5 tokens. For the steep heads, mean distance ≈ 1 / slope − 0.5: 2 − 0.5 = 1.5; 4 − 0.5 = 3.5; 8 − 0.5 = 7.5; 16 − 0.5 = 15.5 (Formula, a property of the geometric series).

### Plugging in ALiBi, the causal test, and the cost

**Concept.** Since we now build the mask ourselves, the causal test from Module 2A is repeated: a single swapped sign (`j > i` for `j < i`) lets the model see the future without any error. The estimate before running: ALiBi is slower, because with a free-form tensor as `attn_mask` PyTorch cannot use the flash kernel that knows the mask is triangular.

**Experiment.** `attention_core()` is redefined with an `"alibi"` branch, which passes the bias as `attn_mask`. The token at position 100 is replaced, and the logits at positions 0–99 are checked. One training step (forward and backward, bf16) for RoPE and ALiBi is measured side by side in the same session.

??? example "Code for step 8: the alibi branch in attention_core, causal test, and time per step"

    ```python
    # ── 1. Tulis ulang attention_core(): cabang "rope" (sama dengan 7d) + cabang baru "alibi" ──
    #   alibi: bias [1, 6, T, T] (sudah berisi causal mask) ditambahkan ke skor q·k/√64
    #          lewat attn_mask; is_causal TIDAK dipakai karena mask sudah ada di bias
    ROPE_MULAI = 0

    def attention_core(attn, q, k, v):
        # q, k, v : [B, 6, T, 64]
        if attn.pos == "rope":
            T, hd = q.shape[-2], q.shape[-1]
            cos, sin = rope_cos_sin(T, hd, q.device, ROPE_MULAI)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if attn.pos == "alibi":
            bias = alibi_bias(q.shape[-2], q.shape[1], q.device, q.dtype)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # ── 2. Model ALiBi: parameter dan loss awal ──
    set_seed(42)
    m_alibi = GPT(GPTConfig(pos="alibi")).to(device)
    print(f"parameter alibi : {count_params(m_alibi):,}   (slope tetap, bukan parameter)")
    xb, yb = get_batch("train")
    with torch.no_grad():
        logits_a, loss_a = m_alibi(xb, yb)
    print(f"loss awal alibi : {loss_a.item():.3f}   (≈ ln 4001 = {math.log(VOCAB_SIZE):.3f})")

    # ── 3. Causal test (seperti Modul 2A langkah 3f): mask sekarang kita buat sendiri ──
    #   ganti token di posisi 100 → logits posisi 0..99 tidak boleh berubah
    xb_ubah = xb.clone()
    xb_ubah[:, 100] = (xb_ubah[:, 100] + 1) % VOCAB_SIZE
    with torch.no_grad():
        logits_b, _ = m_alibi(xb_ubah)
    beda = (logits_a - logits_b).abs().amax(dim=(0, 2))       # [256]
    print(f"\nposisi   0– 99: selisih maks = {beda[:100].max().item():.1e}   ← harus 0 (atau ≈ 0)")
    print(f"posisi 100–255: selisih maks = {beda[100:].max().item():.1e}")
    del m_alibi, logits_a, logits_b; torch.cuda.empty_cache()

    # ── 4. Biaya: 1 training step (forward + backward, bf16), rope vs alibi ──
    def step_time(pos):
        set_seed(42)
        m = GPT(GPTConfig(pos=pos)).to(device)
        def f():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, l = m(xb, yb)
            l.backward()
            m.zero_grad(set_to_none=True)
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        awal = mem_mb()
        t = bench(f)
        peak = peak_mb() - awal
        del m; torch.cuda.empty_cache()
        return t, peak

    print()
    for pos in ["rope", "alibi"]:
        t, p = step_time(pos)
        print(f"{pos:5}: {t * 1000:5.1f} ms/step | {BATCH_SIZE * BLOCK_SIZE / t:8,.0f} tok/s | peak memory tambahan {p:5.0f} MB")
    ```

**Result (Measured).** ALiBi parameters 12,158,208, initial loss 8.372. After token 100 is replaced, the largest logits difference at positions 0–99 is 0.0, and at positions 100–255 it is 2.1.

| | Time per step | Throughput | Extra peak memory |
|---|---|---|---|
| RoPE | 73.0 ms | 112,221 tok/s | 1,178 MB |
| ALiBi | 57.5 ms | 142,524 tok/s | 1,071 MB |

**How to read the result:**

- The causal test passes: the difference is exactly 0 at positions 0–99, so our mask is correct.
- The estimate before running turned out wrong. ALiBi's throughput is 27% higher than RoPE (142,524 / 112,221 = 1.27; Formula) and it uses 107 MB less memory. At this model size, the kernel with a bias is almost as fast as flash attention, while the RoPE rotation (conversion to float32 and element-wise operations on q and k in 6 layers) takes real time. Speed numbers may differ on other GPUs and PyTorch versions.
- Zero parameters does not mean zero cost. In large models the share of the RoPE rotation shrinks, because the cost of matrix multiplication grows with d² while rotation grows only with d (Estimate). Production implementations also fuse the rotation into a single kernel (fused RoPE).

### Full training and the four-method table

**Experiment.** Exactly the same `train_model()` (3,000 steps, seed 42) with `pos="alibi"`. The checkpoint is saved to `ckpt/modul2_alibi.pt`, then the four methods are compared.

??? example "Code for step 8: full ALiBi training"

    ```python
    # ── Training penuh: ALiBi, setting SAMA PERSIS dengan 3 metode lain ──
    model_alibi, riwayat_alibi, hasil_alibi = train_model(GPTConfig(pos="alibi"), nama="alibi")
    log_result(hasil_alibi)
    torch.save({"cfg": model_alibi.cfg.__dict__, "state": model_alibi.state_dict()}, "ckpt/modul2_alibi.pt")
    print("tersimpan: ckpt/modul2_alibi.pt")
    ```

??? example "Code for step 8: four-method table, chart, and generate"

    ```python
    # ── 1. Tabel semua run (baris terakhir per nama, kalau ada run ulang) ──
    df = pd.read_csv(LOG).groupby("nama").tail(1)
    kolom = ["nama", "val_loss", "bpb", "tok_per_s", "peak_mb", "menit"]
    print(df[kolom].sort_values("val_loss").to_string(index=False))

    # ── 2. Grafik batang val loss dan speed ──
    urut = ["learned", "sinusoidal", "rope", "alibi"]
    df = df.set_index("nama")
    df = df.loc[[n for n in urut if n in df.index]]          # urutkan: learned, sinusoidal, rope, alibi
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
    ax[0].bar(df.index, df["val_loss"], color="tab:blue")
    ax[0].set_ylim(df["val_loss"].min() - 0.05, df["val_loss"].max() + 0.03); ax[0].set_title("val loss (lebih kecil = lebih baik)")
    for n, v in df["val_loss"].items():
        ax[0].text(n, v + 0.003, f"{v:.3f}", ha="center", fontsize=9)
    ax[1].bar(df.index, df["tok_per_s"] / 1000, color="tab:orange"); ax[1].set_title("ribu token/detik")
    plt.tight_layout(); plt.show()

    # ── 3. Generate dengan prompt yang sama ──
    for prompt in ["Pembangkit listrik tenaga uap", "Pada tahun 1945,"]:
        print("─" * 70)
        print(generate(model_alibi, prompt))
    ```

**Result (Measured).** All tested at 256 tokens, same settings, seed 42.

| | learned | sinusoidal | RoPE | ALiBi |
|---|---|---|---|---|
| val loss | 2.993 | 3.000 | 2.903 | 2.895 |
| bpb | 1.303 | 1.306 | 1.264 | 1.260 |
| val loss at step 1,000 | 3.832 | 3.724 | 3.587 | 3.470 |
| training throughput (tok/s) | 114,247 | 134,002 | 105,562 | 132,025 |
| training peak memory | 1,313 MB | 1,286 MB | 1,491 MB | 1,483 MB |
| position parameters | 98,304 | 0 | 0 | 0 |
| positions 256 and above | not in the table | can be computed | can be computed | can be computed |

![Val loss per position method](../assets/charts/modul2_val_loss.svg)

**How to read the result:**

- There are two clear groups. Absolute (learned, sinusoidal) around 3.00; relative (RoPE, ALiBi) around 2.90. In bpb, 1.264 against 1.303 means about 3% fewer bits per byte ((1.303 − 1.264) / 1.303; Formula).
- The gap between the groups (about 0.09) is much larger than the gap within each group (0.007 and 0.008). Each method was run with a single seed, and differences of about 0.01–0.02 can come from the seed alone. So RoPE and ALiBi count as tied; the gap between the groups is probably real, though it has not been repeated with other seeds.
- ALiBi drops fastest early on (3.470 at step 1,000), in line with the bias effect: the preference for nearby tokens is there from the start.
- The throughput in this table depends on the GPU's state during each run. The fair speed comparison is the side-by-side measurement earlier (57.5 ms against 73.0 ms per step).
- The generated text of all four models has the same style: the spelling and structure of a Wikipedia article are right, the meaning is not yet. Writing ability depends more on model size and amount of data than on the position method.

## Step 9: testing on longer texts (extrapolation)

**Concept.** All four models were trained on chunks of 256 tokens. **Extrapolation** means using the model on longer chunks, here 512 and 1,024 tokens (2 and 4 times the training length). This ability is valuable because the cost of attention grows with T²: if a model can be trained short and used long, training cost drops a lot. Besides the average val loss, we measure **loss per position**. Tokens at the start of a chunk have little context, so their loss is high, and it falls as context grows. A model that extrapolates well has a curve that stays low after position 256; a model that fails has a curve that jumps there. The ALiBi paper reports that sinusoidal fails as soon as it passes the training length, RoPE holds out a little longer, and ALiBi stays stable (Literature: Press et al., 2021, Figure 1).

### The `loss_per_position` function

**Experiment.** `loss_per_position(model, T)` cuts the validation data into non-overlapping chunks of T tokens, keeps the loss of every token, and sums it per position. The number of tokens per batch stays at about 8,192 (32 chunks for T = 256, 16 for T = 512, 8 for T = 1,024), so the logits memory stays at about 8,192 × 4,001 × 4 bytes ≈ 125 MB (Formula). As a check, the function runs on the learned model at T = 256 and is compared with `evaluate()`.

??? example "Code for step 9: the loss_per_position function"

    ```python
    # ── loss_per_position(model, T): loss rata-rata di SETIAP posisi 0..T−1 pada seluruh data val ──
    #   Data val dipotong menjadi chunk T token yang tidak tumpang tindih (sama seperti evaluate()).
    #   bs        : jumlah chunk per batch, dibuat supaya token per batch tetap ±8.192
    #               (T=256 → 32, T=512 → 16, T=1024 → 8), sehingga memori logits tetap ±130 MB
    #   l         : [bs, T] loss setiap token (reduction="none"), bukan rata-rata
    #   jumlah    : [T] jumlah loss per posisi dari semua chunk
    #   hasil     : [T] di CPU; hasil.mean() = val loss biasa untuk panjang T
    @torch.no_grad()
    def loss_per_position(model, T, token_per_batch=BATCH_SIZE * BLOCK_SIZE):
        model.eval()
        bs = max(1, token_per_batch // T)
        n_batch = ((len(val_data) - 1) // T) // bs
        jumlah = torch.zeros(T, device=device)
        for b in range(n_batch):
            mulai = torch.arange(b * bs, (b + 1) * bs) * T
            xv = torch.stack([torch.from_numpy(val_data[i:i + T].astype(np.int64)) for i in mulai]).to(device)
            yv = torch.stack([torch.from_numpy(val_data[i + 1:i + 1 + T].astype(np.int64)) for i in mulai]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(xv)
            l = F.cross_entropy(logits.float().view(-1, logits.size(-1)), yv.view(-1), reduction="none").view(bs, T)
            jumlah += l.sum(dim=0)
        model.train()
        return (jumlah / (n_batch * bs)).cpu()

    # ── Cek: untuk T = 256, rata-ratanya harus sama dengan evaluate() ──
    #   chunk dan ukuran batch sama persis (32 × 256), jadi hasilnya harus identik
    pp = loss_per_position(model_learned, 256)
    print(f"learned, T=256: rata-rata per posisi = {pp.mean():.4f} | evaluate() = {evaluate(model_learned)[0]:.4f}")
    print(f"loss posisi 0 = {pp[0]:.3f} | posisi 10 = {pp[10]:.3f} | posisi 100 = {pp[100]:.3f} | posisi 255 = {pp[255]:.3f}")
    ```

**Result (Measured).** The average over positions is 2.9932, exactly the same as `evaluate()`. Loss at position 0 = 5.065; position 10 = 3.393; position 100 = 2.947; position 255 = 2.901.

**How to read the result:** the new function is correct. At position 0 the model sees only the token itself, so its guess is better than unigram (6.901) but much worse than a guess with context. After 100 tokens the loss levels off at about 2.9.

### The four models at T = 256, 512, and 1,024

**Experiment.** The four checkpoints are loaded, and loss per position is measured for every combination of method and T. The learned model is only tested at T = 256, because the `wpe` table has only 256 rows and reading row 256 on the GPU kills the Jupyter kernel.

??? example "Code for step 9: the four checkpoints at T = 256, 512, and 1024"

    ```python
    # ── 1. Load keempat checkpoint ──
    #   butuh fungsi dari langkah 6–8 (sinusoidal_cached/SKALA_SIN, rope_cos_sin, alibi_bias, attention_core)
    NAMA = ["learned", "sinusoidal", "rope", "alibi"]
    model_ck = {n: load_ckpt(f"ckpt/modul2_{n}.pt") for n in NAMA}

    # ── 2. Ukur di T = 256, 512, 1024 ──
    #   learned hanya sampai 256: wpe punya 256 baris. Indeks 256 ke atas di GPU memicu
    #   "CUDA error: device-side assert" yang mematikan kernel, jadi tidak dicoba sama sekali.
    #   lpp[(nama, T)] : [T] loss per posisi
    PANJANG = [256, 512, 1024]
    lpp = {}
    for n, m in model_ck.items():
        for T in PANJANG:
            if n == "learned" and T > m.cfg.block_size:
                continue
            t0 = time.perf_counter()
            lpp[(n, T)] = pp = loss_per_position(m, T)
            dt = time.perf_counter() - t0
            vl = pp.mean().item()
            baris = {"nama": n, "T_eval": T, "val_loss": round(vl, 4),
                     "bpb": round(vl / math.log(2) / BYTE_PER_TOKEN_VAL, 4),
                     "loss_pos_0_255": round(pp[:256].mean().item(), 4),
                     "loss_pos_256_plus": round(pp[256:].mean().item(), 4) if T > 256 else None,
                     "detik": round(dt, 1)}
            log_result(baris, path="results/modul2_panjang.csv")
            print(f"{n:10} T={T:4}: val_loss {vl:6.3f} | posisi 0–255 {baris['loss_pos_0_255']:6.3f}"
                  f" | posisi ≥256 {baris['loss_pos_256_plus'] if baris['loss_pos_256_plus'] is not None else '   –':>6} | {dt:4.1f} s")

    # ── 3. Tabel ringkas: baris = metode, kolom = panjang evaluate ──
    tabel = pd.DataFrame({T: {n: (round(lpp[(n, T)].mean().item(), 3) if (n, T) in lpp else None) for n in NAMA} for T in PANJANG})
    tabel.columns = [f"T={T}" for T in PANJANG]
    print("\nval loss rata-rata seluruh posisi:")
    print(tabel)
    ```

**Result (Measured).** Average val loss over all positions:

| | T = 256 | T = 512 | T = 1,024 |
|---|---|---|---|
| learned | 2.993 | not possible | not possible |
| sinusoidal | 3.000 | 3.828 | 4.458 |
| RoPE | 2.903 | 3.300 | 3.926 |
| ALiBi | 2.895 | 2.828 | 2.790 |

| | Positions 0–255 (T = 1,024) | Positions 256 and above (T = 512) | Positions 256 and above (T = 1,024) |
|---|---|---|---|
| sinusoidal | 2.968 | 4.653 | 4.955 |
| RoPE | 2.874 | 3.694 | 4.277 |
| ALiBi | 2.864 | 2.759 | 2.766 |

![Val loss when evaluated beyond the training length](../assets/charts/modul2_panjang.svg)

**How to read the result:**

- Sinusoidal breaks worst: the loss at positions 256 and above rises from about 3.0 to 4.7–5.0. RoPE breaks too, a little less: 3.7 at T = 512 and 4.3 at T = 1,024.
- ALiBi does not break: the loss at positions 256 and above (2.766) is even slightly lower than at positions 0–255 (2.864), so the average val loss falls as T grows. Step 11 shows that this drop comes almost entirely from how the average is computed.
- Positions 0–255 are almost the same at every T (the largest difference is 0.03), as the causal mask implies: tokens at those positions do not see the tokens after them.

### Loss per position range

**Experiment.** The loss per position at T = 1,024 is averaged per range (and per 16 positions for the chart in the notebook), because each position has only about 848 validation chunks (Formula), so the per-position numbers are still jagged.

??? example "Code for step 9: chart and loss per position range"

    ```python
    # ── Grafik loss per posisi (T = 1024; learned hanya sampai 256) ──
    #   dirata-rata per 16 posisi supaya garisnya tidak bergerigi
    LEBAR = 16
    plt.figure(figsize=(10, 4.5))
    for n in NAMA:
        T = 256 if n == "learned" else 1024
        pp = lpp[(n, T)]
        x = torch.arange(0, T, LEBAR) + LEBAR / 2
        y = pp.view(-1, LEBAR).mean(dim=1)
        plt.plot(x, y, label=n)
    plt.axvline(256, color="gray", ls="--", label="panjang training (256)")
    plt.xlabel("posisi token di dalam chunk"); plt.ylabel("val loss rata-rata")
    plt.ylim(2.4, 7); plt.grid(alpha=0.3); plt.legend()
    plt.title("loss per posisi: di-train 256 token, di-test 1.024 token"); plt.show()

    # ── Angka di beberapa range posisi ──
    RENTANG = [(0, 16), (128, 256), (256, 320), (320, 512), (512, 768), (768, 1024)]
    print("range posisi  " + "".join(f"{f'{a}–{b - 1}':>11}" for a, b in RENTANG))
    for n in NAMA:
        T = 256 if n == "learned" else 1024
        pp = lpp[(n, T)]
        sel = [f"{pp[a:b].mean().item():11.3f}" if b <= T else f"{'–':>11}" for a, b in RENTANG]
        print(f"{n:15} " + "".join(sel))
    ```

**Result (Measured).**

| Position range | 0–15 | 128–255 | 256–319 | 320–511 | 512–767 | 768–1,023 |
|---|---|---|---|---|---|---|
| learned (T = 256) | 3.613 | 2.889 | | | | |
| sinusoidal | 3.584 | 2.877 | 4.274 | 4.802 | 5.059 | 5.135 |
| RoPE | 3.534 | 2.779 | 2.934 | 3.924 | 4.478 | 4.677 |
| ALiBi | 3.509 | 2.773 | 2.774 | 2.727 | 2.788 | 2.770 |

**How to read the result:** sinusoidal jumps right after position 256 (2.877 to 4.274). RoPE holds briefly: at positions 256–319 the loss rises by only 0.155, then it breaks quickly up to 4.677. Distances a little over 256 still resemble the ones seen in training; much larger distances do not. ALiBi stays flat at about 2.77 up to position 1,023. At positions 0–255, the relative methods are slightly better than the absolute ones (2.77 against 2.88 in the 128–255 range).

### Does a longer context help?

**Concept.** A flat curve does not mean the model uses the long context. ALiBi can be flat because it ignores distant tokens: at distance 500, the penalty of head 4 is 0.5 × 500 = 250 (Formula), so its weight is effectively 0. To check, we compare tokens at positions 192–255 in a chunk of 256 with tokens at positions 768–1,023 in a chunk of 1,024. If the model uses the longer context, the second group should have a lower loss. The baseline is a **sliding window**: a long text is cut into pieces of 256 tokens and each chunk is read separately, so the result equals val loss at T = 256.

**Experiment.** The loss of both groups and their difference are printed for sinusoidal, RoPE, and ALiBi.

??? example "Code for step 9: does a longer context help"

    ```python
    # ── Apakah long context MEMBANTU? ──
    #   Bandingkan token di posisi 768–1023 dari chunk 1024 (punya 768+ token konteks)
    #   dengan token di posisi 192–255 dari chunk 256 (punya 192–255 token konteks).
    #   Kalau model memanfaatkan long context dengan baik, loss di chunk 1024 harus LEBIH KECIL.
    print("metode      | posisi 192–255 (T=256) | posisi 768–1023 (T=1024) | selisih")
    for n in ["sinusoidal", "rope", "alibi"]:
        pendek = lpp[(n, 256)][192:256].mean().item()
        panjang = lpp[(n, 1024)][768:1024].mean().item()
        print(f"{n:11} | {pendek:22.3f} | {panjang:24.3f} | {panjang - pendek:+7.3f}")

    # ── Cara praktis kalau model tidak bisa extrapolation: sliding window ──
    #   Teks panjang dipotong-potong per 256 token; setiap chunk dibaca terpisah.
    #   loss = sama dengan T=256 (model tidak pernah melihat lebih dari 256 token ke belakang).
    print("\nsliding window 256 (dipotong-potong), semua metode:")
    for n in NAMA:
        print(f"  {n:10}: {lpp[(n, 256)].mean().item():.3f}")
    ```

**Result (Measured).**

| Method | Positions 192–255 (T = 256) | Positions 768–1,023 (T = 1,024) | Difference |
|---|---|---|---|
| sinusoidal | 2.871 | 5.135 | +2.264 |
| RoPE | 2.771 | 4.677 | +1.906 |
| ALiBi | 2.763 | 2.770 | +0.007 |

Sliding window 256: learned 2.993; sinusoidal 3.000; RoPE 2.903; ALiBi 2.895.

**How to read the result:** for sinusoidal and RoPE, a long context does damage, and a 256 sliding window is much better. ALiBi does not break, but it does not gain either: a token at position 900 with 900 tokens of context is predicted as well as a token at position 200. ALiBi is stable because it effectively ignores distant tokens.

## Step 10: YaRN, fixing RoPE without training again

**Concept.** RoPE breaks after position 256 because, in a text of 1,024 tokens, the slow dimension pairs reach angles never seen during training. YaRN (Peng et al., 2023) changes the frequency of each pair so those angles fall back into the familiar range. Only the frequency computation changes; `apply_rope()`, attention, and all weights stay the same. In real models, YaRN is switched on through the `rope_scaling` entry in the config. With an extension factor s = 1,024 / 256 = 4:

| Pair | During 256 training tokens | YaRN treatment | Reason |
|---|---|---|---|
| fast (short period) | turns dozens of times | unchanged | all its angles have been seen; this pair separates nearby tokens |
| slow (period over 256) | does not finish one turn | frequency divided by s | the angle at position 1,024 becomes the angle at position 256 |
| middle | in between | linear blend (ramp) | a smooth transition |

Plus $\text{mscale} = 0.1 \ln s + 1$. Cos and sin are multiplied by mscale, so the attention score is multiplied by mscale². With more tokens, softmax tends to flatten out; this multiplier sharpens it slightly again. A simpler method, Position Interpolation, divides the frequency of every pair by s.

### YaRN frequencies per pair

**Experiment.** `rope_inv_freq(hd, faktor=...)` finds the boundaries for fast pairs (32 or more turns over 256 tokens) and slow pairs (less than 1 turn), the default values from the YaRN paper, then blends the original frequency and frequency / s according to the ramp.

??? example "Code for step 10: rope_inv_freq with YaRN"

    ```python
    # ── rope_inv_freq: frekuensi putar per pasangan, versi polos atau YaRN ──
    #   faktor   : None = RoPE polos; s = panjang_baru / panjang_training (misal 1024 / 256 = 4)
    #   L_asli   : panjang training (256)
    #   beta_fast, beta_slow : batas "cepat" dan "lambat" dalam jumlah putaran penuh selama L_asli
    #                          (nilai bawaan paper YaRN: 32 dan 1)
    #   correction_dim(n) : nomor pasangan yang berputar tepat n kali selama L_asli token
    #   low, high      : pasangan < low = cepat (tidak diubah); pasangan > high = lambat (freq / s)
    #   ramp           : [32], 0 untuk pasangan cepat → 1 untuk pasangan lambat, linear di antaranya
    #   mscale         : pengali cos/sin; q dan k sama-sama dikalikan mscale → skor dikalikan mscale²
    def rope_inv_freq(hd, base=ROPE_BASE, faktor=None, L_asli=BLOCK_SIZE, beta_fast=32, beta_slow=1):
        freq = 1.0 / base ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
        if faktor is None:
            return freq, 1.0, None
        correction_dim = lambda n: hd * math.log(L_asli / (n * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(correction_dim(beta_fast)), 0)
        high = min(math.ceil(correction_dim(beta_slow)), hd // 2 - 1)
        ramp = ((torch.arange(hd // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        freq_yarn = freq * (1 - ramp) + (freq / faktor) * ramp
        mscale = 0.1 * math.log(faktor) + 1
        return freq_yarn, mscale, (low, high, ramp)

    # ── Lihat perubahannya untuk s = 4 (256 → 1.024) ──
    f_polos, _, _ = rope_inv_freq(HEAD_DIM)
    f_yarn, mscale, (low, high, ramp) = rope_inv_freq(HEAD_DIM, faktor=4.0)
    print(f"low = {low}, high = {high} | mscale = {mscale:.4f} → skor attention × {mscale ** 2:.4f}\n")
    print("pasangan | periode polos | periode YaRN | ramp | perlakuan")
    for i in [0, 1, 4, 8, 12, 13, 20, 31]:
        p0, p1 = 2 * math.pi / f_polos[i].item(), 2 * math.pi / f_yarn[i].item()
        jenis = "tidak diubah" if ramp[i] == 0 else ("freq / 4" if ramp[i] == 1 else "campuran")
        print(f"   {i:2}    | {p0:10,.0f}    | {p1:10,.0f}   | {ramp[i]:.2f} | {jenis}")
    ```

**Result (Measured).** Boundaries `low` = 0 and `high` = 13, mscale 1.1386, so the attention score is multiplied by 1.1386² = 1.2965.

| Pair | Period without YaRN | Period with YaRN | Ramp | Treatment |
|---|---|---|---|---|
| 0 | 6 | 6 | 0.00 | unchanged |
| 4 | 20 | 26 | 0.31 | blend |
| 8 | 63 | 117 | 0.62 | blend |
| 12 | 199 | 646 | 0.92 | blend |
| 13 | 265 | 1,060 | 1.00 | frequency / 4 |
| 31 | 47,117 | 188,469 | 1.00 | frequency / 4 |

**How to read the result:** pair 0 does not change. Pairs 13–31, whose periods are longer than 256, are slowed down exactly 4 times (265 × 4 = 1,060). Pairs in the middle are slowed down partly; the slower the pair, the larger the share. mscale = 0.1 × ln 4 + 1 = 0.1 × 1.386 + 1 = 1.1386 (Formula).

### Evaluating the RoPE checkpoint with YaRN

**Experiment.** The same checkpoint `ckpt/modul2_rope.pt` is measured with `loss_per_position()` without YaRN, with YaRN s = 4 at T = 256 and 1,024, and with s = 2 at T = 512. YaRN is also tested at T = 256 because YaRN changes the angles at every position, including positions 0–255.

??? example "Code for step 10: evaluate the RoPE checkpoint with YaRN"

    ```python
    # ── 1. Tulis ulang rope_cos_sin(): pakai rope_inv_freq() dan global YARN ──
    #   YARN = None → RoPE polos (sama persis dengan 7b); YARN = 4.0 → YaRN dengan s = 4
    #   kunci cache ikut menyimpan YARN supaya tabel polos dan YaRN tidak tertukar
    YARN = None

    def rope_cos_sin(T, hd, device, mulai=0):
        kunci = (T, hd, str(device), mulai, YARN)
        if kunci not in _rope_cache:
            freq, mscale, _ = rope_inv_freq(hd, faktor=YARN)
            pos = torch.arange(mulai, mulai + T, dtype=torch.float32)
            sudut = pos[:, None] * freq[None, :]
            _rope_cache[kunci] = ((sudut.cos() * mscale).to(device), (sudut.sin() * mscale).to(device))
        return _rope_cache[kunci]

    # ── 2. Evaluasi checkpoint RoPE yang SAMA (tanpa training ulang), polos vs YaRN ──
    #   ly[(label, T)] : [T] loss per posisi
    m_rope = load_ckpt("ckpt/modul2_rope.pt")
    ly = {}
    for label, faktor, T in [("rope polos", None, 256), ("rope polos", None, 1024),
                             ("rope + YaRN s=4", 4.0, 256), ("rope + YaRN s=4", 4.0, 1024),
                             ("rope + YaRN s=2", 2.0, 512)]:
        YARN = faktor
        ly[(label, T)] = pp = loss_per_position(m_rope, T)
        lanjut = f"{pp[256:].mean().item():6.3f}" if T > 256 else "     –"
        print(f"{label:16} T={T:4}: val_loss {pp.mean().item():6.3f} | posisi 0–255 {pp[:256].mean().item():6.3f} | posisi ≥256 {lanjut}")
        log_result({"nama": label, "T_eval": T, "val_loss": round(pp.mean().item(), 4),
                    "bpb": round(pp.mean().item() / math.log(2) / BYTE_PER_TOKEN_VAL, 4),
                    "loss_pos_0_255": round(pp[:256].mean().item(), 4),
                    "loss_pos_256_plus": round(pp[256:].mean().item(), 4) if T > 256 else None,
                    "detik": None}, path="results/modul2_panjang.csv")
    YARN = None                                   # kembalikan ke RoPE polos
    ```

**Result (Measured).**

| Configuration | T | Val loss | Positions 0–255 | Positions 256 and above |
|---|---|---|---|---|
| RoPE without YaRN | 256 | 2.903 | 2.903 | |
| RoPE without YaRN | 1,024 | 3.926 | 2.874 | 4.277 |
| RoPE + YaRN s = 4 | 256 | 2.959 | 2.959 | |
| RoPE + YaRN s = 4 | 1,024 | 2.866 | 2.931 | 2.844 |
| RoPE + YaRN s = 2 | 512 | 2.852 | 2.924 | 2.779 |

**How to read the result:**

- RoPE without YaRN gives the same numbers as Step 9, so the new code with YaRN switched off is identical to the old code.
- YaRN s = 4 lowers the loss at positions 256 and above from 4.277 to 2.844 (down 1.433) without changing a single weight.
- The price: at T = 256, val loss rises from 2.903 to 2.959 (up 0.056), because the angles of the slow pairs differ from the ones seen in training.
- The factor s is best matched to the target length: s = 2 at T = 512 gives 2.852, with a slightly smaller penalty at positions 0–255.

### Comparison with ALiBi

**Experiment.** Loss per position range at T = 1,024 for RoPE without YaRN, RoPE + YaRN s = 4, and ALiBi, followed by the long-context comparison from Step 9.

??? example "Code for step 10: chart, position ranges, and long context"

    ```python
    # ── 1. Grafik loss per posisi T = 1.024: RoPE polos vs RoPE + YaRN (vs ALiBi kalau ada dari 9b) ──
    LEBAR = 16
    plt.figure(figsize=(10, 4.5))
    garis = [("rope polos", ly[("rope polos", 1024)]), ("rope + YaRN s=4", ly[("rope + YaRN s=4", 1024)])]
    if "lpp" in globals() and ("alibi", 1024) in lpp:
        garis.append(("alibi", lpp[("alibi", 1024)]))
    for label, pp in garis:
        plt.plot(torch.arange(0, 1024, LEBAR) + LEBAR / 2, pp.view(-1, LEBAR).mean(dim=1), label=label)
    plt.axvline(256, color="gray", ls="--", label="panjang training (256)")
    plt.xlabel("posisi token di dalam chunk"); plt.ylabel("val loss rata-rata")
    plt.ylim(2.4, 6); plt.grid(alpha=0.3); plt.legend(); plt.title("RoPE + YaRN tanpa training ulang"); plt.show()

    # ── 2. Per range posisi ──
    RANGE_POS = [(0, 16), (128, 256), (256, 320), (320, 512), (512, 768), (768, 1024)]
    print("range posisi      " + "".join(f"{f'{a}–{b - 1}':>11}" for a, b in RANGE_POS))
    for label, pp in garis:
        print(f"{label:17} " + "".join(f"{pp[a:b].mean().item():11.3f}" for a, b in RANGE_POS))

    # ── 3. Apakah long context membantu? (sama dengan 9d) ──
    pendek = ly[("rope polos", 256)][192:256].mean().item()
    for label in ["rope polos", "rope + YaRN s=4"]:
        jauh = ly[(label, 1024)][768:1024].mean().item()
        print(f"\n{label:17}: posisi 768–1023 = {jauh:.3f} | vs rope polos posisi 192–255 (T=256) = {pendek:.3f} | selisih {jauh - pendek:+.3f}")
    ```

**Result (Measured).**

| Position range | 0–15 | 128–255 | 256–319 | 320–511 | 512–767 | 768–1,023 |
|---|---|---|---|---|---|---|
| RoPE without YaRN | 3.534 | 2.779 | 2.934 | 3.924 | 4.478 | 4.677 |
| RoPE + YaRN s = 4 | 3.558 | 2.843 | 2.845 | 2.807 | 2.872 | 2.845 |
| ALiBi | 3.509 | 2.773 | 2.774 | 2.727 | 2.788 | 2.770 |

Difference between the loss at positions 768–1,023 and at positions 192–255 (2.771): RoPE without YaRN +1.906; RoPE + YaRN +0.074.

**How to read the result:** after position 256, RoPE + YaRN stays flat at about 2.8–2.9, only 0.07–0.08 above ALiBi in every range. In the 128–255 range, YaRN is slightly worse than RoPE without YaRN (2.843 against 2.779), matching the penalty at T = 256. A long context no longer does damage, but it does not help yet either, just like ALiBi. Step 11 checks whether either of them can really pull information from distant tokens.

## Step 11: the copy test, does the model really read distant tokens?

**Concept.** The Step 9 tables make ALiBi look like the winner on every number. Three claims can be read from those tables, and each needs checking:

| Claim from the table | Status | Reason |
|---|---|---|
| ALiBi is best at 256 tokens (2.895 against RoPE 2.903) | not proven | a gap of 0.008 is too small for one seed; the real gap is relative against absolute |
| ALiBi's loss falls at 1,024 tokens (2.895 to 2.790) | an averaging effect | tokens at the start of a chunk are always hard; in a chunk of 1,024 their share is 4 times smaller |
| ALiBi is stable beyond the training length | real, but limited | it does not break, but it is stable because it ignores distant tokens |

Val loss cannot tell "stable" from "able to read far back". In Step 9, the learned model's loss at position 100 is 2.947 and at position 255 it is 2.901: context from the 100th to the 255th token lowers the loss by only 0.046. In Wikipedia text, the next-token guess is set almost entirely by the last 100 or so tokens. Yet tasks such as answering a question about page 1 while reading page 20 depend on distant context.

### Evidence from the Step 9 numbers

**Experiment.** From ALiBi's loss per position, we compute the share and loss of tokens at positions 0–15, the average over the same positions (16–255) for both T, the loss of tokens with about 200 and about 900 tokens of context, and the remaining weight e^(−slope × D) for each head.

??? example "Code for step 11: evidence of the averaging effect"

    ```python
    # ── Bukti "tipuan rata-rata": dari mana val loss ALiBi T=1024 (2,790) lebih rendah dari T=256 (2,895)? ──
    #   a256, a1024 : [256] dan [1024] loss per posisi ALiBi (dari 9b; dihitung ulang kalau belum ada)
    if "lpp" not in globals() or ("alibi", 1024) not in lpp:
        _m = load_ckpt("ckpt/modul2_alibi.pt")
        lpp = {("alibi", 256): loss_per_position(_m, 256), ("alibi", 1024): loss_per_position(_m, 1024)}
        del _m
    a256, a1024 = lpp[("alibi", 256)], lpp[("alibi", 1024)]

    # 1. Komposisi: berapa persen token berada di posisi "sulit" (0–15, konteks sedikit)
    print(f"porsi token posisi 0–15 : T=256 → {16 / 256:.1%} | T=1024 → {16 / 1024:.1%}")
    print(f"loss posisi 0–15        : T=256 → {a256[:16].mean():.3f} | T=1024 → {a1024[:16].mean():.3f}")

    # 2. Rata-rata seluruh chunk (angka di tabel 9b)
    print(f"\nrata-rata seluruh chunk : T=256 → {a256.mean():.3f} | T=1024 → {a1024.mean():.3f}   ← terlihat 'lebih baik'")

    # 3. Perbandingan yang adil: posisi yang SAMA, jumlah konteks yang SAMA
    print(f"posisi 16–255 saja      : T=256 → {a256[16:].mean():.3f} | T=1024 → {a1024[16:256].mean():.3f}   ← hampir sama")

    # 4. Apakah konteks yang lebih panjang membuat tebakan lebih baik?
    print(f"\nposisi 192–255 (konteks ±200) : {a256[192:].mean():.3f}")
    print(f"posisi 768–1023 (konteks ±900): {a1024[768:].mean():.3f}   ← tidak lebih baik → konteks jauh tidak dipakai")

    # 5. Seberapa besar weight yang tersisa untuk token jauh? (penalti = slope × jarak)
    print("\nweight token di jarak D dibanding jarak 0 (dengan skor isi sama) = e^(−slope × D):")
    for D in [100, 500, 1000]:
        print(f"  D = {D:4}: " + " | ".join(f"head {h} {math.exp(-s * D):.1e}" for h, s in enumerate(slopes)))
    ```

**Result (Measured).**

| Measure | T = 256 | T = 1,024 |
|---|---|---|
| share of tokens at positions 0–15 | 6.2% (16 / 256) | 1.6% (16 / 1,024) |
| loss at positions 0–15 | 3.537 | 3.509 |
| average over the whole chunk | 2.895 | 2.790 |
| average over positions 16–255 | 2.852 | 2.821 |

About 200 tokens of context (positions 192–255): 2.763. About 900 tokens of context (positions 768–1,023): 2.770.

| Remaining weight at distance D | head 0 | head 1 | head 2 | head 3 | head 4 | head 5 |
|---|---|---|---|---|---|---|
| D = 100 | 1.4 × 10⁻¹¹ | 1.9 × 10⁻³ | 0.21 | 0.68 | 1.9 × 10⁻²² | 3.7 × 10⁻⁶ |
| D = 500 | 5.2 × 10⁻⁵⁵ | 2.7 × 10⁻¹⁴ | 4.0 × 10⁻⁴ | 0.14 | 2.7 × 10⁻¹⁰⁹ | 7.2 × 10⁻²⁸ |
| D = 1,000 | 2.7 × 10⁻¹⁰⁹ | 7.2 × 10⁻²⁸ | 1.6 × 10⁻⁷ | 0.020 | 7.1 × 10⁻²¹⁸ | 5.2 × 10⁻⁵⁵ |

**How to read the result:**

- At the same positions (16–255), the loss of the two T differs by only 0.031. If positions 0–255 at T = 1,024 behaved as at T = 256 (2.895) and positions 256 and above sat at 2.766, the average would be 0.25 × 2.895 + 0.75 × 2.766 ≈ 2.798 (Formula). Composition alone explains 0.097 of the 0.105 drop.
- Tokens with about 900 tokens of context are not predicted better than tokens with about 200 (2.770 against 2.763). The distant context is not used.
- At distance 500, only head 3 still has meaningful weight (0.14); at distance 1,000 it is down to 0.020. The other five heads effectively cannot see that far.

!!! warning "Common pitfall: a lower val loss does not always mean a better model"
    ALiBi's val loss falls from 2.895 (T = 256) to 2.790 (T = 1,024), as if the long context helps. The actual cause: tokens at the start of a chunk are always hard to predict, and their share in a chunk of 1,024 is much smaller (1.6% against 6.2%). Drop positions 0–15 and the losses are almost the same: 2.852 against 2.821.

### The copy test function

**Concept.** The copy test builds a synthetic token sequence `[seg] + [filler] + [the same seg]`. `seg` is 100 tokens from a random spot in the validation data, and `filler` is N tokens from somewhere else to fill the distance, so the distance from every token in the copy to its original is D = 100 + N. `loss_asli` is the loss when predicting the first `seg`, when there is no hint yet. `loss_salin` is the loss when predicting the second `seg`. If the model can look back as far as D, the answer is already behind it, so `loss_salin` should be much lower. This is a simple version of the "needle in a haystack" test for long-context models.

**Experiment.** `copy_test(model, L, N)` builds 32 samples at random positions from a fixed seed, so every model is tested on exactly the same sequences. The first five tokens of each copy are not counted. As a check, ALiBi is tested at D = 150, still inside the training length.

??? example "Code for step 11: the copy_test function"

    ```python
    # ── copy test: bisakah model "melihat kembali" sejauh D token? ──
    #   Urutan token per sampel:  [seg (L token)] + [filler (N token)] + [seg yang SAMA]
    #     seg    : L token dari val (acak)
    #     filler : N token dari tempat lain di val (pengisi jarak)
    #     D = L + N : jarak dari setiap token di salinan ke token aslinya
    #   Model yang bisa membaca sejauh D akan menebak salinan jauh lebih baik dari aslinya,
    #   karena jawabannya sudah ada di belakang ("copy").
    #   loss_asli  : loss di seg pertama (tanpa petunjuk salinan) → patokan ±3,3
    #   loss_salin : loss di seg kedua (salinan)
    #   lewati     : 5 token pertama setiap seg tidak dihitung (model belum tahu ini salinan)
    @torch.no_grad()
    def copy_test(model, L=100, N=50, n_sampel=32, bs=8, lewati=5, seed=0):
        rng = np.random.default_rng(seed)
        model.eval()
        asli, salin = [], []
        s = L + N                                            # posisi awal salinan
        for _ in range(n_sampel // bs):
            urutan = []
            for _ in range(bs):
                a = rng.integers(0, len(val_data) - L - 1)
                f = rng.integers(0, len(val_data) - N - 1)
                seg = val_data[a:a + L].astype(np.int64)
                fil = val_data[f:f + N].astype(np.int64)
                urutan.append(np.concatenate([seg, fil, seg]))
            x = torch.from_numpy(np.stack(urutan)).to(device)          # [bs, 2L+N]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(x[:, :-1])                            # tebak token berikutnya
            y = x[:, 1:]
            l = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                                reduction="none").view(bs, -1)          # l[:, j] = loss menebak x[:, j+1]
            asli.append(l[:, lewati - 1:L - 1].mean().item())          # menebak seg pertama
            salin.append(l[:, s + lewati - 1:s + L - 1].mean().item()) # menebak salinan
        model.train()
        return float(np.mean(asli)), float(np.mean(salin))

    # ── Cek cepat pada ALiBi, D = 150 (masih di dalam 256 token) ──
    m_cek = load_ckpt("ckpt/modul2_alibi.pt")
    la, ls = copy_test(m_cek, L=100, N=50)
    print(f"alibi, D=150: loss_asli {la:.3f} | loss_salin {ls:.3f}")
    del m_cek
    ```

**Result (Measured).** ALiBi at D = 150: `loss_asli` 2.953, `loss_salin` 1.799.

**How to read the result:** `loss_salin` is 1.154 below `loss_asli`, so our 12 million parameter model has already learned to copy, and the copy test can be used to compare methods.

### Copy test for 5 models and 3 distances

**Experiment.** Learned, sinusoidal, RoPE without YaRN, RoPE + YaRN (s = 4), and ALiBi are tested at D = 150 (250 tokens in total), D = 500 (600 tokens), and D = 900 (1,000 tokens). Learned is only tested at D = 150.

??? example "Code for step 11: copy test for all models and 3 distances"

    ```python
    # ── copy test untuk semua model dan 3 jarak ──
    #   D = 150 : total 250 token (di dalam panjang training, semua model bisa)
    #   D = 500 : total 600 token;  D = 900 : total 1.000 token (learned dilewati)
    #   "rope + YaRN" : checkpoint RoPE dengan YARN = 4.0 (Bonus YaRN)
    JARAK = [(150, 50), (500, 400), (900, 800)]           # (D, N) dengan L = 100
    uji = [("learned", "ckpt/modul2_learned.pt", None), ("sinusoidal", "ckpt/modul2_sinusoidal.pt", None),
           ("rope polos", "ckpt/modul2_rope.pt", None), ("rope + YaRN", "ckpt/modul2_rope.pt", 4.0),
           ("alibi", "ckpt/modul2_alibi.pt", None)]
    hasil_copy = {}
    for label, path, faktor in uji:
        m = load_ckpt(path)
        YARN = faktor
        for D, N in JARAK:
            if label == "learned" and 2 * 100 + N - 1 > m.cfg.block_size:
                continue
            la, ls = copy_test(m, L=100, N=N)
            hasil_copy[(label, D)] = (la, ls)
            print(f"{label:12} D={D:3}: loss_asli {la:.3f} | loss_salin {ls:.3f} | turun {la - ls:+.3f}")
            log_result({"nama": label, "D": D, "loss_asli": round(la, 4), "loss_salin": round(ls, 4)},
                       path="results/modul2_copy.csv")
        YARN = None
        del m; torch.cuda.empty_cache()

    # ── Grafik: loss di salinan vs jarak ──
    plt.figure(figsize=(7, 3.8))
    for label, _, _ in uji:
        titik = [(D, hasil_copy[(label, D)][1]) for D, _ in JARAK if (label, D) in hasil_copy]
        plt.plot(*zip(*titik), "o-", label=label)
    patokan = np.mean([v[0] for v in hasil_copy.values()])
    plt.axhline(patokan, color="gray", ls="--", label=f"tanpa salinan ±{patokan:.2f}")
    plt.axvline(256, color="gray", ls=":", label="panjang training")
    plt.xlabel("jarak D ke token asli"); plt.ylabel("loss di salinan (lebih kecil = bisa copy)")
    plt.grid(alpha=0.3); plt.legend(fontsize=8); plt.title("copy test: bisakah model melihat sejauh D?"); plt.show()
    ```

**Result (Measured).**

| | `loss_asli` | D = 150 | D = 500 | D = 900 |
|---|---|---|---|---|
| learned | 3.089 | 1.982 | | |
| sinusoidal | 3.076 | 2.055 | 5.218 | 5.282 |
| RoPE without YaRN | 2.957 | 1.869 | 4.137 | 4.819 |
| RoPE + YaRN | 3.017 | 1.788 | 2.211 | 2.651 |
| ALiBi | 2.953 | 1.799 | 2.694 | 2.955 |

![Copy test: loss on the copy versus distance D](../assets/charts/modul2_copy.svg)

**How to read the result:** a `loss_salin` below `loss_asli` means the model managed to look back as far as D.

- At D = 150 every model can copy; the loss drops by 1.02–1.23 from `loss_asli`.
- Sinusoidal and RoPE without YaRN at D = 500 and 900 are worse than `loss_asli` (4.1–5.3), matching Step 9.
- ALiBi at D = 900 scores 2.955, the same as `loss_asli` (2.953). ALiBi cannot pull any information from 900 tokens back, even though its val loss is stable. At D = 500 it still manages a little (2.694), probably through head 3, whose remaining weight is still 0.14 at distance 500 (Estimate).
- RoPE + YaRN is the only one that can still copy at D = 500 (2.211) and D = 900 (2.651), without training again.
- The copy test uses only 32 samples per distance, so the numbers may shift a little with other samples.

## Step 12: choosing a position method

A model with 12.3 million parameters, 3,000 steps (24,576,000 tokens, about 0.29 epochs), seed 42, Indonesian Wikipedia (Measured):

| | learned | sinusoidal | RoPE | ALiBi | RoPE + YaRN |
|---|---|---|---|---|---|
| Type | absolute | absolute | relative | relative | relative |
| Position parameters | 98,304 | 0 | 0 | 0 | 0 |
| val loss at T = 256 | 2.993 | 3.000 | 2.903 | 2.895 | 2.959 |
| val loss at T = 1,024 | not possible | 4.458 | 3.926 | 2.790 | 2.866 |
| loss at positions 768–1,023 | | 5.135 | 4.677 | 2.770 | 2.845 |
| copy test D = 900 (`loss_salin` / `loss_asli`) | | 5.282 / 3.076 | 4.819 / 2.957 | 2.955 / 2.953 | 2.651 / 3.017 |
| time per step, measured side by side | | | 73.0 ms | 57.5 ms | |

| Method | Strengths | Weaknesses |
|---|---|---|
| Learned | simplest, one `nn.Embedding` table; almost no compute cost | adds parameters; cannot be used beyond the training length at all; about 0.09 worse than the relative methods |
| Sinusoidal | 0 parameters; can be computed for any position; lowest cost | the scale must match the token embedding; worst extrapolation (about 5.0 at positions 256 and above) |
| RoPE | the score provably depends only on distance; best quality together with ALiBi; still uses flash attention; used by most modern LLMs; mature context extension techniques | without extra techniques it breaks beyond the training length; in our implementation it is the slowest and uses about 200 MB more memory |
| ALiBi | best quality together with RoPE; drops fastest early on; the only one stable at 1,024 tokens without changes | stable because it ignores distant tokens, fails to copy at D = 900; the causal mask must be built and tested by hand; rarely used by new models |

**The choice for a model that has to read long documents: RoPE, with a context length strategy planned from the start.** Main training uses a medium context length, for example 2,048–4,096 tokens, because the cost of attention grows with T². The RoPE base is set larger than 10,000, for example 500,000 as in Llama 3, so the slow pairs turn more slowly. At the end, the model is trained further on long documents, and/or uses YaRN at inference time; Llama 3 and Qwen2.5 take this approach (Literature). ALiBi wins most of the val loss numbers in this lab, but it fails to pull information from distant parts, while RoPE with continued training has been proven in open models up to context lengths of 128 thousand tokens or more (Literature, for example Llama 3.1). ALiBi is still worth considering when the priority is stability on long texts with no budget for extra training, and the task does not need facts from distant parts of the text.

**Limits of this experiment:** one seed per method (differences below about 0.02 cannot be told apart from random variation), a small model with 3,000 steps, a training context length of 256 (real models use thousands of tokens), RoPE with base 10,000 (the worst case for extrapolation), a copy test of 32 samples per distance, and Wikipedia data only. Long technical documents, such as equipment manuals, may behave differently.

## Summary

1. Position does not need to be learned: sinusoidal 3.000 and learned 2.993 at 256 tokens, with 98,304 fewer parameters, provided sinusoidal is multiplied by 0.0314. Without that scale, training gets stuck at the unigram level (6.918 after 600 steps) (Measured).
2. The RoPE score depends only on distance: −4.9559 at positions 5, 50, 200, and 1,000, and shifting all positions by 100 changes the logits by only 2.9 × 10⁻⁶ (Measured).
3. Relative positions beat absolute ones at the training length: RoPE 2.903 and ALiBi 2.895, about 0.09 below learned and sinusoidal. RoPE and ALiBi are tied (Measured).
4. Zero parameters does not mean zero cost: in our implementation, one RoPE step takes 73.0 ms and one ALiBi step 57.5 ms, the opposite of the initial estimate (Measured).
5. At T = 1,024, learned cannot be used, sinusoidal (4.458) and RoPE (3.926) break, and ALiBi stays stable (2.790). ALiBi's drop in val loss is almost entirely an effect of how the average is composed (Measured and Formula).
6. YaRN lowers RoPE's loss at positions 256 and above from 4.277 to 2.844 without training again, at a cost of +0.056 at T = 256 (Measured).
7. Stable does not mean able to read far back: in the copy test at D = 900, ALiBi scores 2.955 (the same as without a copy, 2.953), while RoPE + YaRN can still copy (2.651) (Measured).

[Module 3](modul3.md) covers attention itself: a cost that grows with T², flash attention, the KV cache, and MHA, GQA, and MQA. Its experiments use RoPE, following the choice in Step 12.

## Exercises

1. Sinusoidal without scaling gets stuck at a loss of 6.9. Why is that number the same as the unigram loss, and not 8.3 (an even guess over all tokens)?
2. Why does RoPE rotate only q and k, not v? What would happen in the shift experiment if v were rotated too?
3. Why does YaRN leave the fast pairs (pair 0) unchanged, when Position Interpolation slows down every pair?
4. YaRN fixes extrapolation without training. Why do real models still run a short fine-tune on long documents after adding YaRN?
5. ALiBi fails the copy test at D = 900, yet its val loss at distant positions stays at about 2.77. What does val loss at distant positions actually measure?

<details>
<summary>Answer</summary>

1. The input at every position holds almost nothing but position information (99.9% of the variance), so the model hardly knows which token it is reading. The best guess without knowing the token is the frequency of each token, and the loss of that guess is the unigram loss (6.901). The model has learned something (better than 8.3), but only what can be learned without reading the tokens.
2. The attention output is a weighted average of v. If v were rotated by position *n*, the content carried to token *m* would depend on the absolute position *n*. The shift experiment would fail: shifting every position by 100 changes v, so the output changes. Position only needs to affect the weights (the scores); the content that is carried stays pure content.
3. Pair 0 turns about 40 times over 256 tokens (256 / 6.3 = 40.7), so all its angles were seen many times during training; position 1,000 brings no new angle. Slowing it down 4 times would make neighbouring tokens harder to tell apart: a distance of 1 token would look like a distance of 0.25 tokens. The model would lose local precision.
4. YaRN only makes the angles look familiar. The model has never learned to use information from hundreds or thousands of tokens back, and the treatment of the middle pairs and mscale is only an approximation. A short fine-tune (according to the YaRN paper, about 0.1% of the original training data; Literature) lets the model adapt to the new angles and learn to pull distant information.
5. Val loss at distant positions measures how well the model predicts from roughly the last 100–250 tokens, because that is all ALiBi uses. In Wikipedia, local context is enough for almost every guess. Reading far back is needed for only a small share of tokens (names, numbers, terms mentioned early on), so its effect is drowned in the average. That is why long-context models are tested with dedicated benchmarks such as needle in a haystack, RULER, or LongBench.

</details>

## Further reading

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Chapter 2, the part on token embeddings and position embeddings | explains learned positional embeddings step by step with PyTorch code, the same as the learned model in Module 2A |
| Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Chapter 3, the part on how the Transformer architecture has developed, including positional embeddings and RoPE | many illustrations; explains why modern models moved to RoPE |
| Simon J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023, free at [udlbook.github.io](https://udlbook.github.io/udlbook/) | Chapter 12, Transformers, the part on positional encoding | a tidy mathematical explanation with figures |
| Jay Alammar, *The Illustrated Transformer*, [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/) | the part on positional encoding | an easy-to-follow picture of sinusoidal, good to read alongside Step 6 |
| EleutherAI, *Rotary Embeddings: A Relative Revolution*, [blog.eleuther.ai/rotary-embeddings](https://blog.eleuther.ai/rotary-embeddings/) | the whole article | the easiest RoPE explanation to follow, including the intuition behind rotation |
| Vaswani et al., *Attention Is All You Need*, 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | the part on positional encoding | the source of the sinusoidal formula and its comparison with learned |
| Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | the part on the RoPE formulation | the primary source for RoPE |
| Press, Smith, and Lewis, *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*, 2021, [arXiv:2108.12409](https://arxiv.org/abs/2108.12409) | Figure 1 and the part on slopes | the primary source for ALiBi and its extrapolation comparison |
| Peng et al., *YaRN: Efficient Context Window Extension of Large Language Models*, 2023, [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) | the part on fast, middle, and slow pairs and mscale | the primary source for YaRN; the `beta_fast`, `beta_slow`, and mscale values in Step 10 come from here |

## Download

- [Module 2B notebook (.ipynb)](../downloads/modul2b.ipynb), without outputs.
- Prerequisites: run [Module 2A](modul2a.md) first. This notebook uses `data/*.bin`, `data/meta.json`, `tokenizer/bpe_idwiki_4000.json`, `ckpt/modul2_learned.pt`, and `results/modul2.csv` from it.
- Packages: `torch` (with CUDA), `numpy`, `pandas`, `matplotlib`, `regex`.
- Time on an RTX 4050 Laptop: three full training runs of 3–4 minutes each and two short 600-step runs of about 40 seconds each (Measured); the whole notebook takes about 20 minutes (Estimate). Highest peak memory 1,491 MB (Measured).
- Run it in a fresh kernel, from top to bottom. If the kernel restarts before Step 9, run the setup cells again, then the cells that define the position functions in Steps 6, 7, and 8 (the training cells do not need to run again because the checkpoints are saved).
- The notebook saves `ckpt/modul2_sinusoidal.pt`, `ckpt/modul2_rope.pt`, and `ckpt/modul2_alibi.pt`, appends rows to `results/modul2.csv`, and writes `results/modul2_panjang.csv` and `results/modul2_copy.csv`. The RoPE checkpoint is used by [Module 3](modul3.md).

Author: M Farhan Tandia · Licence CC BY 4.0
