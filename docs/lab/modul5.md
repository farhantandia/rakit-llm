# Modul 5 · Feed-forward network

[Modul 3](modul3.md) dan [Modul 4](modul4.md) telah menguji attention dan normalisasi di dalam block transformer. Modul 5 melanjutkan ke komponen terbesar yang tersisa di setiap block, yaitu **feed-forward network (FFN)**.

Setiap block transformer berisi dua bagian. Bagian pertama, attention, membuat setiap token mengambil informasi dari token-token sebelumnya. Bagian kedua adalah **feed-forward network (FFN)**, yang juga sering disebut MLP (multi-layer perceptron). FFN mengolah setiap token sendiri-sendiri. Di model lab kita, vektor satu token berisi 384 angka. FFN melebarkannya menjadi 1.536 angka, menerapkan fungsi aktivasi ke setiap angka, lalu menyempitkannya lagi menjadi 384 angka. Tidak ada informasi yang berpindah antar token di dalam FFN.

Cara kerjanya sederhana, tetapi FFN memegang bagian parameter terbesar. Satu layer model lab punya 589.824 parameter attention dan 1.179.648 parameter FFN (Rumus, dihitung di Langkah 1), jadi sekitar dua pertiga parameter setiap layer ada di FFN.

Modul ini membandingkan tiga generasi desain FFN:

| Generasi | Isinya | Contoh model (Literatur) |
|---|---|---|
| FFN klasik | dua matriks dengan aktivasi ReLU atau GELU di tengah | Transformer asli (ReLU), GPT-2 (GELU) |
| FFN dengan gate (GLU) | tiga matriks; satu jalur "gate" mengatur jalur lain. Versi SwiGLU memakai aktivasi SiLU | PaLM, Llama, Qwen, Mistral |
| Mixture of Experts (MoE) | beberapa FFN kecil (expert); setiap token hanya memakai sebagian dari mereka | Switch Transformer, Mixtral, DeepSeek-V3, Qwen3-MoE |

**Posisi di lab.** [Modul 4](modul4.md) menguji komponen block yang lain, yaitu normalisasi. Modul 5 memakai model RoPE dari [Modul 2B](modul2b.md) dan [Modul 3](modul3.md) dengan susunan bawaannya (LayerNorm di input attention dan FFN, atau pre-LN): GPT kecil dengan 12.158.208 parameter (sekitar 12,2 juta), 6 layer, 6 head, context length 256 token, di-train 3.000 step pada Wikipedia bahasa Indonesia, dengan val loss 2,9034. Yang diubah hanya bagian FFN. Pertanyaannya: dengan jumlah parameter yang dipakai per token sama, apakah SwiGLU dan MoE memberi val loss lebih rendah dari FFN GELU, dan berapa biaya speed dan memorinya?

## Tujuan modul

Setelah modul ini, kita bisa:

1. Menjelaskan peran FFN di block transformer, dan menghitung jumlah parameter FFN serta attention dari ukuran model.
2. Membandingkan fungsi aktivasi ReLU, GELU, dan SiLU dari nilai dan gradient-nya.
3. Menjelaskan rumus SwiGLU, kenapa ia memakai tiga matriks, dan cara memilih lebar hidden supaya jumlah parameternya sama dengan FFN klasik.
4. Membandingkan hasil training FFN GELU, ReLU, dan SwiGLU dengan jumlah parameter yang sama.
5. Menjelaskan cara kerja Mixture of Experts: router, expert, top-k, parameter aktif, dan parameter total.
6. Menjelaskan load-balancing loss, dan apa yang terjadi pada pembagian token ke expert kalau loss itu dihilangkan.

## Kenapa ini penting

| Hal | Masalahnya | Dibahas di |
|---|---|---|
| Parameter | sekitar dua pertiga parameter setiap layer ada di FFN, jadi desain FFN menentukan ke mana sebagian besar memori model pergi | Langkah 1 |
| Kualitas | GPT-2 memakai GELU, sedangkan Llama, Qwen, dan Mistral memakai SwiGLU (Literatur). Kita ingin melihat apakah bedanya terukur di model kecil | Langkah 2, 3, 4 |
| Model besar dengan biaya hitung kecil | MoE menambah parameter total tanpa menambah hitungan per token. Mixtral 8x7B menyimpan sekitar 47 miliar parameter, tetapi hanya memakai sekitar 13 miliar per token (Literatur) | Langkah 5 |
| Stabilitas MoE | tanpa aturan tambahan, router bisa mengirim hampir semua token ke sebagian kecil expert, sehingga expert lain jarang terpakai | Langkah 6 |

## Prasyarat

- **Pengetahuan:** [Modul 0](modul0.md) (alat ukur waktu, memori, dan seed), [Modul 2A](modul2a.md) (cara kerja GPT kecil dan training-nya), dan [Modul 2B](modul2b.md) (RoPE). [Modul 3](modul3.md) membantu, tetapi tidak wajib. Latar belakang MoE ada di [Teori: Fondasi](../teori/fondasi.md), bagian Mixture of Experts (MoE).
- **File dari modul sebelumnya:** kamus tokenizer `tokenizer/bpe_idwiki_4000.json` (Modul 1), data token `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Modul 2A), dan checkpoint `ckpt/modul2_rope.pt` (Modul 2B).
- **Untuk menjalankan notebook:** GPU NVIDIA yang mendukung bf16 (generasi Ampere atau lebih baru) dan sekitar 28 menit. Rincian ada di bagian Unduh.

**Kode persiapan.** Langkah 0 notebook memuat alat ukur, tokenizer dan data, model, serta fungsi training dari modul sebelumnya, lalu memeriksa checkpoint Modul 2B. Kodenya ada di blok berikut, tertutup secara bawaan.

??? example "Kode persiapan 1: alat ukur"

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

??? example "Kode persiapan 2: tokenizer dan data"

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

??? example "Kode persiapan 3: model GPT dengan FFN yang bisa dipilih"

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

??? example "Kode persiapan 4: fungsi training, evaluasi, dan generate"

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

??? example "Kode persiapan 5: cek checkpoint Modul 2B"

    ```python
    # ═══ Setup 5: cek: checkpoint RoPE dari Modul 2B dengan kelas baru harus memberi angka yang sama ═══
    model_rope = load_ckpt("ckpt/modul2_rope.pt")
    vl, bpb = evaluate(model_rope)
    print(f"rope (dari ckpt, kelas Modul 5): val_loss {vl:.4f} | bpb {bpb:.4f}   ← Modul 2B: 2.9034 | 1.2636")
    ```

## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 1 | Apa yang dikerjakan FFN, dan berapa bagian parameter model yang ada di FFN? | 58,21% parameter model dan 66,6% parameter setiap layer; mengubah satu token hanya mengubah output FFN di posisi token itu |
| 2 | Apa beda ReLU, GELU, dan SiLU? | di x = −1: ReLU 0, GELU −0,1587, SiLU −0,2689; turunan ReLU 0 di seluruh bagian negatif |
| 3 | Berapa lebar hidden SwiGLU supaya parameternya sama dengan FFN GELU? | h = 1.024, sehingga model tetap 12.158.208 parameter |
| 4 | Dengan parameter sama, mana yang terbaik: GELU, ReLU, atau SwiGLU? | val loss 2,9034 / 2,8966 / 2,8832; SwiGLU unggul −0,0202, tepat di batas seri |
| 5 | Bagaimana MoE dibanding SwiGLU dense dengan parameter aktif yang sama? | MoE 2,8271, lebih baik 0,0561; speed 0,60 kali, peak memory +459 MB |
| 6 | Apa yang terjadi tanpa load-balancing loss? | expert terbesar rata-rata 40,7% (dengan aux loss 30,4%); val loss 2,8424, seri dengan MoE ber-aux loss |
| 7 | Bagaimana kelima run dibandingkan, dan apa batasannya? | tabel akhir dan grafik val loss serta speed |

!!! note "Label angka"
    Setiap angka diberi label asalnya: **Terukur** (keluar dari notebook), **Rumus** (dihitung, hitungannya ditulis), **Perkiraan** (taksiran atau dugaan penyebab yang belum diukur), dan **Literatur** (dari paper atau technical report). Definisinya ada di [halaman utama](../index.md).

## Glosarium

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| Block, layer | Satu block transformer berisi attention dan FFN, masing-masing didahului LayerNorm dan dibungkus residual connection. Kata "layer" dipakai untuk arti yang sama. | model lab punya 6 block |
| `n_embd`, d | Panjang vektor setiap token di dalam model (dimensi model). | 384 |
| Residual connection | Output attention atau FFN dijumlahkan ke input-nya: x = x + FFN(LayerNorm(x)). | |
| Linear layer, matriks weight | Perkalian vektor dengan matriks weight: input d angka menjadi output h angka, dengan d × h parameter. Model lab memakai linear layer tanpa bias. | `nn.Linear(384, 1536, bias=False)` |
| FFN (feed-forward network), MLP | Bagian block yang mengolah setiap token sendiri-sendiri dengan dua atau tiga linear layer dan satu fungsi aktivasi. | kelas `MLP`, `SwiGLU`, `MoE` |
| Hidden, h | Lebar lapisan tengah FFN: berapa angka yang dihasilkan linear layer pertama. | 1.536 (GELU), 1.024 (SwiGLU) |
| Up projection, down projection | Linear layer yang melebarkan (d ke h) dan yang menyempitkan kembali (h ke d). | `c_fc` (up), `c_proj` (down) |
| Fungsi aktivasi | Fungsi yang diterapkan ke setiap angka secara terpisah, supaya FFN bisa menghitung lebih dari sekadar perkalian matriks. | ReLU, GELU, SiLU |
| ReLU | max(0, x): angka negatif menjadi 0, angka positif tetap. | ReLU(−1) = 0 |
| GELU | x × Φ(x). Mirip ReLU tetapi halus, dan sedikit negatif untuk x negatif kecil. | GELU(−1) = −0,1587 |
| Φ(x) | Peluang bahwa bilangan acak dari distribusi normal standar (rata-rata 0, simpangan baku 1) bernilai di bawah x. | Φ(0) = 0,5 |
| Sigmoid, σ(x) | 1 / (1 + e^(−x)): mengubah angka berapa pun menjadi antara 0 dan 1. | σ(0) = 0,5 |
| SiLU, Swish | x × σ(x). Bentuknya mirip GELU. | SiLU(−1) = −0,2689 |
| Gradient | Arah dan besar perubahan setiap weight yang membuat loss turun. Turunan fungsi aktivasi menentukan berapa gradient yang diteruskan. | turunan ReLU untuk x < 0 adalah 0 |
| Dead neuron | Neuron ReLU yang input-nya selalu negatif, sehingga output dan gradient-nya selalu 0 dan weight-nya tidak pernah di-update lagi. | Langkah 2 |
| GLU (gated linear unit) | FFN dengan dua jalur dari input yang sama: jalur gate yang lewat fungsi aktivasi dan jalur up tanpa aktivasi. Keduanya dikalikan elemen demi elemen. | Langkah 3 |
| SwiGLU | GLU dengan aktivasi SiLU: W2(SiLU(W1 x) ⊙ W3 x). | `ffn_type="swiglu"` |
| ⊙ | Perkalian elemen demi elemen: [1, 2] ⊙ [3, 4] = [3, 8]. | |
| Parameter-matched | Dua varian model dibuat dengan jumlah parameter yang sama, supaya perbedaan kualitas tidak berasal dari ukuran model. | SwiGLU dengan h = 1.024 |
| MoE (Mixture of Experts) | FFN diganti beberapa FFN kecil (expert) dan sebuah router; setiap token hanya diproses oleh sebagian expert. | 4 expert, top-2 |
| Expert | Satu FFN kecil di dalam layer MoE. Di modul ini setiap expert adalah SwiGLU dengan hidden 512. | |
| Router | Linear layer kecil yang memberi setiap token skor untuk setiap expert, lalu memilih expert yang dipakai. | `nn.Linear(384, 4)` |
| Softmax | Mengubah daftar skor menjadi peluang yang semuanya positif dan jumlahnya 1. | |
| Top-k routing | Setiap token dikirim ke k expert dengan peluang router tertinggi. Output-nya jumlah berbobot dari output k expert itu. | k = 2 |
| Parameter total, parameter aktif | Total: semua parameter yang disimpan di memori. Aktif: parameter yang benar-benar dipakai untuk menghitung satu token. Di model dense keduanya sama. | MoE lab: 19,2 juta total, 12,2 juta aktif |
| Dense, sparse | Dense: setiap token memakai semua parameter. Sparse: setiap token hanya memakai sebagian. MoE termasuk sparse. | |
| Load-balancing loss (aux loss) | Loss tambahan yang besar kalau token menumpuk di sebagian expert: N × Σ fᵢ × Pᵢ. Nilainya 1 kalau pembagiannya rata. | Langkah 5 |
| fᵢ, Pᵢ | fᵢ: bagian penugasan token yang jatuh ke expert i. Pᵢ: rata-rata peluang router untuk expert i. | rata: fᵢ = Pᵢ = 0,25 |
| `aux_coef` | Pengali aux loss sebelum dijumlahkan ke loss bahasa. | 0,01 (Langkah 5), 0 (Langkah 6) |
| Collapse (routing collapse) | Router mengirim hampir semua token ke sebagian kecil expert; expert lain jarang atau tidak pernah dipakai. | Langkah 6 |
| Capacity factor | Batas jumlah token per expert di implementasi MoE besar; token yang melebihi batas dibuang. Implementasi lab tidak memakai batas ini. | |
| Loss, val loss | Loss mengukur seberapa salah tebakan token berikutnya; makin kecil makin baik. Val loss adalah loss pada data validasi yang tidak dipakai untuk training. | 2,9034 untuk model RoPE |
| bpb (bits per byte) | Val loss dalam satuan bit per byte teks: val loss / ln 2 / rata-rata byte per token. | 1,2636 untuk model RoPE |
| Step | Satu kali update weight selama training. | 3.000 step per run |
| Seed | Angka awal pembangkit bilangan acak. Seed sama memberi weight awal dan urutan data yang sama. | 42 |
| bf16, autocast | bf16: format bilangan 16 bit. Autocast: PyTorch menjalankan matmul dalam bf16, sedangkan weight tetap disimpan dalam fp32. | |
| Speed (tok/s) | Token per detik selama training. | |
| Peak memory | Pemakaian memori GPU tertinggi selama training, dalam MB. | |
| Kernel | Satu program kecil yang dijalankan di GPU. Setiap peluncuran kernel punya biaya kecil yang tetap. | |

## Langkah 1: peran FFN dan jumlah parameternya

Di setiap block, data mengalir seperti ini:

```
x = x + attention(LayerNorm(x))     # token mengambil informasi dari token lain
x = x + FFN(LayerNorm(x))           # setiap token diolah sendiri-sendiri
```

FFN klasik di model lab terdiri dari tiga operasi untuk setiap token:

| Operasi | Isinya | Ukuran vektor satu token |
|---|---|---|
| up projection | dikalikan matriks `c_fc` berukuran 384 × 1.536 | 384 menjadi 1.536 |
| aktivasi | GELU diterapkan ke setiap angka | tetap 1.536 |
| down projection | dikalikan matriks `c_proj` berukuran 1.536 × 384 | 1.536 menjadi 384 |

Pembagian kerjanya sering dijelaskan begini: attention memindahkan informasi antar token, dan FFN mengolah informasi yang sudah terkumpul di setiap token. Penelitian interpretability menemukan bahwa banyak pengetahuan model, misalnya fakta, tersimpan di weight FFN (Literatur: Geva dkk., 2021). Modul ini tidak menguji klaim itu.

**Jumlah parameter per layer (Rumus).** Linear layer di model lab tidak memakai bias, jadi parameternya tepat input × output:

- attention: `c_attn` 384 × (3 × 384) ditambah `c_proj` 384 × 384, yaitu 4 × 384 × 384 = 589.824;
- FFN GELU: `c_fc` 384 × 1.536 ditambah `c_proj` 1.536 × 384, yaitu 2 × 384 × 1.536 = 1.179.648;
- dua LayerNorm, masing-masing 384 weight: 768.

Satu layer berisi 589.824 + 1.179.648 + 768 = 1.770.240 parameter, dan FFN memegang 1.179.648 / 1.770.240 = 66,6% di antaranya.

**Eksperimen.** Notebook menghitung parameter setiap kelompok di seluruh model. Lalu, dengan model RoPE yang sudah di-train di Modul 2B, notebook membuat input acak untuk 8 token di layer 0, membuat salinannya yang hanya berbeda di token posisi 3, dan mencatat selisih output terbesar attention dan FFN di setiap posisi.

??? example "Kode Langkah 1: parameter per kelompok dan uji per token"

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

**Hasil (Terukur):**

| Kelompok | Seluruh model | Per layer | Bagian model |
|---|---|---|---|
| embedding (`wte`, dipakai bersama `lm_head`) | 1.536.384 | | 12,64% |
| attention (`c_attn` + `c_proj`) | 3.538.944 | 589.824 | 29,11% |
| FFN (`c_fc` + `c_proj`) | 7.077.888 | 1.179.648 | 58,21% |
| LayerNorm di block (`ln_1`, `ln_2`) | 4.608 | 768 | 0,04% |
| LayerNorm akhir (`ln_f`) | 384 | | 0,00% |
| total | 12.158.208 | | |

Selisih output terbesar setelah token posisi 3 diubah:

| Posisi token | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| attention | 0 | 0 | 0 | 0,1170 | 0,0809 | 0,0606 | 0,0419 | 0,0444 |
| FFN | 0 | 0 | 0 | 4,1480 | 0 | 0 | 0 | 0 |

**Cara membaca hasil:**

- **FFN adalah kelompok parameter terbesar.** 58,21% parameter model ada di FFN, dua kali attention (29,11%). Sisanya hampir seluruhnya embedding (12,64%); LayerNorm kurang dari 0,1%. Di model besar, bagian embedding jauh lebih kecil karena jumlah layer dan `n_embd` jauh lebih besar dibanding ukuran kamus, sehingga bagian FFN mendekati dua pertiga seluruh model (Perkiraan, dari rumus yang sama).
- **FFN bekerja per token.** Mengubah token posisi 3 hanya mengubah output FFN di posisi 3. Output attention berubah di posisi 3 sampai 7, karena token-token sesudahnya melihat token 3. Posisi 0 sampai 2 tidak berubah, karena causal mask melarang mereka melihat ke depan.
- **Akibatnya untuk implementasi:** FFN untuk semua token bisa dihitung sekaligus sebagai satu perkalian matriks besar, [B × T, 384] dikali [384, 1.536]. Sifat yang sama membuat MoE di Langkah 5 bisa mengirim token yang berbeda ke expert yang berbeda.

## Langkah 2: fungsi aktivasi ReLU, GELU, dan SiLU

Tanpa fungsi aktivasi, dua linear layer berturut-turut sama saja dengan satu linear layer, karena perkalian dua matriks hasilnya tetap satu matriks. Fungsi aktivasi di antara keduanya memutus penyederhanaan itu. Tiga fungsi yang dibandingkan:

| Fungsi | Rumus | Sifat |
|---|---|---|
| ReLU | max(0, x) | sederhana; semua angka negatif menjadi 0, dan gradient-nya juga 0 di sana |
| GELU | x × Φ(x) | halus; angka negatif kecil menjadi sedikit negatif, angka negatif besar mendekati 0 |
| SiLU (Swish) | x × σ(x), dengan σ(x) = 1 / (1 + e^(−x)) | bentuknya mirip GELU; dipakai di dalam SwiGLU |

Untuk x positif besar, ketiganya hampir sama dengan x. Bedanya ada di sekitar 0 dan di bagian negatif. Contoh untuk x = −1 (Rumus):

- ReLU(−1) = max(0, −1) = 0;
- GELU(−1) = −1 × Φ(−1) = −1 × 0,1587 = −0,1587;
- SiLU(−1) = −1 × σ(−1) = −1 × 1 / (1 + e¹) = −1 × 0,2689 = −0,2689.

Gradient juga penting. Turunan ReLU untuk x negatif adalah 0, jadi neuron yang input-nya selalu negatif tidak pernah mendapat gradient dan berhenti belajar (dead neuron). GELU dan SiLU tetap memberi gradient kecil untuk x negatif.

**Eksperimen.** Notebook menghitung nilai dan turunan ketiga fungsi di sembilan titik dengan `torch.autograd`, di CPU, tanpa model.

??? example "Kode Langkah 2: nilai dan turunan ReLU, GELU, SiLU"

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

**Hasil (Terukur):**

| x | ReLU | GELU | SiLU | Turunan ReLU | Turunan GELU | Turunan SiLU |
|---|---|---|---|---|---|---|
| −3 | 0 | −0,0040 | −0,1423 | 0 | −0,0119 | −0,0881 |
| −2 | 0 | −0,0455 | −0,2384 | 0 | −0,0852 | −0,0908 |
| −1 | 0 | −0,1587 | −0,2689 | 0 | −0,0833 | 0,0723 |
| −0,5 | 0 | −0,1543 | −0,1888 | 0 | 0,1325 | 0,2600 |
| 0 | 0 | 0 | 0 | 0 | 0,5000 | 0,5000 |
| 0,5 | 0,5000 | 0,3457 | 0,3112 | 1 | 0,8675 | 0,7400 |
| 1 | 1,0000 | 0,8413 | 0,7311 | 1 | 1,0833 | 0,9277 |
| 2 | 2,0000 | 1,9545 | 1,7616 | 1 | 1,0852 | 1,0908 |
| 3 | 3,0000 | 2,9960 | 2,8577 | 1 | 1,0119 | 1,0881 |

**Cara membaca hasil:**

- **Untuk x positif besar, ketiganya hampir sama.** Di x = 3: ReLU 3, GELU 2,996, SiLU 2,858.
- **Bedanya di bagian negatif.** ReLU memotong semua angka negatif menjadi 0. GELU dan SiLU sedikit negatif lalu kembali mendekati 0. SiLU turun lebih dalam dan kembali lebih pelan: di x = −3, SiLU masih −0,14, sedangkan GELU sudah −0,004.
- **Turunan GELU dan SiLU di bagian negatif kecil, tetapi tidak 0.** Turunan itu hanya tepat 0 di titik terendah kurvanya (untuk GELU, di antara x = −1 dan x = −0,5, terlihat dari tanda turunannya yang berganti). Jadi neuron yang input-nya sedikit negatif masih mendapat gradient. Dengan ReLU, neuron itu tidak mendapat gradient sama sekali.
- Turunan GELU dan SiLU sedikit di atas 1 untuk x sekitar 1 sampai 3 (misalnya 1,0852 di x = 2 untuk GELU), karena kurvanya sedikit lebih curam dari garis y = x sebelum mendekatinya.

## Langkah 3: GLU dan SwiGLU dengan parameter yang sama

FFN klasik punya satu jalur: x dilebarkan, diberi aktivasi, lalu disempitkan. GLU memakai dua jalur paralel dari input yang sama:

- jalur **gate**: W1 x, lalu lewat fungsi aktivasi;
- jalur **up**: W3 x, tanpa aktivasi.

Kedua hasil dikalikan elemen demi elemen (⊙), lalu disempitkan dengan W2. Kalau aktivasi gate-nya SiLU, hasilnya disebut SwiGLU:

```
FFN klasik : W2 · GELU(W1 x)
SwiGLU     : W2 · ( SiLU(W1 x) ⊙ W3 x )
```

**Contoh dengan hidden 2 (Rumus).** Misalkan W1 x = [2; −1] dan W3 x = [0,5; 3]. SiLU(2) = 2 × σ(2) = 1,7616 dan SiLU(−1) = −0,2689, jadi gate = [1,7616; −0,2689]. Hasil perkaliannya [1,7616 × 0,5; −0,2689 × 3] = [0,8808; −0,8068]. Angka kedua di jalur up cukup besar (3), tetapi gate-nya kecil, jadi yang diteruskan hanya sebagian. Setiap angka di hidden punya "keran" sendiri yang besarnya dihitung dari input.

**Menjaga jumlah parameter (Rumus).** SwiGLU butuh tiga matriks: W1 dan W3 (masing-masing d × h) dan W2 (h × d). Kalau h dibiarkan 1.536, parameternya 3 × 384 × 1.536 = 1.769.472 per layer, 1,5 kali FFN GELU, dan perbandingannya jadi tidak adil. Supaya sama:

$$3 \times 384 \times h = 1.179.648 \quad\Rightarrow\quad h = 1.179.648 / 1.152 = 1.024$$

Secara umum h = 2/3 × 4d = 8/3 × d. Llama memakai aturan ini lalu membulatkan h ke atas ke kelipatan 256 supaya ukurannya cocok untuk GPU (Literatur). Untuk Llama 7B dengan d = 4.096: 8/3 × 4.096 = 10.922,7, dibulatkan menjadi 11.008.

Shazeer (2020) membandingkan beberapa varian GLU dengan jumlah parameter dan hitungan yang sama, dan melaporkan bahwa SwiGLU dan GEGLU memberi perplexity terendah (Literatur). Penulisnya menutup paper itu dengan mengakui bahwa ia tidak punya penjelasan kenapa arsitektur ini lebih baik.

**Eksperimen.** Notebook membuat model untuk empat setting FFN dan menghitung parameternya, lalu memeriksa bahwa kelas `SwiGLU` memberi output yang sama dengan rumus yang ditulis langsung memakai weight-nya.

??? example "Kode Langkah 3: parameter empat setting FFN dan cek SwiGLU"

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

**Hasil (Terukur):**

| FFN | Hidden | Matriks | Parameter FFN per layer | Parameter model |
|---|---|---|---|---|
| GELU | 1.536 | 2 | 1.179.648 | 12.158.208 |
| ReLU | 1.536 | 2 | 1.179.648 | 12.158.208 |
| SwiGLU, h = 1.536 (tidak disamakan) | 1.536 | 3 | 1.769.472 | 15.697.152 |
| SwiGLU, h = 1.024 (disamakan) | 1.024 | 3 | 1.179.648 | 12.158.208 |

Kelas `SwiGLU` dan rumus langsung memberi output identik (selisih terbesar 0). Contoh hidden 2 dari `F.silu` memberi [0,8808; −0,8068], sama dengan hitungan tangan.

**Cara membaca hasil:**

- **SwiGLU dengan h = 1.024 punya parameter yang sama persis dengan GELU dan ReLU**, yaitu 12.158.208 untuk seluruh model. Ketiga model inilah yang di-train di Langkah 4.
- Tanpa penyesuaian (h = 1.536), model SwiGLU menjadi 15.697.152 parameter, 29% lebih besar (15.697.152 / 12.158.208 = 1,29). Kalau model itu memberi val loss lebih rendah, kita tidak bisa tahu apakah penyebabnya bentuk SwiGLU atau ukuran model.
- Hidden yang lebih sempit (1.024) tidak berarti kapasitasnya lebih kecil. Parameternya sama, hanya dibagi ke tiga matriks.

## Langkah 4: training GELU, ReLU, dan SwiGLU

Ketiga FFN di-train dengan setting yang sama persis dengan Modul 2B: 3.000 step, batch 32 × 256 token, learning rate maksimal 1e-3 dengan warmup 200 step lalu cosine turun ke 1e-4, bf16, seed 42. Ketiganya punya 12.158.208 parameter, jadi perbedaan val loss berasal dari bentuk FFN.

| Run | FFN | Hidden | Parameter FFN per layer |
|---|---|---|---|
| `gelu` | GELU, 2 matriks | 1.536 | 1.179.648 |
| `relu` | ReLU, 2 matriks | 1.536 | 1.179.648 |
| `swiglu` | SwiGLU, 3 matriks | 1.024 | 1.179.648 |

Run `gelu` adalah model yang sama dengan Modul 2B. Kita men-train ulang untuk memastikan kode training notebook ini memberi angka yang sama, dan karena speed serta peak memory hanya adil dibandingkan antar run di sesi yang sama. Batas seri di lab ini: selisih val loss di bawah ±0,02 dianggap seri, karena sebesar itulah perbedaan yang bisa muncul hanya karena seed.

??? example "Kode Langkah 4: tiga run training"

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

??? example "Kode Langkah 4: tabel perbandingan dan kurva val loss"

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

**Hasil (Terukur):**

| Run | val loss | Selisih dengan `gelu` | bpb | Speed training | Peak memory | Durasi |
|---|---|---|---|---|---|---|
| `gelu` | 2,9034 | 0 | 1,2636 | 104.802 tok/s | 1.394 MB | 3,9 menit |
| `relu` | 2,8966 | −0,0068 | 1,2606 | 102.590 tok/s | 1.255 MB | 4,0 menit |
| `swiglu` | 2,8832 | −0,0202 | 1,2548 | 98.759 tok/s | 1.522 MB | 4,1 menit |

Run `gelu` memberi val loss 2,9034 dan bpb 1,2636, sama persis dengan Modul 2B. Val loss 20 batch selama training:

| Step | `gelu` | `relu` | `swiglu` |
|---|---|---|---|
| 250 | 4,604 | 4,546 | 4,513 |
| 750 | 3,881 | 3,706 | 3,690 |
| 1.500 | 3,255 | 3,220 | 3,225 |
| 2.999 | 2,942 | 2,934 | 2,922 |

**Cara membaca hasil:**

- **SwiGLU memberi val loss terendah, tetapi selisihnya tepat di batas seri.** Selisih −0,0202 hampir sama dengan batas ±0,02. Dengan satu seed per varian, kesimpulan yang aman adalah "SwiGLU tidak lebih buruk, kemungkinan sedikit lebih baik". Arahnya sama dengan Shazeer (2020), yang memakai model jauh lebih besar dan training jauh lebih panjang (Literatur).
- **ReLU dan GELU seri** (selisih −0,0068). Di model kecil ini, bentuk aktivasi di bagian negatif tidak membuat perbedaan yang terukur.
- **Keunggulan SwiGLU paling besar di awal training.** Di step 750, SwiGLU 0,19 lebih rendah dari GELU (3,690 dan 3,881). Di akhir, selisihnya tinggal 0,02. Dugaan kami, dengan learning rate dan jumlah step yang sama, ketiga model akhirnya mendekati batas yang ditentukan ukuran model dan data (Perkiraan).
- **Biaya SwiGLU: speed turun 5,8% dan peak memory naik 128 MB** dibanding GELU (98.759 / 104.802 = 0,942; 1.522 − 1.394 = 128 MB). Hitungan matmul-nya sama (Rumus: 3 × 384 × 1.024 = 2 × 384 × 1.536 perkalian per token per layer). Selisih speed kemungkinan berasal dari tiga matmul yang lebih kecil, ditambah SiLU dan perkalian elemen demi elemen (Perkiraan). Untuk memori: FFN GELU menyimpan dua tensor selebar hidden per token untuk backward, yaitu 2 × 1.536 = 3.072 angka, sedangkan SwiGLU menyimpan empat, yaitu 4 × 1.024 = 4.096 angka. Selisihnya 1.024 angka × 8.192 token per batch × 6 layer × 2 byte = 100.663.296 byte = 96 MB (Perkiraan), mendekati 128 MB yang terukur.
- **ReLU memakai memori paling sedikit** (1.255 MB, 139 MB lebih kecil dari GELU). Turunan ReLU cukup dihitung dari output-nya, yang memang sudah disimpan untuk backward `c_proj`, jadi FFN ReLU hanya menyimpan satu tensor selebar hidden. Selisihnya 1.536 angka × 8.192 token × 6 layer × 2 byte = 150.994.944 byte = 144 MB (Perkiraan, dari cara autograd PyTorch menyimpan tensor), dekat dengan 139 MB yang terukur.

## Langkah 5: Mixture of Experts

Di FFN dense, setiap token memakai semua parameter FFN. MoE mengganti satu FFN dengan beberapa FFN kecil (expert) dan sebuah router. Untuk setiap token:

1. Router (linear layer 384 × 4) memberi skor untuk setiap expert, lalu softmax mengubahnya menjadi peluang.
2. Token dikirim hanya ke top-k expert dengan peluang tertinggi. Di modul ini k = 2 dari 4 expert.
3. Output FFN adalah jumlah output kedua expert itu, masing-masing dikali bobotnya. Bobotnya adalah peluang router untuk kedua expert itu, dibagi jumlah keduanya supaya totalnya 1.

**Contoh (Rumus).** Router memberi peluang [0,40; 0,10; 0,35; 0,15] untuk expert 0 sampai 3. Top-2 adalah expert 0 (0,40) dan expert 2 (0,35). Bobotnya 0,40 / 0,75 = 0,533 dan 0,35 / 0,75 = 0,467, jadi output = 0,533 × expert0(x) + 0,467 × expert2(x). Expert 1 dan 3 tidak dihitung sama sekali untuk token ini.

<div class="viz" data-viz="moe"></div>

Karena itu ada dua jenis jumlah parameter. Parameter total menentukan memori untuk menyimpan model. Parameter aktif menentukan hitungan per token. Mixtral 8x7B punya 8 expert per layer dan memakai 2 per token: sekitar 47 miliar parameter total, sekitar 13 miliar aktif (Literatur). DeepSeekMoE memakai lebih banyak expert yang lebih kecil, ditambah expert yang selalu dipakai semua token (shared expert) (Literatur).

**Desain MoE di lab ini (Rumus).** Supaya adil dibanding SwiGLU dense, parameter aktif per token dibuat sama:

| | SwiGLU dense (Langkah 4) | MoE (Langkah 5) |
|---|---|---|
| FFN | 1 SwiGLU, h = 1.024 | 4 expert SwiGLU, masing-masing h = 512, top-2 |
| Parameter satu expert | | 3 × 384 × 512 = 589.824 |
| Parameter FFN aktif per token, per layer | 3 × 384 × 1.024 = 1.179.648 | 2 × 589.824 = 1.179.648, ditambah router 384 × 4 = 1.536 |
| Parameter FFN total per layer | 1.179.648 | 4 × 589.824 + 1.536 = 2.360.832 |

MoE ini menghitung hampir sama banyak per token dengan SwiGLU dense (selisihnya hanya router), tetapi menyimpan dua kali lebih banyak parameter FFN.

**Load-balancing loss.** Router di-train bersama model, dan ada lingkaran yang bisa terjadi: expert yang sering dipilih lebih banyak belajar, jadi makin bagus, jadi makin sering dipilih. Switch Transformer (Fedus dkk., 2021) menambahkan loss kecil untuk mencegahnya (Literatur):

$$\text{aux} = N \times \sum_i f_i \times P_i$$

N adalah jumlah expert (4). fᵢ adalah bagian penugasan yang jatuh ke expert i dalam satu batch; dengan top-2, setiap token punya 2 penugasan. Pᵢ adalah rata-rata peluang router untuk expert i. Jumlah semua fᵢ dan jumlah semua Pᵢ masing-masing 1.

Contoh (Rumus): kalau pembagiannya rata, fᵢ = Pᵢ = 0,25, dan aux = 4 × 4 × 0,25 × 0,25 = 1,0. Kalau semua token jatuh ke expert 0 dan 1 saja (f = P = [0,5; 0,5; 0; 0]), aux = 4 × (0,25 + 0,25) = 2,0. fᵢ dihitung dari pilihan top-k, jadi tidak punya gradient; gradient mengalir lewat Pᵢ dan mendorong router menurunkan peluang expert yang terlalu sering dipakai. Loss ini dikalikan `aux_coef` = 0,01 (nilai dari Switch Transformer) lalu dijumlahkan ke loss bahasa. Di lab ini aux loss dirata-rata dari keenam layer.

**Eksperimen.** Notebook menulis kelas `MoE` (router, 4 expert `SwiGLU(384, 512)`, top-2, aux loss), memeriksanya pada 4 token dengan router acak, lalu men-train model MoE dengan `aux_coef` = 0,01 dan setting lain sama dengan Langkah 4. Setelah training, pembagian penugasan ke setiap expert diukur pada 20 batch pertama data validasi (20 × 32 × 256 = 163.840 token).

!!! warning "Implementasi ini dibuat mudah dibaca, bukan cepat"
    Kelas `MoE` memakai loop Python melewati 4 expert di setiap layer, dan `torch.where` membuat CPU menunggu GPU setiap kali, karena jumlah token per expert harus diketahui dulu. Implementasi untuk model besar memakai kernel khusus yang menghitung semua expert sekaligus (misalnya grouped GEMM) dan membagi expert ke beberapa GPU. Speed MoE di lab ini lebih rendah dari yang bisa dicapai.

??? example "Kode Langkah 5: kelas MoE dan cek pada 4 token"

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

??? example "Kode Langkah 5: training MoE dengan aux loss"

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

??? example "Kode Langkah 5: pembagian token ke expert"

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

**Hasil cek kelas `MoE` (Terukur dan Rumus):**

| Model | Parameter total | Parameter aktif | FFN total per layer | FFN aktif per layer |
|---|---|---|---|---|
| SwiGLU dense, h = 1.024 | 12.158.208 | 12.158.208 | 1.179.648 | 1.179.648 |
| MoE 4 × 512, top-2 | 19.245.312 | 12.167.424 | 2.360.832 | 1.181.184 |

Selisih parameter aktif kedua model hanya router: 6 layer × 1.536 = 9.216 (12.167.424 − 12.158.208). Pada 4 token dengan router acak, output `MoE` untuk token pertama sama dengan rumus jumlah berbobot dua expert yang dihitung manual (selisih 6,0 × 10⁻⁸, rounding fp32). Contoh token 0: peluang expert 3 dan expert 0 adalah 0,348 dan 0,240, jumlahnya 0,588, jadi bobotnya 0,348 / 0,588 = 0,592 dan 0,240 / 0,588 = 0,408 (Rumus), sama dengan output kelas.

**Hasil training (Terukur):**

| Run | Parameter total | Parameter aktif | val loss | bpb | Speed training | Peak memory | Durasi |
|---|---|---|---|---|---|---|---|
| `swiglu` (Langkah 4) | 12.158.208 | 12.158.208 | 2,8832 | 1,2548 | 98.759 tok/s | 1.522 MB | 4,1 menit |
| `moe` | 19.245.312 | 12.167.424 | 2,8271 | 1,2304 | 58.938 tok/s | 1.981 MB | 6,9 menit |

Selama training, aux loss (rata-rata 6 layer, batch training) berada di range 1,015–1,095, dan bagian expert terbesar turun dari 40–44% di 200 step pertama menjadi 32–34% di 1.000 step terakhir.

**Pembagian penugasan per expert, 20 batch validasi (Terukur):**

| Layer | e0 | e1 | e2 | e3 | Terbesar | Terkecil | aux |
|---|---|---|---|---|---|---|---|
| 0 | 24,2% | 27,4% | 24,8% | 23,7% | 27,4% | 23,7% | 1,000 |
| 1 | 21,6% | 21,7% | 24,4% | 32,3% | 32,3% | 21,6% | 1,035 |
| 2 | 30,2% | 29,7% | 12,0% | 28,1% | 30,2% | 12,0% | 1,090 |
| 3 | 22,0% | 25,0% | 29,0% | 23,9% | 29,0% | 22,0% | 1,026 |
| 4 | 30,4% | 24,5% | 19,6% | 25,5% | 30,4% | 19,6% | 1,054 |
| 5 | 16,8% | 26,5% | 32,9% | 23,8% | 32,9% | 16,8% | 1,102 |

Dengan top-2 dan 4 expert, pembagian rata berarti 25% per expert. Batas terburuknya 50%: kalau semua token memilih dua expert yang sama, kedua expert itu masing-masing 50% dan dua lainnya 0%.

**Cara membaca hasil:**

- **MoE lebih baik dari SwiGLU dense dengan parameter aktif yang sama.** Selisih −0,0561 hampir tiga kali batas seri ±0,02. Hitungan per token hampir sama, tetapi setiap layer punya dua kali lebih banyak parameter FFN untuk dipilih.
- **Angka di tabel pembagian adalah bagian dari penugasan, bukan dari token.** Setiap token punya 2 penugasan, jadi bagian token yang memakai sebuah expert adalah 2 kali angka di tabel. Expert 2 di layer 2 mendapat 12,0% penugasan, artinya dipakai oleh 24% token.
- **Semua expert terpakai di semua layer.** Bagian terkecil 12,0% dan terbesar 32,9%. Pembagiannya tidak rata sempurna (aux 1,000 sampai 1,102), dan itu wajar: koefisien 0,01 hanya mendorong ke arah rata. Router tetap boleh mengirim lebih banyak token ke expert yang lebih berguna untuk loss bahasa.
- **Biaya MoE di lab ini:** speed 0,60 kali SwiGLU dense (58.938 / 98.759) dan peak memory naik 459 MB (1.981 − 1.522). Weight, gradient, dan dua state AdamW dalam fp32 untuk 7.087.104 parameter tambahan (6 layer × 1.181.184) butuh sekitar 108 MB dengan 16 byte per parameter. Sisanya kemungkinan tensor sementara routing yang disimpan untuk backward (Perkiraan; peak memory tidak dipecah per tensor). Speed kemungkinan besar turun karena loop Python dan `torch.where` di setiap layer (Perkiraan; waktu per bagian tidak diukur terpisah).

## Langkah 6: MoE tanpa load-balancing loss

Langkah 5 memakai aux loss dengan koefisien 0,01. Di langkah ini koefisiennya 0: aux loss tetap dihitung dan dicetak, tetapi tidak ikut di backward, jadi router memilih expert hanya berdasarkan loss bahasa. Kalau lingkaran "expert yang sering dipilih makin bagus, makin sering dipilih" benar-benar terjadi, pembagian penugasan akan makin tidak rata selama training.

**Eksperimen.** Config sama dengan Langkah 5 kecuali `aux_coef` = 0, juga 3.000 step dengan seed 42.

??? example "Kode Langkah 6: training MoE tanpa aux loss"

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

??? example "Kode Langkah 6: pembagian token dengan dan tanpa aux loss"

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

**Hasil (Terukur):**

| Run | `aux_coef` | val loss | bpb | Speed training | Peak memory | Durasi |
|---|---|---|---|---|---|---|
| `moe` (Langkah 5) | 0,01 | 2,8271 | 1,2304 | 58.938 tok/s | 1.981 MB | 6,9 menit |
| `moe_noaux` | 0 | 2,8424 | 1,2370 | 50.375 tok/s | 2.131 MB | 8,1 menit |

Selama training `moe_noaux`, aux loss naik dari 1,021 di step 0 menjadi 1,251 di step 100, lalu bertahan di range 1,175–1,353 sampai akhir. Bagian expert terbesar sudah 48% di step 100 dan bertahan di 41–48%. Pada `moe`, angka yang sama 32–44%.

Pembagian penugasan `moe_noaux`, 20 batch validasi:

| Layer | e0 | e1 | e2 | e3 | Terbesar | Terkecil | aux |
|---|---|---|---|---|---|---|---|
| 0 | 30,8% | 30,6% | 22,3% | 16,3% | 30,8% | 16,3% | 1,018 |
| 1 | 13,7% | 17,5% | 26,7% | 42,1% | 42,1% | 13,7% | 1,289 |
| 2 | 7,3% | 40,3% | 32,4% | 20,0% | 40,3% | 7,3% | 1,264 |
| 3 | 9,4% | 39,2% | 26,6% | 24,9% | 39,2% | 9,4% | 1,165 |
| 4 | 17,9% | 14,4% | 46,2% | 21,5% | 46,2% | 14,4% | 1,368 |
| 5 | 45,7% | 39,2% | 11,2% | 3,9% | 45,7% | 3,9% | 1,500 |

| Rata-rata 6 layer | `aux_coef` 0,01 | `aux_coef` 0 |
|---|---|---|
| bagian expert terbesar | 30,4% | 40,7% |
| aux loss | 1,051 | 1,268 |
| expert terkecil dari semua layer | 12,0% (layer 2) | 3,9% (layer 5) |

**Cara membaca hasil:**

- **Tanpa load-balancing loss, pembagian token jauh lebih tidak rata, tetapi tidak collapse total.** Di layer 5, expert 0 dan 1 menerima 84,9% penugasan (45,7% + 39,2%), dan expert 3 hanya 3,9%, artinya hanya 7,8% token yang memakainya. Layer ini sudah dekat dengan keadaan terburuk top-2 (aux 2,0). Layer 0 tetap cukup rata (aux 1,018).
- **Ketidakseimbangan muncul sangat cepat.** Di step 100, bagian expert terbesar sudah 48% dan tidak pernah kembali rata. Ini cocok dengan lingkaran yang dijelaskan di Langkah 5.
- **Kualitasnya seri.** Selisih val loss +0,0153 (2,8424 dan 2,8271), di bawah batas ±0,02, dengan satu seed. Keduanya tetap jauh lebih baik dari SwiGLU dense (2,8832). Dugaan kami, dengan expert yang lebih banyak atau training yang lebih panjang, expert yang hampir tidak terpakai akan makin terasa sebagai parameter yang sia-sia (Perkiraan).
- **Model besar tetap butuh load balancing.** Di MoE besar, expert dibagi ke beberapa GPU, dan setiap expert punya kapasitas token per batch (capacity factor). Kalau token menumpuk, GPU yang memegang expert populer menjadi antrean, GPU lain menganggur, dan token yang melebihi kapasitas dibuang (Literatur: Switch Transformer). Implementasi lab ini tidak punya kapasitas dan berjalan di satu GPU, jadi masalah ini tidak muncul di sini.
- **Speed dan memori `moe_noaux` lebih buruk** (50.375 dan 58.938 tok/s; 2.131 dan 1.981 MB), padahal hitungan totalnya sama. Penyebabnya belum kami periksa. Dugaan kami, ukuran tensor per expert yang sangat berbeda antar layer dan antar step membuat memory allocator PyTorch menyimpan lebih banyak blok berbagai ukuran. Run ini juga berjalan paling akhir, jadi suhu GPU bisa ikut berpengaruh (Perkiraan, belum diukur).

## Langkah 7: perbandingan kelima run

Semua run berjalan di sesi notebook yang sama, dengan seed, data, learning rate, dan jumlah step yang sama, jadi speed dan peak memory bisa dibandingkan langsung.

??? example "Kode Langkah 7: tabel akhir kelima run"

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

**Hasil (Terukur):**

| Run | FFN | Parameter total | Parameter aktif | val loss | Selisih dengan `gelu` | bpb | Speed training | Peak memory | Durasi |
|---|---|---|---|---|---|---|---|---|---|
| `gelu` | GELU, h = 1.536 | 12.158.208 | 12.158.208 | 2,9034 | 0 | 1,2636 | 104.802 tok/s | 1.394 MB | 3,9 menit |
| `relu` | ReLU, h = 1.536 | 12.158.208 | 12.158.208 | 2,8966 | −0,0068 | 1,2606 | 102.590 tok/s | 1.255 MB | 4,0 menit |
| `swiglu` | SwiGLU, h = 1.024 | 12.158.208 | 12.158.208 | 2,8832 | −0,0202 | 1,2548 | 98.759 tok/s | 1.522 MB | 4,1 menit |
| `moe` | MoE 4 × 512, top-2, aux 0,01 | 19.245.312 | 12.167.424 | 2,8271 | −0,0763 | 1,2304 | 58.938 tok/s | 1.981 MB | 6,9 menit |
| `moe_noaux` | MoE 4 × 512, top-2, aux 0 | 19.245.312 | 12.167.424 | 2,8424 | −0,0610 | 1,2370 | 50.375 tok/s | 2.131 MB | 8,1 menit |

![Val loss per jenis FFN, 3.000 step](../assets/charts/modul5_val.svg)

![Speed training per jenis FFN](../assets/charts/modul5_speed.svg)

| Pertanyaan | Jawaban di lab ini | Seberapa yakin |
|---|---|---|
| GELU atau ReLU? | seri (−0,0068) | satu seed; selisih jauh di bawah ±0,02 |
| SwiGLU atau GELU? | SwiGLU sedikit lebih baik (−0,0202), terutama di awal training | tepat di batas seri; perlu 2–3 seed; arahnya sama dengan Literatur |
| MoE atau dense, dengan parameter aktif sama? | MoE lebih baik (−0,0561 dibanding SwiGLU dense) | hampir tiga kali batas seri, satu seed |
| Perlu load-balancing loss? | tanpa aux loss, penugasan jauh lebih tidak rata (expert terbesar rata-rata 40,7% dan 30,4%), tetapi val loss seri (+0,0153) | satu seed |

**Cara membaca hasil:**

- **MoE menukar memori dengan kualitas.** Hitungan per token tetap, tetapi semua expert harus disimpan di memori GPU, saat training maupun saat model dipakai. Di lab ini parameter yang disimpan naik dari 12,2 juta menjadi 19,2 juta (1,58 kali). Itu sebabnya Mixtral 8x7B butuh memori seperti model sekitar 47 miliar parameter, walaupun hitungan per token-nya seperti model sekitar 13 miliar parameter (Literatur).
- **Untuk FFN dense, SwiGLU dengan hidden sekitar 8/3 × d adalah pilihan yang aman.** Di lab ini SwiGLU tidak lebih buruk dari GELU, dan di Literatur lebih baik. Biayanya 5,8% speed dan 128 MB peak memory.
- **Kalau memakai MoE, tetap pakai load balancing.** Di lab ini kualitasnya seri, tetapi di model besar dengan beberapa GPU, ketidakseimbangan menurunkan speed dan membuat token dibuang (Literatur).

**Batasan:**

| Batasan | Dampaknya |
|---|---|
| Model kecil (12,2 juta parameter aktif), 3.000 step, 1 seed per varian | selisih di bawah ±0,02 dianggap seri; hasil SwiGLU tepat di batas itu |
| Hanya 4 expert dengan top-2 | MoE besar memakai 8 sampai ratusan expert; collapse dan pengaruh load balancing bisa jauh lebih besar di sana |
| Implementasi MoE dengan loop Python | speed MoE di lab ini lebih rendah dari implementasi dengan kernel khusus; angka speed hanya berlaku untuk implementasi ini |
| Tanpa capacity factor dan satu GPU | masalah token dibuang dan GPU yang menganggur tidak muncul, jadi manfaat load balancing untuk speed tidak terlihat |
| Laptop (RTX 4050, WSL2) | speed dipengaruhi suhu dan daya; perbedaan speed beberapa persen bisa berasal dari kondisi GPU |
| Penyebab speed dan memori `moe_noaux` yang lebih buruk | belum diperiksa; penjelasan di Langkah 6 masih dugaan |

## Ringkasan

1. **FFN memegang bagian parameter terbesar**: 58,21% parameter model dan 66,6% parameter setiap layer. FFN bekerja per token: mengubah satu token hanya mengubah output FFN di posisi itu.
2. **ReLU memotong angka negatif, GELU dan SiLU tidak.** Di x = −1: ReLU 0, GELU −0,1587, SiLU −0,2689. GELU dan SiLU tetap memberi gradient kecil untuk x negatif.
3. **SwiGLU butuh hidden 1.024 (8/3 × 384) supaya parameternya sama dengan FFN GELU**: 12.158.208 parameter untuk ketiga model dense.
4. **Dengan parameter sama, SwiGLU 2,8832, ReLU 2,8966, GELU 2,9034.** SwiGLU unggul −0,0202, tepat di batas seri ±0,02; ReLU dan GELU seri. SwiGLU 5,8% lebih lambat dan memakai 128 MB lebih banyak.
5. **MoE 4 × 512 top-2 memberi 2,8271**, 0,0561 lebih baik dari SwiGLU dense dengan parameter aktif yang sama. Biayanya 19,2 juta parameter total, speed 0,60 kali, dan peak memory +459 MB dengan implementasi loop sederhana.
6. **Tanpa load-balancing loss, expert terbesar rata-rata 40,7% (dengan aux loss 30,4%)**, dan satu expert di layer 5 hanya mendapat 3,9% penugasan. Val loss 2,8424, seri dengan MoE ber-aux loss.

Modul berikutnya, [Modul 6](modul6.md), membahas resep training: biaya komputasi, presisi, learning rate, schedule, dan ukuran model.

## Latihan

**1.** Model dengan d = 512 memakai FFN GELU dengan hidden 4d, tanpa bias. Berapa parameter attention (Q, K, V, dan output) dan parameter FFN per layer? Berapa persen bagian FFN, tanpa menghitung LayerNorm?

<details markdown="1"><summary>Jawaban</summary>

Attention: 4 × 512 × 512 = 1.048.576. FFN: 2 × 512 × 2.048 = 2.097.152. Bagian FFN: 2.097.152 / (1.048.576 + 2.097.152) = 2/3 = 66,7%. Perbandingan ini selalu 2 : 1 untuk FFN klasik dengan hidden 4d, berapa pun d-nya.

</details>

**2.** Untuk d = 512, berapa hidden SwiGLU supaya parameter FFN-nya sama dengan FFN GELU hidden 4d? Berapa hasilnya kalau dibulatkan ke atas ke kelipatan 256 seperti Llama, dan berapa parameter FFN-nya sekarang?

<details markdown="1"><summary>Jawaban</summary>

3 × 512 × h = 2 × 512 × 2.048, jadi h = 2/3 × 2.048 = 1.365,3. Dibulatkan ke kelipatan 256 menjadi 1.536. Parameter FFN-nya 3 × 512 × 1.536 = 2.359.296, sekitar 12,5% lebih banyak dari 2.097.152. Llama menerima tambahan ini demi ukuran matriks yang cocok untuk GPU.

</details>

**3.** Sebuah layer MoE punya 8 expert SwiGLU dengan d = 512 dan hidden 1.024 per expert, top-2, dan router tanpa bias. Hitung parameter total dan parameter aktif per token untuk layer itu.

<details markdown="1"><summary>Jawaban</summary>

Satu expert: 3 × 512 × 1.024 = 1.572.864. Router: 512 × 8 = 4.096. Total: 8 × 1.572.864 + 4.096 = 12.587.008. Aktif per token: 2 × 1.572.864 + 4.096 = 3.149.824.

</details>

**4.** Di satu batch, layer MoE dengan 4 expert memberi f = [0,40; 0,30; 0,20; 0,10] dan P = [0,35; 0,30; 0,20; 0,15]. Hitung aux loss-nya. Lebih besar atau lebih kecil dari keadaan rata?

<details markdown="1"><summary>Jawaban</summary>

4 × (0,40 × 0,35 + 0,30 × 0,30 + 0,20 × 0,20 + 0,10 × 0,15) = 4 × (0,14 + 0,09 + 0,04 + 0,015) = 4 × 0,285 = 1,14. Lebih besar dari 1,0 (rata), jadi aux loss mendorong router menurunkan peluang expert 0.

</details>

**5.** MoE di Langkah 5 punya parameter aktif hampir sama dengan SwiGLU dense. Sebutkan dua alasan kenapa speed-nya di lab ini tetap lebih rendah.

<details markdown="1"><summary>Jawaban</summary>

Pertama, implementasi lab memakai loop Python melewati 4 expert di setiap layer; setiap expert menjalankan kernel sendiri untuk matriks yang lebih kecil, dan `torch.where` membuat CPU menunggu GPU. Kedua, ada pekerjaan tambahan yang tidak ada di model dense: router, softmax, `topk`, mengambil token per expert, dan menjumlahkan hasilnya kembali ke posisi token asal. Implementasi produksi mengurangi sebagian besar biaya ini dengan kernel khusus, tetapi tidak menghilangkannya seluruhnya.

</details>

## Bacaan lanjutan

Buku dan artikel di bagian atas tabel menjelaskan topik modul ini dengan bahasa yang mudah diikuti. Paper di bagian bawah adalah sumber asli tekniknya.

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Bab 4, *Implementing a GPT model from scratch to generate text*: bagian feed forward network dengan aktivasi GELU | membangun FFN GELU dengan PyTorch langkah demi langkah, sama dengan FFN bawaan di modul ini |
| Jay Alammar dan Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Bab 3, *Looking Inside Large Language Models*: komponen transformer block, termasuk feedforward neural network | gambar yang jelas tentang posisi FFN di dalam block dan alur data per token |
| Maarten Grootendorst, *A Visual Guide to Mixture of Experts (MoE)*, newsletter, 2024 | seluruh artikel: router, top-k, load balancing, capacity | penjelasan visual MoE yang mudah diikuti; cocok dibaca sebelum Langkah 5 |
| Hugging Face, *Mixture of Experts Explained*, blog, 2023, [huggingface.co/blog/moe](https://huggingface.co/blog/moe) | bagian load balancing, Switch Transformer, dan fine-tune MoE | ringkasan sejarah dan masalah praktis MoE |
| Dan Hendrycks dan Kevin Gimpel, *Gaussian Error Linear Units (GELUs)*, 2016, [arXiv:1606.08415](https://arxiv.org/abs/1606.08415) | definisi GELU | sumber asli GELU |
| Prajit Ramachandran, Barret Zoph, dan Quoc V. Le, *Searching for Activation Functions*, 2017, [arXiv:1710.05941](https://arxiv.org/abs/1710.05941) | definisi Swish | sumber nama Swish untuk SiLU |
| Yann Dauphin dkk., *Language Modeling with Gated Convolutional Networks*, 2016, [arXiv:1612.08083](https://arxiv.org/abs/1612.08083) | definisi gated linear unit | sumber asli GLU |
| Noam Shazeer, *GLU Variants Improve Transformer*, 2020, [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) | tabel perbandingan ReLU, GELU, Swish, GEGLU, dan SwiGLU dengan hidden 2/3 | sumber asli SwiGLU dan cara menyamakan parameter di Langkah 3; paper pendek |
| Hugo Touvron dkk., *LLaMA: Open and Efficient Foundation Language Models*, 2023, [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) | bagian arsitektur: SwiGLU dengan dimensi 2/3 × 4d | contoh model terbuka yang mempopulerkan SwiGLU |
| Mor Geva dkk., *Transformer Feed-Forward Layers Are Key-Value Memories*, 2021, [arXiv:2012.14913](https://arxiv.org/abs/2012.14913) | analisis apa yang disimpan weight FFN | sumber klaim bahwa FFN menyimpan pola dan pengetahuan (Langkah 1) |
| Noam Shazeer dkk., *Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*, 2017, [arXiv:1701.06538](https://arxiv.org/abs/1701.06538) | router dengan top-k dan masalah keseimbangan expert | sumber awal MoE untuk model bahasa |
| William Fedus, Barret Zoph, dan Noam Shazeer, *Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity*, 2021, [arXiv:2101.03961](https://arxiv.org/abs/2101.03961) | rumus load-balancing loss dan koefisiennya | sumber rumus aux loss di Langkah 5 |
| Albert Jiang dkk., *Mixtral of Experts*, 2024, [arXiv:2401.04088](https://arxiv.org/abs/2401.04088) | arsitektur 8 expert top-2, parameter total dan aktif, analisis routing | contoh MoE terbuka dengan top-2 seperti lab ini, dalam skala besar |
| Damai Dai dkk., *DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models*, 2024, [arXiv:2401.06066](https://arxiv.org/abs/2401.06066) | fine-grained expert dan shared expert | arah desain MoE yang dipakai banyak model terbaru |

## Unduh

- [Notebook Modul 5 (.ipynb)](../downloads/modul5.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 1](modul1.md), [Modul 2A](modul2a.md), dan [Modul 2B](modul2b.md) dulu. Notebook ini memakai `tokenizer/bpe_idwiki_4000.json`, `data/*.bin`, `data/meta.json`, dan `ckpt/modul2_rope.pt`. Langkah 0 notebook memuat semua alat dan memeriksa bahwa checkpoint Modul 2B memberi val loss 2,9034.
- Paket: `torch` dengan CUDA (lab ini memakai 2.14.0), `numpy`, `pandas`, `matplotlib`, `regex`. GPU harus mendukung bf16 (generasi Ampere atau lebih baru).
- Waktu di RTX 4050 Laptop: 5 run training, 3,9 + 4,0 + 4,1 + 6,9 + 8,1 = 27,0 menit (Terukur); seluruh notebook sekitar 28,3 menit.
- Jalankan sel dari atas ke bawah. Kelas `MoE` baru didefinisikan di Langkah 5, dan Langkah 6 memakai hasil Langkah 5. Kalau kernel di-restart, mulai lagi dari Langkah 0.
- Hasil dicatat ke `results/modul5.csv` dan `results/modul5_experts.csv`; checkpoint ke `ckpt/modul5_*.pt`.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
