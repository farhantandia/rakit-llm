# Modul 4 · Normalisasi

[Modul 3](modul3.md) menguji mekanisme attention dan menemukan bahwa menambahkan normalisasi pada query dan key (QK-norm) menjaga training tetap stabil di learning rate 30 kali normal. Modul 4 melanjutkan ke komponen pengaman berikutnya di dalam setiap block transformer: lapisan **normalisasi** utama.

**Normalisasi** adalah operasi yang mengembalikan sebuah vektor ke skala yang tetap. Di model GPT, setiap token diwakili satu vektor berisi 384 angka (di model lab). Vektor ini melewati 6 Block berturut-turut, dan setiap Block menambahkan hasil attention dan MLP (multilayer perceptron, jaringan saraf dua lapis di dalam Block) ke vektor itu. Tanpa pengaman, besar angka-angka di vektor bisa terus berubah dari layer ke layer. Lapisan normalisasi menghitung ukuran vektor lalu membaginya, sehingga layer berikutnya selalu menerima input dengan skala yang mirip.

Contoh kecil: vektor [1, 2, 3, 4] dan [100, 200, 300, 400] punya pola yang sama, tetapi skalanya berbeda 100 kali. Setelah LayerNorm, keduanya menjadi vektor yang sama: [−1,3416; −0,4472; 0,4472; 1,3416] (Rumus, dihitung di Langkah 1).

Modul 4 menjawab dua pertanyaan desain untuk lapisan norm di setiap Block:

| Pertanyaan | Pilihan yang diuji | Dipakai oleh (Literatur) |
|---|---|---|
| Rumus normalisasi apa? | LayerNorm (kurangi rata-rata, bagi simpangan baku) atau RMSNorm (hanya bagi akar rata-rata kuadrat) | GPT-2 memakai LayerNorm; Llama, Qwen, dan OLMo 2 memakai RMSNorm |
| Di mana norm dipasang di dalam Block? | post-LN (sesudah penjumlahan residual), pre-LN (di input attention dan MLP), atau reordered (di output attention dan MLP) | Transformer asli 2017: post-LN; GPT-2 dan Llama: pre-LN; OLMo 2: reordered |

Semua eksperimen memakai model lab yang sama dengan Modul 2B dan Modul 3: GPT kecil dengan sekitar 12,2 juta parameter, 6 layer, 6 head, posisi dengan RoPE, context length 256 token, di-train 3.000 step pada Wikipedia bahasa Indonesia. Model RoPE dari [Modul 2B](modul2b.md) memakai pre-LN dengan LayerNorm, dan hasilnya, val loss 2,9034, menjadi pembanding. Semua angka Terukur berasal dari laptop dengan GPU NVIDIA RTX 4050 Laptop (6 GB).

## Tujuan modul

Setelah modul ini, kita bisa:

1. Menghitung LayerNorm dan RMSNorm dengan tangan untuk vektor kecil, dan menjelaskan peran mean, variance, eps, gamma, dan beta.
2. Menjelaskan kenapa activation di residual stream berubah skala dari layer ke layer, dengan angka terukur dari model yang sudah di-train.
3. Mengukur speed LayerNorm dan RMSNorm di GPU, dan menghitung jumlah parameter setiap lapisan norm.
4. Menuliskan rumus post-LN, pre-LN, dan reordered norm, dan menjelaskan apa yang terjadi pada norm akhir sebelum `lm_head` di setiap susunan.
5. Mengukur gradient per Block saat inisialisasi, dan membandingkan hasil training 3.000 step keempat varian.
6. Menjalankan stress test learning rate tinggi dan menghitung loss spike dengan definisi yang jelas.

## Kenapa ini penting

Lapisan norm hanya berisi 4.992 dari 12.158.208 parameter model lab (0,04%), tetapi posisinya menentukan apakah training berjalan stabil.

| Hal | Masalahnya | Contoh nyata | Dibahas di |
|---|---|---|---|
| Skala activation | tanpa norm, besar activation berubah dari layer ke layer, sehingga layer berikutnya menerima input dengan skala yang tidak bisa ditebak | | Langkah 1 |
| Biaya | norm dijalankan 13 kali di setiap forward pass model lab; di model besar ratusan kali | Llama dan Qwen memilih RMSNorm sebagian karena lebih sederhana (Literatur) | Langkah 2 |
| Stabilitas training | post-LN, susunan Transformer asli, dikenal sulit di-train tanpa warmup dan di model dalam | GPT-2 dan Llama pindah ke pre-LN; OLMo 2 memakai reordered norm bersama QK-norm (Literatur) | Langkah 3, 4, dan 5 |

## Prasyarat

- **Pengetahuan:** [Modul 0](modul0.md) (alat ukur `bench`, `peak_mb`, `set_seed`, `log_result`), [Modul 2A](modul2a.md) (cara kerja GPT kecil dan training), dan [Modul 2B](modul2b.md) (RoPE). [Modul 3](modul3.md) Langkah 6 tentang QK-norm membantu, tetapi tidak wajib. Teori pre-norm dan RMSNorm ada di [Fondasi transformer](../teori/fondasi.md), bagian komponen yang diganti di LLM modern. Semua istilah dijelaskan di Glosarium.
- **File dari modul sebelumnya:** `tokenizer/bpe_idwiki_4000.json` (Modul 1), `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Modul 2A), dan `ckpt/modul2_rope.pt` (Modul 2B).
- **Hardware:** GPU NVIDIA yang mendukung bf16, yaitu generasi Ampere (RTX 30xx, A100) atau yang lebih baru. Peak memory training sekitar 1,4 GB.
- **Waktu:** 4 training 3.000 step dan 6 training pendek 1.000 step, sekitar 28 menit di laptop kami. Rinciannya ada di bagian Unduh.

Langkah 0 di notebook memuat ulang kode Modul 0 sampai Modul 2B, dengan dua field baru di `GPTConfig`:

| Field | Nilai | Artinya |
|---|---|---|
| `norm_type` | `"layer"` (bawaan) | `nn.LayerNorm(384, bias=False)`: LayerNorm dengan gamma saja, tanpa beta, sama dengan Modul 2B |
| | `"rms"` | `nn.RMSNorm(384)` |
| `norm_pos` | `"pre"` (bawaan) | x ← x + f(Norm(x)), susunan Modul 2B |
| | `"post"` | x ← Norm(x + f(x)) |
| | `"reordered"` | x ← x + Norm(f(x)) |

Di sini f adalah attention atau MLP. Kedua jenis norm memakai eps yang sama, `NORM_EPS = 1e-5`. Urutan pembuatan modul di `Block` tidak diubah, sehingga dengan seed yang sama weight awal setiap varian sama persis. Di post-LN, norm akhir `ln_f` diganti `nn.Identity()`; alasannya dijelaskan di Langkah 3. `train_model` mencatat loss dan grad norm setiap step untuk menghitung loss spike di Langkah 5. Checkpoint `ckpt/modul2_rope.pt` yang dimuat dengan kelas baru memberi val loss 2,9034 dan bpb 1,2636, sama persis dengan Modul 2B (Terukur).

| Varian | Norm | Posisi | Parameter | Parameter norm | Lapisan norm |
|---|---|---|---|---|---|
| `pre_ln` | layer | pre | 12.158.208 | 4.992 | 13 |
| `post_ln` | layer | post | 12.157.824 | 4.608 | 12 |
| `pre_rms` | rms | pre | 12.158.208 | 4.992 | 13 |
| `reordered_rms` | rms | reordered | 12.158.208 | 4.992 | 13 |

Setiap lapisan norm punya 384 gamma. Tiga varian punya 2 × 6 + 1 = 13 lapisan norm, jadi 13 × 384 = 4.992 parameter norm (Rumus). `post_ln` tidak punya `ln_f`, jadi 12 × 384 = 4.608. `pre_ln` dan `pre_rms` sama jumlah parameternya karena LayerNorm di model lab tidak memakai beta.

??? example "Kode persiapan 1: alat ukur, tokenizer, dan data"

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


??? example "Kode persiapan 2: model GPT dengan norm_type dan norm_pos"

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


??? example "Kode persiapan 3: training, evaluasi, generate, dan cek checkpoint Modul 2B"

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


## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 1 | Apa yang dihitung LayerNorm dan RMSNorm, dan kenapa activation perlu dinormalisasi? | [1, 2, 3, 4] menjadi [−1,3416; −0,4472; 0,4472; 1,3416] dan [0,3651; 0,7303; 1,0954; 1,4606]; rms residual stream naik 2,3 kali dari Block 0 ke Block 5 |
| 2 | Seberapa cepat LayerNorm dibanding RMSNorm, dan berapa parameternya? | sama cepat: 1.574,7 µs dan 1.584,9 µs untuk forward + backward; RMSNorm manual 1,55 kali lebih lambat |
| 3 | Bagaimana posisi norm mengubah gradient setiap Block saat inisialisasi? | pre-LN terbesar di Block awal, post-LN di Block akhir; di 6 layer ketimpangannya di bawah 2,5 kali |
| 4 | Varian mana yang memberi val loss terbaik setelah 3.000 step? | `post_ln` 2,8815, `pre_rms` 2,9006 (seri), `pre_ln` 2,9034, `reordered_rms` 3,2492 |
| 5 | Varian mana yang tetap belajar di learning rate 3 dan 10 kali normal? | hanya pre-LN; post-LN macet di loss sekitar 6,9 |

!!! note "Label angka"
    Setiap angka diberi label **Terukur** (keluar dari notebook), **Rumus** (dihitung, hitungannya ditulis), **Perkiraan** (taksiran atau dugaan yang belum diukur), atau **Literatur** (dari paper atau technical report model lain). Penjelasannya ada di [halaman depan](../index.md). Semua training memakai satu seed (42); selisih val loss di bawah ±0,02 dianggap seri, karena perbedaan sebesar itu bisa muncul hanya dari pergantian seed.

## Glosarium

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| Normalisasi (norm) | Operasi yang mengubah skala sebuah vektor ke ukuran tetap, dengan membaginya dengan ukuran vektor itu sendiri. | `nn.LayerNorm(384)` |
| Activation | Hasil antara di dalam model: vektor yang keluar dari setiap layer. | vektor 384 angka per token |
| Residual connection, residual stream | Residual connection: output sublayer ditambahkan ke inputnya (x + f(x)). Residual stream: vektor x yang terus dijumlahi dari Block ke Block. | `x = x + self.attn(...)` |
| Sublayer | Bagian di dalam Block yang dibungkus residual connection: attention dan MLP. | `self.attn`, `self.mlp` |
| Block | Satu lapisan Transformer: attention dan MLP, masing-masing dengan residual connection dan norm. | `model.h[0]` sampai `model.h[5]` |
| MLP (multilayer perceptron) | Jaringan saraf dua lapis di setiap Block: 384 → 1.536 → 384 angka, dengan GELU di tengah. | `self.mlp` |
| d | Jumlah angka di vektor yang dinormalisasi. | d = 384 di model lab; d = 4 di contoh tangan |
| Mean, variance, simpangan baku | Mean: jumlah semua angka dibagi d. Variance: rata-rata kuadrat selisih setiap angka dengan mean (dibagi d). Simpangan baku: akar variance. | untuk [1, 2, 3, 4]: 2,5; 1,25; 1,1180 |
| RMS (root mean square) | √(rata-rata x²): ukuran besar vektor tanpa mengurangi mean. | RMS [1, 2, 3, 4] = √7,5 = 2,7386 |
| eps (epsilon) | Angka kecil yang ditambahkan sebelum akar supaya tidak terjadi pembagian dengan 0. | `NORM_EPS = 1e-5` |
| x_hat | Vektor setelah dinormalisasi, sebelum dikalikan gamma. | |
| Gamma, beta | Gamma (`weight`): pengali per angka yang ikut di-train, awalnya 1. Beta (`bias`): penambah per angka, awalnya 0. RMSNorm hanya punya gamma. | 384 gamma per lapisan norm |
| LayerNorm | Kurangi mean, bagi simpangan baku, kalikan gamma, tambah beta. | `nn.LayerNorm(384, bias=False)` |
| RMSNorm | Bagi dengan RMS, kalikan gamma; tanpa mengurangi mean dan tanpa beta. | `nn.RMSNorm(384)` |
| Invarian | Tidak berubah walaupun input diubah dengan cara tertentu. | LayerNorm invarian terhadap perkalian dan pergeseran |
| Post-LN, pre-LN, reordered norm | Post-LN: x ← Norm(x + f(x)). Pre-LN: x ← x + f(Norm(x)). Reordered: x ← x + Norm(f(x)). | `norm_pos="post"`, `"pre"`, `"reordered"` |
| Norm akhir (`ln_f`), `lm_head`, logits | `ln_f`: norm sesudah Block terakhir. `lm_head`: lapisan terakhir yang mengubah vektor 384 angka menjadi 4.001 logits, skor untuk setiap token di kamus. | `nn.Identity()` di post-LN |
| Weight tying | `lm_head` memakai weight yang sama dengan embedding token. | `self.lm_head.weight = self.wte.weight` |
| Inisialisasi | Pemberian nilai awal acak ke weight sebelum training. | distribusi normal dengan simpangan baku 0,02 |
| Gradient, grad norm | Gradient: arah dan besar perubahan setiap weight yang menurunkan loss. Grad norm: √(jumlah kuadrat semua gradient). | grad norm per Block di Langkah 3 |
| Vanishing gradient, exploding gradient | Gradient yang mengecil atau membesar berlebihan saat dialirkan mundur melewati banyak layer. | |
| Gradient clipping | Kalau grad norm lebih dari 1,0, semua gradient dikecilkan supaya grad norm menjadi 1,0. Grad norm yang dicetak adalah nilai sebelum dipotong. | `clip_grad_norm_(..., 1.0)` |
| Learning rate (lr), warmup, cosine | Learning rate: besar perubahan weight per step. Warmup: lr dinaikkan pelan dari hampir 0. Cosine: setelah warmup, lr turun mengikuti kurva cosinus. | lr maks 1e-3, warmup 200 step |
| Loss spike, divergen, nan | Loss spike: loss yang tiba-tiba melonjak (definisi di Langkah 5). Divergen: loss naik terus. nan: hasil hitungan yang rusak. | |
| Stress test | Eksperimen yang sengaja dibuat berat untuk memancing masalah stabilitas. | lr 3e-3 dan 1e-2 di Langkah 5 |
| Microbenchmark | Pengukuran speed satu operasi kecil secara terpisah dari model utuh. | satu lapisan norm di Langkah 2 |
| Forward pass, backward pass | Forward: menghitung output dan loss. Backward: menghitung gradient. | |
| Autocast, bf16, fp32 | Autocast: PyTorch memilih format angka per operasi. Matmul berjalan di bf16 (16 bit); LayerNorm dan RMSNorm di fp32 (32 bit). | `torch.autocast("cuda", dtype=torch.bfloat16)` |
| Kernel, fused kernel | Kernel: satu program kecil di GPU. Fused kernel: beberapa operasi digabung dalam satu kernel. | `nn.RMSNorm` dibanding RMSNorm manual |
| Memory-bound | Operasi yang waktunya habis untuk membaca dan menulis memori. Norm termasuk jenis ini. | |
| µs, GB/s | µs: mikrodetik. GB/s: gigabyte per detik, kecepatan membaca dan menulis memori. | |
| tok/s, peak memory | Token per detik (speed training) dan pemakaian memori GPU tertinggi. | |
| Val loss, bpb | Loss pada data validasi; bpb (bits per byte) adalah val loss / ln 2 / byte per token. | 2,9034 dan 1,2636 untuk model RoPE |
| Seed, checkpoint | Seed: angka awal pembangkit bilangan acak. Checkpoint: file berisi config dan weight model. | seed 42; `ckpt/modul4_pre_ln.pt` |
| Forward hook | Fungsi yang dipanggil otomatis setiap kali sebuah modul PyTorch selesai menghitung output. | mencatat rms residual stream di Langkah 3 |
| Rata-rata bergerak | Rata-rata dari w angka terakhir, digeser satu per satu, supaya kurva loss mudah dibaca. | w = 50 step |
| QK-norm | RMSNorm pada q dan k sebelum skor attention dihitung (Modul 3 Langkah 6). | dipakai OLMo 2 bersama reordered norm |

## Langkah 1: apa itu normalisasi

Setiap token diwakili vektor x berisi d = 384 angka. Setiap Block menambahkan sesuatu ke vektor ini lewat residual connection: x ← x + attention(...), lalu x ← x + MLP(...). Karena setiap Block menambahkan, bukan mengganti, ukuran x cenderung berubah dari Block ke Block, dan weight yang berubah selama training ikut menggeser skala output setiap layer. Lapisan norm membagi vektor dengan ukurannya sendiri, sehingga input setiap sublayer selalu punya skala yang mirip. Normalisasi di LLM dihitung per token: setiap vektor 384 angka dinormalisasi sendiri, tidak dicampur dengan token lain.

**LayerNorm** (Ba, Kiros, dan Hinton, 2016) dan **RMSNorm** (Zhang dan Sennrich, 2019), untuk vektor x berisi d angka:

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \text{mean}}{\sqrt{\text{var} + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

Bedanya dua: RMSNorm tidak mengurangi mean dan tidak punya beta. Gamma awalnya 1 dan beta awalnya 0, jadi di awal training y = x_hat; keduanya memberi model jalan untuk mengembalikan skala atau pergeseran tertentu. eps mencegah pembagian dengan 0: untuk [5, 5, 5, 5] variance-nya 0. Model lab memakai eps = 1e-5 = 0,00001. Zhang dan Sennrich (2019) berargumen bahwa manfaat utama LayerNorm berasal dari pembagian dengan ukuran vektor, bukan dari pengurangan mean, dan bahwa membuang satu reduksi membuat hitungannya lebih murah (Literatur). Langkah 2 mengukur apakah ini terasa di GPU laptop.

<div class="viz" data-viz="norm"></div>

Ilustrasi ini juga memperlihatkan tiga posisi norm yang dibandingkan di Langkah 3.

**Contoh tangan untuk x = [1, 2, 3, 4] (Rumus, eps diabaikan).**

LayerNorm: mean = 10 / 4 = 2,5; selisih dengan mean [−1,5; −0,5; 0,5; 1,5]; var = (2,25 + 0,25 + 0,25 + 2,25) / 4 = 1,25; simpangan baku √1,25 = 1,1180; x_hat = [−1,3416; −0,4472; 0,4472; 1,3416].

RMSNorm: rata-rata x² = (1 + 4 + 9 + 16) / 4 = 7,5; rms = √7,5 = 2,7386; x_hat = [0,3651; 0,7303; 1,0954; 1,4606].

**Eksperimen 1.** Kedua norm dihitung langkah demi langkah dengan operasi tensor biasa dan dengan `nn.LayerNorm(4)` serta `nn.RMSNorm(4)`, lalu x, x × 100, dan x + 10 dinormalisasi untuk menguji invarian.

??? example "Kode Langkah 1: contoh tangan LayerNorm dan RMSNorm"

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


**Hasil (Terukur):**

| Perhitungan | Hasil |
|---|---|
| mean, var, √(var + eps) | 2,5000; 1,2500; 1,1180 |
| rata-rata x², rms | 7,5000; 2,7386 |
| LayerNorm manual dan `nn.LayerNorm` | [−1,3416; −0,4472; 0,4472; 1,3416], selisih terbesar 0 |
| RMSNorm manual dan `nn.RMSNorm` | [0,3651; 0,7303; 1,0954; 1,4606], selisih terbesar 0 |
| output LayerNorm | mean 0,0000, variance 1,0000 |
| output RMSNorm | mean 0,9129, rata-rata kuadrat 1,0000 |
| LayerNorm dengan gamma = 2, beta = 1 | [−1,6833; 0,1056; 1,8944; 3,6833] |

| Input | LayerNorm(input) | RMSNorm(input) |
|---|---|---|
| x = [1, 2, 3, 4] | [−1,3416; −0,4472; 0,4472; 1,3416] | [0,3651; 0,7303; 1,0954; 1,4606] |
| x × 100 | [−1,3416; −0,4472; 0,4472; 1,3416] | [0,3651; 0,7303; 1,0954; 1,4606] |
| x + 10 | [−1,3416; −0,4472; 0,4472; 1,3416] | [0,8765; 0,9562; 1,0359; 1,1155] |

**Cara membaca hasil:**

- Hitungan tangan, kode manual, dan modul PyTorch memberi angka yang sama. `nn.LayerNorm` dan `nn.RMSNorm` menghitung persis rumus LayerNorm dan RMSNorm di awal Langkah 1.
- Output LayerNorm selalu punya mean 0 dan variance 1. Output RMSNorm hanya dijamin punya rata-rata kuadrat 1; mean-nya boleh bukan 0 (di sini 0,9129).
- Dengan gamma = 2 dan beta = 1, angka pertama menjadi 2 × (−1,3416) + 1 = −1,6832, sama dengan −1,6833 kecuali pembulatan (Rumus).
- Kedua norm invarian terhadap perkalian: x × 100 memberi output yang sama dengan x.
- Hanya LayerNorm yang invarian terhadap pergeseran. Untuk x + 10 = [11, 12, 13, 14], rata-rata kuadratnya 157,5 dan rms-nya √157,5 = 12,55, sehingga angka pertama menjadi 11 / 12,55 = 0,8765 (Rumus): pergeseran +10 mendominasi rms. Pengalaman model besar menunjukkan kehilangan sifat ini tidak merugikan (Literatur: Zhang dan Sennrich, 2019; dipakai Llama dan OLMo 2).

**Eksperimen 2: activation di residual stream berubah skala.** Model lab memakai pre-LN: setiap sublayer menerima Norm(x), tetapi residual stream x sendiri tidak pernah dinormalisasi. Fungsi `rms_per_block` menjalankan model pada 8 chunk pertama data validasi dan mencatat rms(x) = √(rata-rata x²) dari semua 786.432 angka di x (8 × 256 × 384) setelah embedding, setelah setiap Block, dan setelah `ln_f`. Fungsi ini dijalankan untuk model baru dengan seed 42 yang belum di-train dan untuk model RoPE Modul 2B.

??? example "Kode Langkah 1: rms residual stream setelah setiap Block"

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


**Hasil (Terukur):**

| Titik | rms, model awal | rms, sudah di-train | Nilai mutlak terbesar, sudah di-train |
|---|---|---|---|
| embedding | 0,0201 | 0,0460 | 0,2 |
| setelah Block 0 | 0,0527 | 0,8034 | 10,4 |
| setelah Block 1 | 0,0751 | 0,9543 | 12,5 |
| setelah Block 2 | 0,0926 | 1,0856 | 19,6 |
| setelah Block 3 | 0,1087 | 1,2721 | 19,1 |
| setelah Block 4 | 0,1227 | 1,4263 | 22,0 |
| setelah Block 5 | 0,1355 | 1,8345 | 26,3 |
| setelah `ln_f` | 0,9997 | 1,6483 | 14,0 |

**Cara membaca hasil:**

- **Model awal.** rms embedding 0,0201 sesuai inisialisasi (simpangan baku 0,02). Setiap Block menambahkan sedikit, sehingga rms naik pelan sampai 0,1355 setelah Block 5, 6,7 kali embedding (Rumus). `ln_f` mengembalikannya ke 0,9997.
- **Model yang sudah di-train.** Block 0 menaikkan rms dari 0,0460 ke 0,8034, 17 kali lipat. Dari Block 0 ke Block 5, rms naik lagi 1,8345 / 0,8034 = 2,3 kali, dan nilai mutlak terbesar naik dari 10,4 ke 26,3 (Rumus).
- Pre-LN tidak mencegah pertumbuhan ini, karena residual stream sendiri tidak dinormalisasi. Yang dijaga adalah input setiap sublayer dan input `lm_head` (lewat `ln_f`). rms setelah `ln_f` di model yang sudah di-train adalah 1,6483, bukan 1, karena gamma `ln_f` ikut di-train.

## Langkah 2: speed dan jumlah parameter

Norm hampir tidak menghitung apa-apa: untuk setiap angka hanya ada beberapa penjumlahan dan perkalian, ditambah satu akar per vektor. Waktunya lebih banyak habis untuk membaca input dari memori GPU dan menulis output, jadi norm termasuk memory-bound. RMSNorm menghemat satu reduksi, tetapi tetap membaca dan menulis jumlah byte yang sama, sehingga penghematannya di GPU bisa kecil.

**Parameter per lapisan norm (Rumus, d = 384):**

| Lapisan | Parameter | Hitungan |
|---|---|---|
| LayerNorm dengan gamma dan beta | 768 | 384 gamma + 384 beta |
| LayerNorm tanpa bias (model lab, `bias=False`) | 384 | 384 gamma |
| RMSNorm | 384 | 384 gamma |

Karena model lab memakai LayerNorm tanpa bias, perbedaan `pre_ln` dan `pre_rms` di modul ini hanya pada rumus: dikurangi mean atau tidak.

**Eksperimen.** Input `x` berbentuk `[32, 256, 384]` dalam bf16, yaitu 32 × 256 × 384 = 3.145.728 angka × 2 byte = 6 MB (Rumus), sama dengan satu activation saat training. Empat lapisan norm diukur dengan `bench` (median 100 kali setelah 10 kali warmup), forward saja dan forward + backward, di dalam autocast bf16. `RMSNormManual` menulis rumus RMSNorm dengan operasi PyTorch biasa, sebagai pembanding untuk melihat manfaat fused kernel. Kecepatan baca-tulis dihitung sebagai (byte `x` + byte output) / waktu forward.

??? example "Kode Langkah 2: microbenchmark lapisan norm"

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


**Hasil (Terukur):**

| Lapisan norm | Parameter | Format output | Forward | Forward + backward | Kecepatan baca-tulis forward |
|---|---|---|---|---|---|
| LayerNorm (gamma + beta) | 768 | fp32 | 298,7 µs | 1.652,4 µs | 63,2 GB/s |
| LayerNorm tanpa bias | 384 | fp32 | 356,4 µs | 1.574,7 µs | 53,0 GB/s |
| RMSNorm (`nn.RMSNorm`) | 384 | fp32 | 377,1 µs | 1.584,9 µs | 50,0 GB/s |
| RMSNorm manual | 384 | bf16 | 443,6 µs | 2.455,2 µs | 28,4 GB/s |

**Cara membaca hasil:**

- **LayerNorm dan RMSNorm praktis sama cepat.** Untuk forward + backward, RMSNorm 1.584,9 µs dan LayerNorm tanpa bias 1.574,7 µs, selisih 0,6%. Di forward saja, LayerNorm dengan beta malah paling cepat (298,7 µs). Di smoke test sebelum run ini, LayerNorm tanpa bias mencatat 1.483,4 µs dan RMSNorm 1.589,2 µs, jadi variasi antar run sekitar ±10% sudah lebih besar dari selisih kedua norm. Di GPU ini, dengan kernel bawaan PyTorch, menghemat satu reduksi tidak membuat norm terasa lebih cepat.
- **Kenapa?** Kecepatan baca-tulis yang terukur hanya 50–63 GB/s, sedangkan bandwidth memori RTX 4050 Laptop sekitar 192 GB/s (Literatur, spesifikasi NVIDIA: GDDR6 96 bit). Waktunya habis untuk memindahkan data dan menjalankan kernel. Di dalam autocast, PyTorch menjalankan LayerNorm dan RMSNorm di fp32: input bf16 diubah ke fp32 dan output ditulis dalam fp32 (4 byte per angka), sehingga byte yang dipindahkan lebih banyak dari yang dihitung di kolom GB/s (Perkiraan).
- **Fused kernel penting.** RMSNorm manual (5 operasi terpisah) butuh 2.455,2 µs, 1,55 kali `nn.RMSNorm` (Rumus), karena setiap operasi membaca dan menulis tensor 3,1 juta angka. Kalau menulis RMSNorm sendiri, pakai `nn.RMSNorm` atau `F.rms_norm`.
- **Parameter.** Beta menggandakan parameter LayerNorm (768 dan 384), tetapi parameter norm hanya 0,04% dari model. Model modern memilih RMSNorm lebih karena kesederhanaan dan hasil empiris di model besar (Literatur).

## Langkah 3: posisi norm dan gradient saat inisialisasi

Untuk satu sublayer f (attention atau MLP), dengan x_l residual stream sebelum sublayer, ada tiga susunan yang dipakai model terkenal:

| Susunan | Rumus | Dipakai oleh (Literatur) |
|---|---|---|
| Post-LN | x_(l+1) = Norm(x_l + f(x_l)) | Transformer asli (Vaswani dkk., 2017), BERT |
| Pre-LN | x_(l+1) = x_l + f(Norm(x_l)) | GPT-2, GPT-3, Llama, Qwen |
| Reordered norm | x_(l+1) = x_l + Norm(f(x_l)) | OLMo 2 (Team OLMo, 2025) |

```mermaid
flowchart LR
  subgraph post["Post-LN"]
    A1[x] --> F1[f] --> P1((+)) --> N1[Norm] --> O1[x berikutnya]
    A1 --> P1
  end
  subgraph pre["Pre-LN"]
    A2[x] --> N2[Norm] --> F2[f] --> P2((+)) --> O2[x berikutnya]
    A2 --> P2
  end
  subgraph reo["Reordered"]
    A3[x] --> F3[f] --> N3[Norm] --> P3((+)) --> O3[x berikutnya]
    A3 --> P3
  end
```

- **Post-LN** menormalkan residual stream itu sendiri setelah setiap sublayer, jadi gradient dari loss ke Block awal harus melewati 2 lapisan norm per Block. Xiong dkk. (2020) menunjukkan bahwa saat inisialisasi gradient post-LN di layer dekat output besar, sehingga training butuh warmup yang hati-hati (Literatur).
- **Pre-LN** hanya menormalkan input sublayer. Residual stream tidak pernah disentuh norm, jadi ada jalur langsung dari loss ke embedding. Menurut Xiong dkk. (2020), gradient pre-LN saat inisialisasi lebih merata dan training bisa berjalan tanpa warmup (Literatur).
- **Reordered norm** menormalkan output sublayer sebelum ditambahkan. Residual stream tetap tidak dinormalisasi, tetapi setiap Block menambahkan vektor yang skalanya terkunci (rms ≈ gamma). Tim OLMo 2 memilih susunan ini bersama QK-norm karena training model 7 dan 13 miliar parameter mereka lebih stabil (Literatur).

**Norm akhir `ln_f` sebelum `lm_head`:**

| Susunan | `ln_f` di model lab | Alasan |
|---|---|---|
| Post-LN | tidak ada (`nn.Identity()`) | output Block terakhir baru keluar dari `ln_2`, jadi sudah dinormalisasi; Transformer asli juga tidak punya norm akhir |
| Pre-LN | ada | residual stream tidak pernah dinormalisasi dan skalanya berubah dari Block ke Block (Langkah 1); GPT-2 menambahkan norm akhir karena alasan ini |
| Reordered | ada | sama dengan pre-LN: residual stream dijumlahi tanpa norm; OLMo 2 juga memakai norm akhir |

**Eksperimen 1: gradient per Block, model 6 layer.** `grad_per_block(cfg)` membuat model baru dengan seed 42, menjalankan satu forward dan satu backward pada 32 chunk pertama data validasi (batch yang sama untuk semua varian), lalu menghitung grad norm semua parameter di setiap Block. Forward hook mencatat rms residual stream setelah setiap Block. Belum ada weight yang diubah.

??? example "Kode Langkah 3: grad norm per Block saat inisialisasi"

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


**Hasil (Terukur):**

| Block | `pre_ln` | `post_ln` | `pre_rms` | `reordered_rms` |
|---|---|---|---|---|
| Block 0 | 2,8349 | 0,1092 | 2,8186 | 3,4451 |
| Block 1 | 2,4203 | 0,1083 | 2,4120 | 2,9386 |
| Block 2 | 2,1507 | 0,1097 | 2,1547 | 2,1371 |
| Block 3 | 1,8409 | 0,1081 | 1,8437 | 1,7631 |
| Block 4 | 1,6972 | 0,1093 | 1,7012 | 1,6044 |
| Block 5 | 1,5237 | 0,1687 | 1,5312 | 1,4435 |
| Block 5 / Block 0 | 0,54 | 1,55 | 0,54 | 0,42 |
| embedding dan `lm_head` | 1,1483 | 0,8388 | 1,1560 | 1,1432 |
| seluruh model | 5,3320 | 0,8896 | 5,3272 | 5,8433 |
| loss awal | 8,3755 | 8,6567 | 8,3769 | 8,3828 |

rms residual stream setelah setiap Block saat inisialisasi:

| Block | `pre_ln` | `post_ln` | `pre_rms` | `reordered_rms` |
|---|---|---|---|---|
| Block 0 | 0,0527 | 1,0000 | 0,0527 | 0,5634 |
| Block 1 | 0,0749 | 1,0000 | 0,0749 | 1,5196 |
| Block 2 | 0,0928 | 1,0000 | 0,0929 | 2,0643 |
| Block 3 | 0,1091 | 1,0000 | 0,1090 | 2,5049 |
| Block 4 | 0,1233 | 1,0000 | 0,1232 | 2,8702 |
| Block 5 | 0,1360 | 1,0000 | 0,1361 | 3,1974 |

**Cara membaca hasil:**

- `pre_ln` dan `pre_rms` hampir identik: saat inisialisasi gamma = 1, dan residual stream yang hampir tidak punya mean membuat kedua norm menghitung hal yang hampir sama.
- Skala residual stream berbeda jauh antar susunan. Post-LN selalu 1,0000. Pre-LN kecil (0,05–0,14), karena embedding berawal dari rms 0,02. Reordered tumbuh cepat, dari 0,56 setelah Block 0 sampai 3,20 setelah Block 5, karena setiap sublayer menambahkan vektor yang sudah dinormalisasi.
- Turunan Norm(x) terhadap x sebanding dengan 1 / rms(x). Di pre-LN, rms sekitar 0,05–0,14, sehingga gradient yang lewat norm diperbesar sekitar 7–20 kali (Perkiraan, dari rumus turunan norm). Ini sebabnya grad norm Block pre-LN (1,5–2,8) jauh lebih besar dari post-LN (0,11–0,17). Besar mutlaknya tidak terlalu penting karena gradient clipping memotong grad norm seluruh model ke 1,0.
- Yang lebih penting adalah perbandingan antar Block, karena satu learning rate dipakai untuk semua Block. Di post-LN, Block 5 sekitar 1,55 kali Block 0–4, sesuai arah Xiong dkk. (2020) (Literatur). Di pre-LN kebalikannya: Block 0 menerima 1 / 0,54 = 1,9 kali Block 5. Dengan 6 layer, kedua ketimpangan ini masih di bawah 2,5 kali.
- Loss awal ketiga varian dengan norm akhir sekitar 8,38, dekat ln 4.001 = 8,29 (Rumus: loss kalau semua token ditebak dengan peluang sama). `post_ln` sedikit lebih tinggi (8,66).

**Eksperimen 2: pengaruh kedalaman.** Menurut Xiong dkk. (2020), masalah post-LN makin berat kalau model makin dalam (Literatur). `grad_per_block` dijalankan untuk `post_ln`, `pre_ln`, dan `reordered_rms` dengan 6, 12, dan 24 layer, dengan batch 8 chunk supaya model 24 layer muat di memori. Inisialisasi `c_proj` mengikuti jumlah layer (simpangan baku 0,02 / √(2 × n_layer)), sama seperti GPT-2.

??? example "Kode Langkah 3: pengaruh kedalaman"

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


**Hasil (Terukur):**

| Varian | Layer | Grad norm Block pertama | Grad norm Block terakhir | Terakhir / pertama | Grad norm seluruh model |
|---|---|---|---|---|---|
| `post_ln` | 6 | 0,1386 | 0,1930 | 1,39 | 1,1779 |
| `pre_ln` | 6 | 3,3312 | 1,5952 | 0,48 | 5,9898 |
| `reordered_rms` | 6 | 4,7745 | 1,6464 | 0,34 | 7,5850 |
| `post_ln` | 12 | 0,1387 | 0,1871 | 1,35 | 1,1985 |
| `pre_ln` | 12 | 4,2995 | 1,6904 | 0,39 | 9,1190 |
| `reordered_rms` | 12 | 6,4642 | 1,7097 | 0,26 | 11,3920 |
| `post_ln` | 24 | 0,1359 | 0,1877 | 1,38 | 1,2848 |
| `pre_ln` | 24 | 5,2944 | 1,6617 | 0,31 | 13,9052 |
| `reordered_rms` | 24 | 7,7532 | 1,6392 | 0,21 | 16,0858 |

**Cara membaca hasil:**

- Post-LN hampir tidak berubah dari 6 sampai 24 layer: rasio terakhir / pertama tetap sekitar 1,4, grad norm seluruh model sekitar 1,2.
- Pre-LN dan reordered: Block pertama mendapat gradient makin besar kalau model makin dalam (pre-LN 3,33 → 4,30 → 5,29), sedangkan Block terakhir tetap sekitar 1,6–1,7. Grad norm seluruh model pre-LN naik 13,91 / 5,99 = 2,3 kali dari 6 ke 24 layer, dekat √4 = 2 (Rumus).
- Hasil ini tidak cocok sepenuhnya dengan Xiong dkk. (2020), yang memperkirakan gradient layer terakhir pre-LN mengecil dan masalah post-LN membesar kalau L naik (Literatur). Dua perbedaan setup yang mungkin menjelaskan (Perkiraan): analisis paper mengasumsikan input berskala sekitar 1, sedangkan embedding model lab berawal dari rms 0,02; dan di sini yang diukur grad norm seluruh Block, bukan satu matriks weight.
- Gradient di step pertama tidak cukup untuk menebak varian mana yang stabil. Langkah 4 dan 5 menjawabnya dengan training sungguhan.

## Langkah 4: training 3.000 step

Gradient saat inisialisasi hanya menggambarkan step pertama. Langkah ini men-train keempat varian dengan setting yang sama persis dengan Modul 2B: 3.000 step, lr maks 1e-3, warmup 200 step, cosine ke 1e-4, seed 42, batch 32 × 256 token.

| Varian | `norm_type` | `norm_pos` | Keterangan |
|---|---|---|---|
| `pre_ln` | layer | pre | model RoPE Modul 2B, di-train ulang di sesi ini |
| `post_ln` | layer | post | susunan Transformer asli, tanpa norm akhir |
| `pre_rms` | rms | pre | sama dengan `pre_ln`, LayerNorm diganti RMSNorm |
| `reordered_rms` | rms | reordered | susunan OLMo 2, tetapi tanpa QK-norm |

`pre_ln` di-train ulang karena speed dan peak memory hanya adil dibandingkan dalam satu sesi, dan untuk menguji bahwa kode notebook ini mereproduksi Modul 2B. Hasilnya val loss 2,9034, selisih +0,0000 dengan Modul 2B (Terukur).

??? example "Kode Langkah 4: training empat varian"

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


??? example "Kode Langkah 4: tabel perbandingan dan kurva loss"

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


**Hasil (Terukur):**

| Varian | val loss | bpb | Selisih dengan `pre_ln` | Penilaian | Speed | Peak memory | Parameter | Durasi |
|---|---|---|---|---|---|---|---|---|
| `pre_ln` | 2,9034 | 1,2636 | 0 | acuan | 104.959 tok/s | 1.399 MB | 12.158.208 | 3,9 menit |
| `post_ln` | 2,8815 | 1,2540 | −0,0219 | lebih baik, tipis | 99.598 tok/s | 1.388 MB | 12.157.824 | 4,1 menit |
| `pre_rms` | 2,9006 | 1,2624 | −0,0028 | seri | 89.481 tok/s | 1.400 MB | 12.158.208 | 4,6 menit |
| `reordered_rms` | 3,2492 | 1,4141 | +0,3458 | lebih buruk | 95.167 tok/s | 1.399 MB | 12.158.208 | 4,3 menit |

![Val loss per posisi normalisasi, 3.000 step](../assets/charts/modul4_val.svg)

val loss (20 batch) selama training:

| Step | `pre_ln` | `post_ln` | `pre_rms` | `reordered_rms` |
|---|---|---|---|---|
| 250 | 4,604 | 4,611 | 4,596 | 5,236 |
| 1.000 | 3,587 | 3,428 | 3,575 | 4,150 |
| 2.000 | 3,096 | 3,058 | 3,093 | 3,537 |
| 2.999 | 2,942 | 2,921 | 2,941 | 3,304 |

Grafik grad norm di notebook (sebelum clipping, rata-rata bergerak 50 step): `post_ln` paling rendah (sekitar 0,5–0,6), `pre_ln` dan `pre_rms` berimpit (sekitar 0,6–0,65), dan `reordered_rms` paling tinggi (sekitar 0,85, dengan puncak sekitar 2,2 di sekitar step 150).

**Cara membaca hasil:**

- **LayerNorm atau RMSNorm: seri.** `pre_rms` berbeda −0,0028 dari `pre_ln`, jauh di bawah ±0,02, dan kurva keduanya berimpit di semua step.
- **Post-LN tidak gagal di setting normal.** Dengan 6 layer, lr 1e-3, dan warmup 200 step, `post_ln` malah paling baik: 2,8815, lebih rendah 0,0219. Selisih ini hanya sedikit di atas batas seri dan baru dari satu seed, jadi kesimpulan yang aman adalah "tidak lebih buruk, mungkin sedikit lebih baik". Keunggulannya paling besar di awal (−0,159 di step 1.000) lalu menyempit (−0,021 di step 2.999). Ini sejalan dengan literatur: kalau training post-LN berhasil, hasilnya sering setara atau sedikit lebih baik dari pre-LN (Literatur: Liu dkk., 2020).
- **Reordered tanpa QK-norm jauh tertinggal:** +0,3458, lebih dari 17 kali batas seri. Tertinggalnya sudah sejak step 250 (5,236 dan 4,604) dan tidak terkejar sampai akhir. Penyebabnya belum terjelaskan; lihat diagnosa di akhir Langkah 4.
- **Speed.** Peak memory keempat varian praktis sama (1.388–1.400 MB). `pre_rms` 15% lebih lambat dari `pre_ln`, padahal microbenchmark di Langkah 2 tidak menunjukkan selisih. Dua catatan: di dalam model, input norm adalah residual stream fp32, bukan tensor bf16 seperti di microbenchmark; dan `pre_ln` dijalankan paling awal saat GPU masih dingin. Di stress test Langkah 5, yang urutannya berselang-seling, selisih varian RMSNorm dengan `pre_ln` hanya sekitar 4%. Di lab ini RMSNorm tidak lebih cepat dari LayerNorm, mungkin sedikit lebih lambat; penyebab pastinya belum diukur (Perkiraan).

**Diagnosa: kenapa `reordered_rms` tertinggal?** Saat inisialisasi (Langkah 3), residual stream reordered tumbuh cepat, dan attention menerima residual stream mentah tanpa norm: di Block 5 rms-nya sekitar 3, di Block 0 embedding dengan rms 0,02. Skor attention q · k sebanding dengan kuadrat skala input, jadi skalanya bisa berbeda sampai (3,20 / 0,02)² ≈ 25.600 kali antar Block (Rumus). OLMo 2 memakai reordered norm bersama QK-norm, yang membuat skor tidak bergantung pada skala input (Literatur); model lab di sini tidak memakai QK-norm. Untuk menguji dugaan bahwa skala activation lepas kendali, checkpoint dari training Langkah 4 dimuat, lalu rms residual stream dan rata-rata nilai mutlak gamma di `ln_1` dan `ln_2` dicetak. Sel ini dijalankan setelah run utama dalam sesi kernel terpisah; hasilnya hanya bergantung pada checkpoint.

??? example "Kode Langkah 4: diagnosa skala residual stream dan gamma"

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


**Hasil (Terukur):**

| Titik | `pre_ln` | `post_ln` | `reordered_rms` |
|---|---|---|---|
| embedding | 0,0460 | 0,0442 | 0,0424 |
| setelah Block 0 | 0,8034 | 0,9815 | 1,0337 |
| setelah Block 1 | 0,9543 | 1,0190 | 0,8444 |
| setelah Block 2 | 1,0856 | 0,9979 | 1,3710 |
| setelah Block 3 | 1,2721 | 0,9942 | 1,5992 |
| setelah Block 4 | 1,4263 | 0,9979 | 1,7417 |
| setelah Block 5 | 1,8345 | 1,6747 | 2,2338 |
| setelah `ln_f` | 1,6483 | 1,6747 (tidak ada `ln_f`) | 1,6584 |

Rata-rata nilai mutlak gamma, `ln_1` / `ln_2` (awal 1,00 / 1,00):

| Block | `pre_ln` | `post_ln` | `reordered_rms` |
|---|---|---|---|
| Block 0 | 0,68 / 1,00 | 1,03 / 0,98 | 0,66 / 1,02 |
| Block 1 | 0,88 / 1,10 | 1,05 / 1,02 | 0,92 / 0,96 |
| Block 2 | 0,95 / 1,13 | 1,05 / 1,00 | 0,96 / 0,95 |
| Block 3 | 1,01 / 1,18 | 1,05 / 0,99 | 0,93 / 0,95 |
| Block 4 | 0,91 / 1,15 | 1,05 / 1,00 | 0,93 / 0,96 |
| Block 5 | 1,01 / 1,15 | 1,04 / 1,68 | 1,02 / 1,18 |

**Cara membaca hasil:**

- **Setelah training, skala residual stream `reordered_rms` tidak aneh.** rms-nya naik dari 1,03 ke 2,23, sedikit di atas `pre_ln` (0,80 ke 1,83), dan gamma-nya tidak bergeser jauh dari 1. Dugaan bahwa skala activation lepas kendali di akhir training tidak terbukti.
- Jadi penyebab `reordered_rms` tertinggal 0,35 belum kita ketahui. Dugaan yang tersisa menyangkut awal training: model sudah tertinggal di step 250, dan grad norm-nya memuncak sekitar 2,2 di sekitar step 150, saat residual stream masih berskala seperti di Langkah 3 dan attention menerima input tanpa norm. Dugaan ini, dan apakah QK-norm memperbaikinya, belum diuji di modul ini (Perkiraan; lihat Latihan).
- **Post-LN memperlihatkan peran norm akhir.** Residual stream `post_ln` tetap sekitar 1,0 setelah Block 0–4. Setelah Block 5, rms-nya 1,6747 karena gamma `ln_2` di Block 5 naik menjadi 1,68: lapisan ini berperan sebagai norm akhir, dan training membuatnya memilih skala yang hampir sama dengan `ln_f` di dua varian lain (1,6483 dan 1,6584). Ini mendukung pilihan untuk tidak menambahkan `ln_f` pada post-LN.
- Di `pre_ln` dan `reordered_rms`, gamma `ln_1` di Block 0 turun ke sekitar 0,67: training mengecilkan sumbangan attention pertama.

## Langkah 5: stress test learning rate tinggi

Di Langkah 4, dengan learning rate normal dan model 6 layer, post-LN berjalan baik. Masalah stabilitas biasanya baru muncul di model besar atau training panjang, dan cara murah memancingnya di laptop adalah menaikkan learning rate, seperti stress test QK-norm di Modul 3 Langkah 6. Di sini lr maksimal dinaikkan menjadi 3e-3 (3 kali normal) dan 1e-2 (10 kali normal) untuk `post_ln`, `pre_ln`, dan `reordered_rms`, semuanya tanpa QK-norm. Setiap run 1.000 step, warmup 100 step, cosine turun ke lr / 10, seed 42.

**Definisi loss spike di modul ini:**

> step t dihitung sebagai spike kalau loss[t] > (rata-rata loss 20 step sebelumnya) + 0,5

Contoh: rata-rata loss step t−20 sampai t−1 adalah 4,10. Kalau loss di step t adalah 4,70, step t dihitung spike karena 4,70 > 4,10 + 0,5 = 4,60; kalau 4,50, tidak. Batas 0,5 dipilih supaya jauh di atas gerigi biasa train loss di lab ini (Perkiraan); bagian akhir Langkah 5 memeriksa apakah batas ini memadai. Median dan maksimum grad norm dihitung dari step 100 sampai akhir, sebelum clipping.

??? example "Kode Langkah 5: train_stress, hitung_spike, dan enam run"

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


??? example "Kode Langkah 5: tabel stress test dan grafik train loss"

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


**Hasil (Terukur, seed 42, 1.000 step):**

| lr maks | Varian | val loss | Spike | Step spike | nan | grad norm median | grad norm maks |
|---|---|---|---|---|---|---|---|
| 3e-3 | `post_ln` | 6,9057 | 0 | | tidak | 0,204 | 0,47 |
| 3e-3 | `pre_ln` | 3,3917 | 3 | 134, 211, 521 | tidak | 0,422 | 2,75 |
| 3e-3 | `reordered_rms` | 5,2274 | 1 | 962 | tidak | 1,528 | 183,34 |
| 1e-2 | `post_ln` | 6,9049 | 0 | | tidak | 0,103 | 0,33 |
| 1e-2 | `pre_ln` | 4,9864 | 3 | 211, 521, 962 | tidak | 1,140 | 89,14 |
| 1e-2 | `reordered_rms` | 5,6075 | 0 | | tidak | 1,001 | 434,99 |

![Stress test learning rate tinggi, 1.000 step](../assets/charts/modul4_stress.svg)

Speed keenam run 98.869–105.539 tok/s (rata-rata per varian: `post_ln` sekitar 104.600, `pre_ln` sekitar 103.300, `reordered_rms` sekitar 99.400 tok/s).

**Cara membaca hasil:**

- **Post-LN gagal di kedua learning rate.** Loss `post_ln` turun ke sekitar 7 dalam beberapa puluh step pertama lalu tertahan di sana: val loss sekitar 6,9 di kedua lr. Angka ini kira-kira loss model yang hanya tahu seberapa sering setiap token muncul, tanpa memakai konteks (Perkiraan). Grad norm-nya justru sangat kecil (median 0,10–0,20), jadi ini bukan ledakan gradient: model macet. Definisi spike mencatat 0 spike untuk `post_ln`, karena definisi itu hanya menangkap lonjakan. Angka spike harus selalu dibaca bersama val loss.
- Dengan lr 1e-3 dan warmup 200 step, `post_ln` adalah varian terbaik; dengan lr 3 kali lebih besar dan warmup 100 step, `post_ln` gagal total. Rentang learning rate yang aman untuk post-LN sempit, sesuai temuan Xiong dkk. (2020) (Literatur).
- **Pre-LN tetap belajar**: 3,39 di lr 3e-3 dan 4,99 di lr 1e-2. Angka 4,9864 sama persis dengan run "tanpa QK-norm, lr 0,01" di Modul 3 Langkah 6, karena config, seed, dan jadwal learning rate-nya identik. Di lr 1e-2, grad norm sesekali melonjak sampai 89,14 sebelum dipotong clipping.
- **Reordered tanpa QK-norm berada di tengah**: tidak macet, tetapi jauh di belakang pre-LN (5,23 dan 5,61), dengan lonjakan grad norm terbesar (183,34 dan 434,99). Gradient clipping memotong lonjakan ini, dan tidak ada run yang menjadi nan.
- **Spike muncul di step yang sama di run yang berbeda**: step 211 dan 521 di kedua run `pre_ln`, step 962 di `pre_ln` lr 1e-2 dan `reordered_rms` lr 3e-3. Kalau spike disebabkan ketidakstabilan, letaknya seharusnya acak.

**Apakah spike berasal dari isi batch?** Semua run memakai seed 42, dan pembuatan model memakai angka acak dalam jumlah yang sama untuk semua varian, jadi batch di step t sama persis untuk semua run. Kalau batch di step spike juga paling sulit untuk model yang di-train normal, spike itu disebabkan isi batch. Notebook membuat ulang batch step 0–999 dengan urutan acak yang sama, memeriksa bahwa model baru memberi loss 8,376 di batch step 0 (sama dengan log `pre_ln`), lalu menghitung loss model `pre_ln` yang sudah di-train normal (`ckpt/modul4_pre_ln.pt`) pada setiap batch. Seperti diagnosa di Langkah 4, sel ini dijalankan dalam sesi kernel terpisah.

??? example "Kode Langkah 5: apakah spike berasal dari isi batch"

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


**Hasil (Terukur):** cek urutan memberi loss 8,376, sama dengan log `pre_ln`. Loss model normal pada 1.000 batch: median 2,834, terendah 2,334, tertinggi 3,265.

| Step spike | Loss batch, model normal | Peringkat dari 1.000 |
|---|---|---|
| 134 | 3,135 | 23 |
| 211 | 3,183 | 10 |
| 521 | 3,265 | 1 |
| 962 | 3,124 | 27 |

10 batch paling sulit (step): 521, 151, 623, 256, 360, 312, 658, 639, 231, 211. Chunk tersulit di batch step 211 (chunk 25, loss 4,168, rata-rata batch 3,183) dimulai dengan: *"eri Takeda dengan tembakan. Stockade berfungsi untuk menumpulkan kekuatan pengisian kavaleri. Dari pasukan Oda, diperkirakan 10,000 hinawajū Ashigaru"*.

**Cara membaca hasil:**

- Keempat step spike termasuk 3% batch tersulit (peringkat 1, 10, 23, dan 27 dari 1.000), dan batch step 521 adalah yang paling sulit dari semuanya. Kalau keempat step itu dipilih acak, peluang semuanya masuk 27 besar kira-kira (27 / 1.000)⁴ ≈ 5 × 10⁻⁷ (Rumus, perkiraan kasar dengan anggapan setiap step independen).
- Spike di Langkah 5 sebagian besar disebabkan isi batch: teks yang sulit ditebak, seperti chunk penuh nama dan istilah Jepang. Model normal pun memberi loss 0,43 di atas median pada batch seperti ini (3,265 dan 2,834). Di learning rate tinggi model belum sebaik itu, dan selisihnya melewati batas 0,5.
- Definisi "lebih dari 0,5 di atas rata-rata 20 step" terlalu peka untuk lab ini. Spike karena ketidakstabilan biasanya muncul di step yang berbeda-beda antar run, disertai lonjakan grad norm, dan loss perlu waktu lama untuk kembali. Membandingkan step spike antar run dengan seed data yang sama adalah cara murah untuk membedakan keduanya.
- Yang membedakan ketiga susunan adalah val loss (post-LN macet, reordered tertinggal, pre-LN tetap belajar) dan besar lonjakan grad norm, bukan jumlah spike.

## Ringkasan

Semua hasil dari model lab 12,2 juta parameter, 6 layer, RoPE, context length 256, satu seed.

1. **Rumus.** `nn.LayerNorm` dan `nn.RMSNorm` menghitung persis rumus di buku. [1, 2, 3, 4] menjadi [−1,3416; −0,4472; 0,4472; 1,3416] dan [0,3651; 0,7303; 1,0954; 1,4606]. Hanya LayerNorm yang invarian terhadap pergeseran.
2. **Activation.** Di model pre-LN yang sudah di-train, rms residual stream naik 2,3 kali dari Block 0 ke Block 5 (0,8034 → 1,8345), dengan nilai mutlak terbesar 26,3.
3. **Speed.** Satu lapisan LayerNorm dan RMSNorm sama cepat (1.574,7 µs dan 1.584,9 µs untuk forward + backward); RMSNorm manual 1,55 kali lebih lambat (2.455,2 µs).
4. **Gradient awal.** Pre-LN memberi gradient terbesar di Block awal, post-LN di Block akhir; rasio Block 5 / Block 0 adalah 0,54 (pre), 1,55 (post), dan 0,42 (reordered).
5. **Training normal.** `post_ln` 2,8815 (tipis lebih baik), `pre_rms` 2,9006 (seri), acuan `pre_ln` 2,9034, `reordered_rms` tanpa QK-norm 3,2492. Penyebab reordered tertinggal belum terjelaskan.
6. **Learning rate tinggi.** Post-LN macet di loss sekitar 6,9 pada lr 3e-3 dan 1e-2; pre-LN tetap belajar (3,3917 di lr 3e-3); reordered di tengah (5,2274).
7. **Spike.** Step spike yang sama muncul di run berbeda dan termasuk 3% batch tersulit (peringkat 1, 10, 23, 27 dari 1.000), jadi spike di sini sebagian besar karena isi batch.

**Rekomendasi untuk membangun model sendiri:**

| Komponen | Rekomendasi | Alasan |
|---|---|---|
| Posisi norm | pre-LN | satu-satunya susunan yang tetap belajar di lr 3 dan 10 kali normal (Langkah 5); di lr normal hanya 0,02 di belakang post-LN (Langkah 4); dipakai GPT-2, Llama, Qwen (Literatur) |
| Jenis norm | RMSNorm atau LayerNorm tanpa bias | seri di lab ini; RMSNorm pilihan model modern dan lebih sederhana, tetapi jangan berharap percepatan besar (Langkah 2) |
| Implementasi | `nn.RMSNorm` atau `nn.LayerNorm`, bukan rumus manual | rumus manual 1,55 kali lebih lambat (Langkah 2) |
| Norm akhir | selalu pakai `ln_f` kalau residual stream tidak dinormalisasi (pre-LN, reordered) | residual stream tumbuh dari Block ke Block (Langkah 1) |
| Post-LN | hindari, kecuali dengan warmup panjang, lr kecil, dan inisialisasi khusus (misalnya DeepNet) | macet di lr 3e-3 (Langkah 5) |
| Reordered norm | hanya bersama QK-norm, seperti OLMo 2 | tanpa QK-norm tertinggal 0,35 di lab ini (Langkah 4) |
| Stabilitas tambahan | QK-norm | [Modul 3](modul3.md) Langkah 6 |

!!! note "Batasan"
    Model hanya 6 layer: masalah post-LN tumbuh dengan kedalaman (Literatur: Xiong dkk., 2020; Liu dkk., 2020; Wang dkk., 2022), dan Langkah 3 tidak mereproduksi pola gradient yang diperkirakan paper untuk model dalam. Satu seed, jadi selisih `post_ln` (−0,0219) perlu 2–3 seed lagi. Reordered diuji tanpa QK-norm, jadi hasilnya tidak menilai resep OLMo 2 secara utuh. Semua varian memakai inisialisasi GPT-2 dan weight tying, yang cocok untuk pre-LN. Stress test hanya dua lr dengan warmup 100 step, dan definisi spike ternyata bisa dilewati oleh batch yang sulit saja.

## Latihan

1. Hitung LayerNorm dan RMSNorm untuk x = [2, 4, 6, 8] dengan tangan (eps diabaikan). Bandingkan dengan hasil x = [1, 2, 3, 4] di Langkah 1.
2. Kenapa model pre-LN butuh norm akhir `ln_f`, sedangkan model post-LN tidak?
3. Di Langkah 4, `post_ln` memberi val loss terbaik. Kenapa modul ini tetap merekomendasikan pre-LN?
4. Di Langkah 5, `post_ln` mencatat 0 spike. Apakah itu berarti post-LN paling stabil?
5. Rancang eksperimen untuk menguji apakah reordered norm menjadi setara pre-LN kalau ditambah QK-norm. Apa yang diubah dan apa yang dibandingkan?

<details>
<summary>Jawaban</summary>

1. x = [2, 4, 6, 8] adalah x = [1, 2, 3, 4] dikali 2. LayerNorm: mean 5, var (9 + 1 + 1 + 9) / 4 = 5, simpangan baku √5 = 2,2361, hasil [−3, −1, 1, 3] / 2,2361 = [−1,3416; −0,4472; 0,4472; 1,3416]. RMSNorm: rata-rata x² = (4 + 16 + 36 + 64) / 4 = 30, rms √30 = 5,4772, hasil [0,3651; 0,7303; 1,0954; 1,4606]. Keduanya sama dengan hasil x = [1, 2, 3, 4], karena kedua norm invarian terhadap perkalian.
2. Di pre-LN, residual stream hanya dijumlahi dan tidak pernah dinormalisasi; skalanya berubah dari Block ke Block (di Langkah 1, rms naik dari 0,8034 ke 1,8345). `ln_f` memastikan `lm_head` menerima vektor dengan skala tetap. Di post-LN, output Block terakhir baru keluar dari `ln_2`, jadi sudah dinormalisasi.
3. Keunggulan `post_ln` hanya 0,0219, di batas noise seed, dan hanya di satu setting (lr 1e-3, warmup 200 step, 6 layer). Di lr 3e-3, `post_ln` macet di loss sekitar 6,9, sedangkan `pre_ln` tetap belajar sampai 3,39. Literatur juga menunjukkan masalah post-LN memburuk di model yang lebih dalam. Untuk model yang akan dibesarkan, kestabilan lebih berharga dari selisih 0,02.
4. Tidak. Definisi spike hanya mencatat lonjakan mendadak. Post-LN tidak melonjak karena sudah macet di loss sekitar 6,9 sejak puluhan step pertama, dengan grad norm sangat kecil. Val loss 6,9 berarti training gagal.
5. Tambahkan field `qk_norm` ke `GPTConfig` dan RMSNorm untuk q dan k di `CausalSelfAttention`, seperti Modul 3 Langkah 6. Train `reordered_rms` dengan QK-norm dan `pre_rms` dengan QK-norm, 3.000 step, seed 42, lalu bandingkan val loss keduanya dan dengan hasil Langkah 4. Supaya adil, ulangi dengan 2–3 seed dan jalankan juga stress test lr 3e-3.

</details>

## Bacaan lanjutan

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Bab 4, *Implementing a GPT model from scratch to generate text*: layer normalization dan shortcut (residual) connection | membangun LayerNorm sendiri lalu memasangnya di blok GPT dengan susunan pre-LN; paling dekat dengan kode modul ini |
| Jay Alammar dan Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Bab 3, *Looking Inside Large Language Models*: perbaikan blok Transformer (pre-normalization dan RMSNorm) | gambar yang jelas tentang perbedaan blok Transformer asli dan blok model modern |
| Simon J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023, gratis di [udlbook.github.io](https://udlbook.github.io/udlbook/) | Bab 7 (gradient dan inisialisasi), Bab 11 (residual network dan batch normalization), Bab 12 (Transformer, termasuk LayerNorm) | kenapa gradient bisa mengecil atau membesar di jaringan dalam, dan peran residual connection serta normalisasi |
| Stas Bekman, *Machine Learning Engineering Open Book*, gratis di [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | bagian tentang training instabilities | catatan praktis tentang loss spike dan cara menanganinya di training besar |
| Dokumentasi PyTorch, [`torch.nn.LayerNorm`](https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) dan [`torch.nn.RMSNorm`](https://pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html) | rumus, argumen `eps`, `elementwise_affine`, dan `bias` | sumber resmi untuk modul yang dipakai di seluruh notebook |
| Jimmy Lei Ba, Jamie Ryan Kiros, dan Geoffrey E. Hinton, *Layer Normalization*, 2016, [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) | definisi LayerNorm | sumber asli LayerNorm |
| Biao Zhang dan Rico Sennrich, *Root Mean Square Layer Normalization*, 2019, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | argumen bahwa invarian terhadap skala lebih penting dari pengurangan mean | sumber asli RMSNorm |
| Ashish Vaswani dkk., *Attention Is All You Need*, 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | susunan sublayer "LayerNorm(x + Sublayer(x))" dan jadwal warmup | sumber susunan post-LN |
| Ruibin Xiong dkk., *On Layer Normalization in the Transformer Architecture*, 2020, [arXiv:2002.04745](https://arxiv.org/abs/2002.04745) | gradient post-LN dan pre-LN saat inisialisasi, dan training pre-LN tanpa warmup | dasar teori Langkah 3 dan 5 |
| Liyuan Liu dkk., *Understanding the Difficulty of Training Transformers*, 2020, [arXiv:2004.08249](https://arxiv.org/abs/2004.08249) | kenapa post-LN tidak stabil walaupun gradient-nya tidak hilang, dan kenapa hasilnya bisa lebih baik kalau berhasil di-train | menjelaskan pola Langkah 4 dan 5 |
| Hongyu Wang dkk., *DeepNet: Scaling Transformers to 1,000 Layers*, 2022, [arXiv:2203.00555](https://arxiv.org/abs/2203.00555) | DeepNorm: post-LN dengan residual yang diperbesar dan inisialisasi khusus | contoh cara membuat post-LN stabil di model sangat dalam |
| Team OLMo, *2 OLMo 2 Furious*, 2025, [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | stabilitas training: reordered norm, QK-norm, dan perubahan inisialisasi | sumber susunan reordered norm yang diuji di modul ini |

## Unduh

- [Notebook Modul 4 (.ipynb)](../downloads/modul4.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 1](modul1.md), [Modul 2A](modul2a.md), dan [Modul 2B](modul2b.md) lebih dulu. Notebook ini memakai `tokenizer/bpe_idwiki_4000.json`, `data/*.bin`, `data/meta.json`, dan `ckpt/modul2_rope.pt`. Hasil dicatat ke `results/modul4.csv`, `results/modul4_bench.csv`, `results/modul4_grad.csv`, `results/modul4_depth.csv`, dan `results/modul4_stress.csv`; checkpoint disimpan sebagai `ckpt/modul4_*.pt`.
- Paket: `torch` versi CUDA yang sudah punya `nn.RMSNorm` (tersedia sejak PyTorch 2.4; lab ini memakai 2.14.0+cu130), `numpy`, `pandas`, `matplotlib`, `regex`.
- Waktu di RTX 4050 Laptop (Terukur): sel training Langkah 4 1.057,9 detik (17,6 menit) dan sel stress test Langkah 5 514,9 detik (8,6 menit), termasuk evaluasi dan penyimpanan checkpoint. Semua sel lain bersama-sama butuh kurang dari 2 menit. Total sekitar 28 menit.
- Jalankan sel dari atas ke bawah. Banyak sel memakai variabel dan fungsi yang didefinisikan di langkah lebih awal; kalau kernel di-restart, mulai lagi dari Langkah 0.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
