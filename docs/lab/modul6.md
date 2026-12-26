# Modul 6 · Resep training

[Modul 3](modul3.md) sampai [Modul 5](modul5.md) menguji komponen arsitektur di dalam block transformer (attention, normalisasi, dan FFN). Modul 6 melanjutkan ke sisi sebaliknya: menjaga arsitektur model tetap sama, lalu menguji **konfigurasi training** (*resep training*).

**Resep training (konfigurasi training)** adalah semua keputusan di luar arsitektur model yang menentukan seberapa cepat dan seberapa baik model belajar. Contohnya: format angka yang dipakai saat menghitung, besar learning rate, cara learning rate berubah dari step pertama sampai terakhir, dan pembagian **compute budget** (total daya hitung GPU yang tersedia) antara ukuran model dan jumlah token. Model, data, dan kode yang sama bisa memberi val loss yang berbeda jauh hanya karena konfigurasi training-nya berbeda. Di modul ini, mengganti schedule learning rate saja menurunkan val loss model lab dari 2,9034 menjadi 2,8639 (Terukur, Langkah 5, satu seed).

Lima keputusan yang dibahas:

| Keputusan | Pertanyaannya | Setting bawaan model lab |
|---|---|---|
| Biaya komputasi | berapa banyak hitungan yang dibutuhkan training, dan berapa bagian kemampuan GPU yang benar-benar terpakai | 3.000 step × 8.192 token |
| Presisi | format angka apa yang dipakai saat menghitung | bf16 autocast |
| Learning rate | seberapa besar weight diubah di setiap step | puncak 1e-3 = 0,001 |
| Schedule | bagaimana learning rate berubah selama training | warmup 200 step, lalu cosine turun ke 1e-4 |
| Ukuran model | untuk compute budget tetap, lebih baik model besar dengan sedikit token atau model kecil dengan banyak token | 12,2 juta parameter, 24,6 juta token |

**Posisi di lab.** [Modul 3](modul3.md), [Modul 4](modul4.md), dan [Modul 5](modul5.md) mengganti komponen di dalam block: attention, normalisasi, dan feed-forward network. Modul 5 menemukan bahwa Mixture of Experts menurunkan val loss dengan jumlah parameter aktif yang sama, dan SwiGLU tidak lebih buruk dari GELU. Modul 6 membiarkan arsitektur tetap, yaitu model RoPE dari [Modul 2B](modul2b.md) (12.158.208 parameter, 6 layer, 6 head, context length 256 token, val loss 2,9034), dan hanya mengganti resep training-nya. [Modul 7](modul7.md) lalu menggabungkan temuan semua modul.

## Tujuan modul

Setelah modul ini, kita bisa:

1. Menghitung biaya training dalam FLOP dari config model (rumus 6N ditambah suku attention), dan menjelaskan dari mana angka 6 berasal.
2. Menghitung MFU (Model FLOPs Utilization), yaitu bagian kemampuan puncak GPU yang benar-benar terpakai saat training.
3. Menjelaskan format fp32, tf32, dan bf16 dari jumlah bit-nya, dan pengaruh ketiganya pada speed, peak memory, dan loss.
4. Menimbang untung dan rugi `torch.compile`.
5. Mencari learning rate yang baik dengan sweep, dan mengenali pola "terlalu kecil, pas, terlalu besar" dari angka.
6. Membandingkan schedule cosine dan WSD (warmup-stable-decay), dan menjelaskan kenapa WSD praktis untuk training yang panjangnya belum pasti.
7. Membagi compute budget yang tetap antara ukuran model dan jumlah token, lalu membandingkan hasilnya dengan aturan Chinchilla (sekitar 20 token per parameter).

## Kenapa ini penting

| Hal | Masalahnya | Dibahas di |
|---|---|---|
| Merencanakan training | tanpa hitungan FLOP, kita tidak tahu berapa lama training akan berjalan. Paper PaLM melaporkan MFU 46,2% untuk model 540 miliar parameter (Literatur); angka seperti ini dipakai untuk memperkirakan waktu dan biaya | Langkah 1 |
| Speed training | format angka dan cara kode dijalankan bisa membuat training beberapa kali lebih cepat atau lebih lambat, dengan model dan data yang sama, tanpa ada pesan error | Langkah 2 dan 3 |
| Kualitas model | learning rate yang salah baru ketahuan setelah training berjalan lama; schedule menentukan berapa banyak yang didapat dari compute yang sama. MiniCPM memakai schedule WSD supaya training bisa diperpanjang tanpa mengulang (Literatur) | Langkah 4 dan 5 |
| Ukuran model | model yang terlalu besar untuk compute budget-nya kekurangan data. Chinchilla (70 miliar parameter, 1,4 triliun token) mengalahkan Gopher (280 miliar parameter, 300 miliar token) dengan compute yang hampir sama (Literatur) | Langkah 6 |

## Prasyarat

- **Pengetahuan:** [Modul 0](modul0.md) (alat ukur, format fp32, tf32, dan bf16), [Modul 2A](modul2a.md) (training GPT kecil, AdamW, learning rate), dan [Modul 2B](modul2b.md) (RoPE). Latar belakang scaling law ada di [Teori: Fondasi](../teori/fondasi.md), bagian Scaling.
- **File dari modul sebelumnya:** kamus tokenizer `tokenizer/bpe_idwiki_4000.json` (Modul 1), data token `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Modul 2A), dan checkpoint `ckpt/modul2_rope.pt` (Modul 2B).
- **Untuk menjalankan notebook:** GPU NVIDIA yang mendukung bf16 (generasi Ampere atau lebih baru), program `nvidia-smi`, dan sekitar 27 menit. Rincian ada di bagian Unduh.

**Kode persiapan.** Langkah 0 notebook memuat alat ukur, tokenizer dan data, model, serta fungsi training dari modul sebelumnya, lalu memeriksa checkpoint Modul 2B. Kodenya ada di blok berikut, tertutup secara bawaan.

??? example "Kode persiapan 1: alat ukur"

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

??? example "Kode persiapan 3: model GPT dengan RoPE"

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

??? example "Kode persiapan 4: fungsi training dan evaluasi"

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

??? example "Kode persiapan 5: cek checkpoint Modul 2B"

    ```python
    # ═══ Setup 5: cek checkpoint RoPE dari Modul 2B harus menghasilkan angka yang sama ═══
    model_rope = load_ckpt("ckpt/modul2_rope.pt")
    vl, bpb = evaluate(model_rope)
    print(f"rope (dari ckpt): val_loss {vl:.4f} | bpb {bpb:.4f}   ← Modul 2B: 2.9034 | 1.2636")
    del model_rope; torch.cuda.empty_cache()                             # supaya peak memory di langkah berikutnya bersih
    ```

## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 1 | Berapa FLOP yang dibutuhkan training model lab, dan berapa bagian kemampuan GPU yang terpakai? | 80.027.136 FLOP per token, 1,967 × 10¹⁵ FLOP untuk 3.000 step (Rumus); MFU 35,0–38,1% |
| 2 | Seberapa besar pengaruh fp32, tf32, dan bf16? | bf16 2,21 kali lebih cepat dari fp32, peak memory 646 MB lebih kecil, val loss sama (+0,0005) |
| 3 | Apakah `torch.compile` mempercepat training di laptop ini? | 1,41 kali lebih cepat setelah compile 21,4 detik; balik modal setelah sekitar 967 step |
| 4 | Learning rate puncak berapa yang terbaik di antara 3e-4, 1e-3, dan 3e-3? | 3e-3 (val loss 3,1629 di 1.500 step); sisi "terlalu besar" belum tercapai |
| 5 | Apa beda schedule cosine dan WSD? | WSD 2,8639, cosine 2,9034; cabang decay 300 step dari snapshot WSD 3,1352, cosine 1.500 step 3,2668 |
| 6 | Dengan compute sama, model kecil dengan banyak token atau model besar dengan sedikit token? | model terkecil terbaik: 2,8183 (5,7 juta parameter), 2,9034 (12,2 juta), 3,0585 (20,9 juta) |
| 7 | Resep apa yang direkomendasikan, dan apa batasannya? | tabel hasil, rekomendasi, dan batasan |

!!! note "Label angka"
    Setiap angka diberi label asalnya: **Terukur** (keluar dari notebook), **Rumus** (dihitung, hitungannya ditulis), **Perkiraan** (taksiran atau dugaan penyebab yang belum diukur), dan **Literatur** (dari paper, dokumen resmi, atau spesifikasi produk). Definisinya ada di [halaman utama](../index.md).

## Glosarium

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| FLOP (floating point operation) | Satu operasi hitung pada bilangan desimal: satu penjumlahan atau satu perkalian. Jamaknya ditulis FLOPs. | perkalian [1 × 384] dengan [384 × 1.152] butuh 2 × 384 × 1.152 FLOP |
| FLOP/s, TFLOPS | Kecepatan hitung: FLOP per detik. 1 TFLOPS = 10¹² FLOP per detik. | puncak bf16 RTX 4050 Laptop sekitar 24 TFLOPS |
| N | Jumlah parameter model. | 12.158.208 |
| D | Jumlah token yang dipakai untuk training. | 3.000 step × 8.192 token = 24.576.000 |
| C (compute) | Total FLOP training. Rumus kasarnya C ≈ 6 × N × D. | Langkah 6 |
| Forward pass, backward pass | Forward: menghitung output dan loss dari input. Backward: menghitung gradient loss terhadap setiap weight dan activation. | |
| Matmul | Perkalian matriks. Hampir semua FLOP di LLM berasal dari matmul. | |
| Embedding, `wte` | Tabel vektor: satu baris 384 angka untuk setiap token di kamus. Mengambil satu baris tidak butuh FLOP. | 4.001 × 384 = 1.536.384 parameter |
| `lm_head`, weight tying | `lm_head` adalah matmul terakhir yang mengubah vektor 384 angka menjadi 4.001 logits. Dengan weight tying, `lm_head` memakai weight yang sama dengan embedding. | |
| Non-embedding parameter | Parameter selain embedding. Kaplan dkk. (2020) memakai angka ini sebagai N. | 10.621.824 |
| Peak (puncak teoretis) | FLOP/s tertinggi yang bisa dicapai GPU menurut spesifikasinya. | |
| MFU (Model FLOPs Utilization) | FLOP/s yang dibutuhkan model (dari rumus dan tok/s terukur) dibagi FLOP/s puncak GPU. | Langkah 1 |
| SM, Tensor Core | SM (streaming multiprocessor) adalah satu unit hitung di dalam GPU. Setiap SM generasi Ada punya 4 Tensor Core, bagian khusus untuk matmul format rendah. | RTX 4050 Laptop: 20 SM, 80 Tensor Core |
| Clock | Frekuensi kerja GPU dalam MHz. FLOP/s puncak sebanding dengan clock. | 1.605–2.370 MHz menurut spesifikasi |
| Daya, TGP | Daya listrik yang dipakai GPU, dalam watt. Laptop membatasi daya GPU (TGP, Total Graphics Power), sehingga clock-nya berbeda antar laptop. | 35–115 W untuk RTX 4050 Laptop |
| fp32, tf32, bf16, fp16 | Format floating point 32 bit, mode matmul TensorFloat-32, bfloat16, dan float16. | Langkah 2 |
| Sign, exponent, mantissa | Tiga bagian bit sebuah bilangan floating point: tanda, jangkauan (pangkat), dan ketelitian (digit). | bf16: 1 + 8 + 7 bit |
| eps | Selisih antara 1 dan bilangan berikutnya yang bisa disimpan sebuah format. | bf16: 0,0078 |
| Autocast, mixed precision | Autocast membuat PyTorch menjalankan matmul dalam bf16 sementara weight tetap disimpan dalam fp32. Teknik ini disebut mixed precision. | |
| Activation | Hasil antara setiap layer saat forward pass, yang disimpan untuk backward pass. Bagian inilah yang paling banyak memakan memori saat training. | |
| Peak memory | Pemakaian memori GPU tertinggi selama training, dalam MB. | |
| Speed (tok/s) | Token per detik selama training. | |
| Kernel, kernel fusion | Kernel adalah satu program kecil yang dijalankan di GPU. Kernel fusion menggabungkan beberapa operasi menjadi satu kernel supaya hasil antara tidak perlu ditulis ke memori lalu dibaca lagi. | |
| `torch.compile`, Triton | `torch.compile` merekam model sebagai graph lalu membuat kernel baru yang sudah digabung. Kernel itu ditulis dengan Triton, bahasa untuk kernel GPU. | Langkah 3 |
| Learning rate (lr), lr puncak | Seberapa besar weight diubah di setiap step. lr puncak adalah nilai tertinggi selama training. | 1e-3 = 0,001 |
| Sweep | Menjalankan training yang sama beberapa kali dengan satu setting diganti-ganti, untuk mencari nilai terbaik. | lr 3e-4, 1e-3, 3e-3 |
| Schedule | Aturan nilai learning rate di setiap step. | |
| Warmup | Bagian awal schedule: lr naik linear dari hampir 0 sampai lr puncak. | 200 step |
| Cosine decay | Setelah warmup, lr turun mengikuti setengah gelombang cosinus sampai lr minimum di step terakhir. | 1e-3 ke 1e-4 |
| WSD (warmup-stable-decay) | Schedule tiga fase: warmup, stable (lr konstan di puncak), lalu decay (lr turun cepat ke minimum di akhir). | decay di 20% step terakhir |
| Snapshot, cabang | Snapshot: salinan weight, state optimizer, dan state RNG di satu step. Cabang: training baru yang dilanjutkan dari snapshot dengan jadwal lain. | cabang dari step 1.200 |
| State optimizer | Nilai yang disimpan AdamW untuk setiap parameter (rata-rata gradient dan rata-rata kuadratnya). | |
| RNG state | Posisi pembangkit angka acak (random number generator). Disimpan supaya urutan batch setelah dilanjutkan sama dengan run asal. | |
| AdamW, weight decay | AdamW adalah optimizer standar untuk LLM. Weight decay menarik weight sedikit ke arah 0 di setiap step. | betas (0,9; 0,95), weight decay 0,1 |
| grad_norm, gradient clipping | grad_norm: panjang total vektor gradient. Gradient clipping memotong gradient supaya panjangnya paling besar 1,0. | |
| Loss, val loss | Loss mengukur seberapa salah tebakan token berikutnya; makin kecil makin baik. Val loss adalah loss pada data validasi yang tidak dipakai untuk training. | 2,9034 untuk baseline |
| bpb (bits per byte) | Val loss dalam satuan bit per byte teks: val loss / ln 2 / byte per token. | 1,2636 untuk baseline |
| Baseline | Run patokan yang dipakai untuk membandingkan run lain. | RoPE Modul 2B, 3.000 step |
| Scaling law | Rumus empiris yang menghubungkan loss dengan N, D, dan C. | |
| Compute-optimal, Chinchilla | Pembagian N dan D yang memberi loss terendah untuk C tertentu. Chinchilla (Hoffmann dkk., 2022) menemukan bahwa N dan D sebaiknya naik bersama, sekitar 20 token per parameter. | Langkah 6 |
| Token per parameter | D / N. | baseline: 24.576.000 / 12.158.208 = 2,02 |
| Epoch | Satu kali melewati seluruh data training. | data train: 84.984.943 token |
| Seed | Angka awal pembangkit bilangan acak. Seed yang sama memberi weight awal dan urutan data yang sama. | 42 di semua training |

## Langkah 1: menghitung biaya training dan MFU

Hampir semua hitungan di LLM adalah matmul. Untuk satu token yang melewati linear layer, setiap weight dipakai tepat satu kali perkalian dan satu kali penjumlahan, jadi forward pass butuh 2 FLOP per weight per token. Backward pass butuh dua kali forward, karena setiap linear layer punya dua matmul di backward: satu untuk gradient terhadap input (dikirim mundur ke layer sebelumnya) dan satu untuk gradient terhadap weight (dipakai optimizer). Masing-masing 2 FLOP per weight per token.

Totalnya 2 (forward) + 4 (backward) = 6 FLOP per parameter per token. Untuk model dengan N parameter yang di-train dengan D token (Rumus):

$$C \approx 6 \times N \times D$$

Rumus ini mengabaikan hitungan yang bukan perkalian dengan weight. Yang paling besar adalah attention: q · k untuk semua pasangan token dan bobot × v. Per token dan per layer, kedua matmul itu masing-masing butuh 2 × T × `n_embd` FLOP di forward; dikali 3 untuk forward dan backward, suku attention per token adalah 12 × `n_layer` × `n_embd` × T (Rumus). Cara hitung ini dipakai di paper Chinchilla (Appendix F), paper PaLM (Appendix B), dan fungsi `estimate_mfu` di nanoGPT (Literatur). Rumus ini menghitung tabel skor T × T penuh; dengan causal mask, FlashAttention melewati blok di masa depan ([Modul 3](modul3.md)), jadi kerja attention yang sebenarnya sekitar setengahnya (Perkiraan).

**N yang mana?** Kaplan dkk. (2020) memakai parameter non-embedding, karena mengambil baris embedding tidak butuh FLOP. Chinchilla dan modul ini memakai semua parameter, karena dengan weight tying, weight embedding tetap dipakai di matmul `lm_head` (4.001 × 384 per token).

**Contoh hitungan untuk satu layer (Rumus, d = 384):**

| Weight | Ukuran | Jumlah |
|---|---|---|
| `c_attn` (q, k, v) | 384 × 1.152 | 3d² = 442.368 |
| `c_proj` attention | 384 × 384 | d² = 147.456 |
| `c_fc` MLP | 384 × 1.536 | 4d² = 589.824 |
| `c_proj` MLP | 1.536 × 384 | 4d² = 589.824 |
| total | | 12d² = 1.769.472 |

??? example "Kode Langkah 1: FLOP per token dari config"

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

**Hasil dari config (Rumus):**

| Besaran | Nilai |
|---|---|
| N_total (semua parameter) | 12.158.208 |
| N_emb (`wte`, 4.001 × 384) | 1.536.384 |
| N_nonemb | 10.621.824 = 6 layer × 1.769.472 + 4.992 weight LayerNorm |
| Forward, 2N per token | 24.316.416 FLOP |
| Backward, 4N per token | 48.632.832 FLOP |
| 6N per token | 72.949.248 FLOP |
| Attention, 12 × 6 × 384 × 256 per token | 7.077.888 FLOP (8,8% dari total) |
| Total per token | 80.027.136 FLOP |
| Per step (× 8.192 token) | 6,556 × 10¹¹ FLOP |
| 3.000 step | 1,967 × 10¹⁵ FLOP |

**Cara membaca hitungan:**

- Backward pass memakan dua pertiga hitungan (4N dari 6N). Karena itu inference (forward saja) butuh sekitar sepertiga FLOP training per token.
- Suku attention hanya 8,8% di model lab, karena T = 256 kecil dibanding `n_embd` = 384. Rasio suku attention terhadap 6N kira-kira T / (6 × `n_embd`) = 256 / 2.304 = 0,11 (Rumus, tanpa embedding). Di T = 4.096 dengan model yang sama, suku attention menjadi 12 × 6 × 384 × 4.096 = 113.246.208 FLOP per token, lebih besar dari 6N (Rumus).
- Dengan N tanpa embedding (cara Kaplan), 6N menjadi 63.730.944, sekitar 13% lebih kecil. Selisih itu adalah matmul `lm_head`, yang tetap dikerjakan GPU di setiap token.

**MFU.** MFU (Model FLOPs Utilization) adalah FLOP/s yang dibutuhkan model dibagi FLOP/s puncak GPU (Rumus):

$$\text{MFU} = \frac{\text{tok/s} \times \text{FLOP per token}}{\text{FLOP/s puncak}}$$

MFU tidak menghitung kerja tambahan yang tidak ada di rumus, jadi MFU mengukur seberapa efisien training memakai GPU untuk hitungan yang memang dibutuhkan model.

**Puncak bf16 RTX 4050 Laptop.** NVIDIA tidak menerbitkan angka TFLOPS bf16 untuk GPU laptop ini, jadi kita menurunkannya dari dua sumber resmi:

| Fakta | Nilai | Sumber |
|---|---|---|
| RTX 4090: Tensor Core, boost clock | 512 Tensor Core, 2.520 MHz | NVIDIA Ada GPU Architecture whitepaper, Appendix A, Table 2 (Literatur) |
| RTX 4090: bf16 Tensor TFLOPS, akumulasi fp32, dense | 165,2 | whitepaper yang sama (Literatur) |
| RTX 4090: FP8 Tensor TFLOPS, akumulasi fp16, sparse | 1.321,2 (8 kali angka bf16) | whitepaper yang sama (Literatur) |
| RTX 4050 Laptop: CUDA core, boost clock, AI TOPS | 2.560 CUDA core, 1.605–2.370 MHz, 194 AI TOPS | halaman perbandingan GeForce Laptop di nvidia.com (Literatur) |

Dari angka-angka itu (Rumus):

- Satu Tensor Core generasi Ada mengerjakan 165,2 × 10¹² / (512 × 2.520 × 10⁶) = 128 FLOP bf16 per clock.
- RTX 4050 Laptop punya 2.560 / 128 = 20 SM, × 4 Tensor Core per SM = 80 Tensor Core.
- Puncaknya 80 × 128 × clock. Di 2.370 MHz: 24,3 TFLOPS. Di 1.605 MHz: 16,4 TFLOPS.
- Cek silang: di RTX 4090, angka AI TOPS sama dengan angka FP8 sparse, 8 kali bf16 dense. Untuk RTX 4050 Laptop: 194 / 8 = 24,25 TFLOPS, cocok dengan hitungan clock di 2.370 MHz.

**Eksperimen.** Notebook menjalankan training bf16 110 step dan mengukur speed di step 40–99 (60 step), sementara `nvidia-smi` di proses terpisah mencatat clock dan daya GPU setiap 200 ms. MFU dihitung terhadap empat angka puncak: spesifikasi di 2.370 MHz, spesifikasi di 1.605 MHz, clock terukur, dan matmul bf16 4.096 × 4.096 yang terukur di [Modul 0](modul0.md) (21,2 TFLOPS, batas praktis matmul besar di laptop ini).

??? example "Kode Langkah 1: ukur speed dan clock, lalu hitung MFU"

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

**Hasil (Terukur):**

| Besaran | Nilai |
|---|---|
| Speed training bf16, step 40–99 | 106.030 tok/s |
| FLOP/s yang dibutuhkan model (106.030 × 80.027.136) | 8,49 TFLOP/s (6N saja: 7,73 TFLOP/s) |
| Clock SM median selama pengukuran (23 sampel `nvidia-smi`) | 2.175 MHz |
| Daya GPU median | 59,0 W |

| Puncak yang dipakai | Puncak | MFU (6N + attention) | MFU (6N saja) |
|---|---|---|---|
| spesifikasi NVIDIA, 2.370 MHz (Literatur + Rumus) | 24,27 TFLOPS | 35,0% | 31,9% |
| spesifikasi NVIDIA, 1.605 MHz (Literatur + Rumus) | 16,44 TFLOPS | 51,6% | 47,1% |
| clock terukur 2.175 MHz (Rumus) | 22,27 TFLOPS | 38,1% | 34,7% |
| matmul bf16 4.096 × 4.096, Modul 0 (Terukur) | 21,20 TFLOPS | 40,0% | 36,5% |

!!! warning "Angka puncak ini diturunkan, bukan diterbitkan"
    Puncak bf16 RTX 4050 Laptop di tabel dihitung dari whitepaper RTX 4090 dan angka AI TOPS di halaman spesifikasi NVIDIA, karena NVIDIA tidak menerbitkan angka TFLOPS bf16 untuk GPU ini. Clock juga berbeda antar laptop. Karena itu MFU ditampilkan untuk empat angka puncak, bukan satu.

**Cara membaca hasil:**

- **MFU model lab sekitar 35–40%**, tergantung puncak yang dipakai. Angka yang paling jujur untuk laptop ini adalah 38,1%, terhadap puncak di clock yang benar-benar dipakai GPU selama pengukuran. GPU berjalan di 2.175 MHz dengan daya 59 W, di bawah boost maksimum 2.370 MHz. Batas daya GPU di laptop ini 65 W (dibaca dengan `nvidia-smi` di luar notebook), sedangkan NVIDIA menyebut range 35–115 W untuk GPU ini. Laptop lain akan berjalan di clock lain.
- **Baris 1.605 MHz (51,6%) tidak berlaku untuk laptop ini**, karena GPU-nya terukur berjalan lebih cepat dari itu. Baris ini menunjukkan seberapa besar MFU bisa berubah kalau puncak yang dipakai salah.
- **Kenapa jauh dari 100%?** Matmul besar 4.096 × 4.096 di Modul 0 mencapai 21,2 TFLOPS. Model lab jauh lebih kecil: matmul-nya berukuran [8.192 × 384] dengan [384 × 1.152], dan di antara matmul ada banyak operasi kecil (LayerNorm, GELU, RoPE, cross entropy untuk 4.001 token) yang masing-masing menjadi kernel sendiri dan dibatasi kecepatan memori, bukan kecepatan hitung (Perkiraan). Langkah 3 menguji dugaan ini.
- **Cek perencanaan:** di puncak 24,27 TFLOPS, 1,967 × 10¹⁵ FLOP butuh 81 detik. Dengan MFU 35,0%, 3.000 step butuh 81 / 0,350 = 231 detik = 3,9 menit (Rumus). Training baseline di Langkah 5 butuh 4,0 menit, termasuk evaluasi setiap 250 step.

## Langkah 2: presisi fp32, tf32, dan bf16

Bilangan floating point disimpan dalam tiga bagian bit: sign (tanda), exponent (jangkauan), dan mantissa (ketelitian). Modul 0 membahasnya dengan contoh. Ringkasannya (Rumus, eps = 2^−mantissa):

| Format | Total bit | Sign | Exponent | Mantissa | eps | Angka terbesar | Byte per angka di memori |
|---|---|---|---|---|---|---|---|
| fp32 | 32 | 1 | 8 | 23 | 1,2 × 10⁻⁷ | 3,4 × 10³⁸ | 4 |
| tf32 | 19 | 1 | 8 | 10 | 9,8 × 10⁻⁴ | 3,4 × 10³⁸ | 4 (hanya mode hitung) |
| bf16 | 16 | 1 | 8 | 7 | 7,8 × 10⁻³ | 3,4 × 10³⁸ | 2 |
| fp16 | 16 | 1 | 5 | 10 | 9,8 × 10⁻⁴ | 65.504 | 2 |

Tiga cara training yang dibandingkan:

| Cara | Weight disimpan | Format matmul | Activation untuk backward | Cara mengaktifkan |
|---|---|---|---|---|
| fp32 | fp32 | fp32 penuh, tanpa Tensor Core | fp32 | bawaan PyTorch |
| tf32 | fp32 | Tensor Core, mantissa input dipotong ke 10 bit | fp32 | `torch.set_float32_matmul_precision("high")` |
| bf16 autocast | fp32 | Tensor Core bf16 | sebagian besar bf16 | `torch.autocast("cuda", dtype=torch.bfloat16)` |

Dengan autocast, weight utama dan state AdamW tetap fp32, jadi update kecil tidak hilang karena pembulatan. Operasi yang sensitif, seperti softmax di dalam cross entropy dan LayerNorm, dijalankan autocast dalam fp32. fp16 tidak dicoba, karena jangkauannya hanya sampai 65.504 sehingga training fp16 butuh teknik tambahan bernama loss scaling. Patokan dari Modul 0 (Terukur, matmul 4.096 × 4.096): fp32 5,6 TFLOPS, tf32 10,7 TFLOPS, bf16 21,2 TFLOPS.

**Eksperimen.** Tiga run 300 step (warmup 100, cosine 1e-3 ke 1e-4), seed 42, sama persis kecuali presisinya. Speed diukur di step 100–159, peak memory untuk seluruh run, dan val loss dihitung di akhir dengan cara yang sama untuk ketiganya (selalu autocast bf16).

??? example "Kode Langkah 2: tiga presisi"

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

**Hasil (Terukur):**

| Presisi | Speed (step 100–159) | Dibanding fp32 | Peak memory | MFU (terhadap 24,27 TFLOPS) | Train loss step 299 | val loss | bpb |
|---|---|---|---|---|---|---|---|
| fp32 | 49.005 tok/s | 1,00× | 1.987 MB | 16,2% | 3,9085 | 4,3180 | 1,8792 |
| tf32 | 69.192 tok/s | 1,41× | 1.987 MB | 22,8% | 3,9085 | 4,3180 | 1,8792 |
| bf16 autocast | 108.099 tok/s | 2,21× | 1.341 MB | 35,6% | 3,9092 | 4,3185 | 1,8795 |

![Speed training per presisi](../assets/charts/modul6_presisi.svg)

**Cara membaca hasil:**

- **bf16 tidak merusak loss.** Selisih val loss bf16 dengan fp32 hanya +0,0005 (4,3185 − 4,3180), jauh di bawah batas seri ±0,02 yang dipakai lab ini. Dengan seed dan urutan batch yang sama, ketiga run berjalan hampir di jalur yang sama. Ini hasil 300 step; semua training 3.000 step di modul sebelumnya juga memakai bf16.
- **bf16 2,21 kali lebih cepat dari fp32, tf32 1,41 kali.** Di matmul besar Modul 0, rasionya 3,8 kali dan 1,9 kali. Di training model lab rasionya lebih kecil, karena sebagian waktu habis di operasi selain matmul yang tidak dipercepat Tensor Core (Perkiraan, alasan yang sama dengan MFU di Langkah 1).
- **bf16 menghemat 646 MB peak memory (1.987 − 1.341), 32,5% lebih kecil.** Yang mengecil adalah activation: hasil matmul di bawah autocast disimpan dalam bf16 (2 byte), bukan fp32 (4 byte). Weight, gradient, dan state AdamW tetap fp32: 12.158.208 × (4 + 4 + 8) byte = 194.531.328 byte ≈ 186 MB di ketiga run (Rumus).
- **tf32 tidak menghemat memori**, karena tf32 hanya mode hitung di dalam matmul; tensor tetap disimpan 32 bit.
- **bf16 autocast adalah pilihan bawaan yang tepat** untuk GPU yang mendukungnya. tf32 memberi percepatan dengan satu baris kode kalau bf16 belum bisa dipakai.

## Langkah 3: `torch.compile`

Tanpa compile, PyTorch menjalankan model operasi demi operasi (mode eager). Setiap operasi kecil, misalnya penjumlahan residual, GELU, atau perkalian RoPE, menjadi satu kernel GPU sendiri yang membaca input dari memori GPU dan menulis hasilnya kembali. Untuk operasi kecil, waktunya habis untuk membaca dan menulis memori serta meluncurkan kernel, bukan untuk menghitung.

`torch.compile(model)` merekam forward dan backward pass sebagai graph, lalu compiler bawaannya (TorchInductor) membuat kernel baru yang ditulis dengan Triton. Beberapa operasi berturut-turut digabung menjadi satu kernel (kernel fusion), jadi hasil antara tidak perlu bolak-balik ke memori. Matmul besar tetap memakai cuBLAS. Ruginya, kompilasi butuh waktu di step pertama, dan bisa terjadi lagi setiap kali bentuk input atau mode model berubah.

**Eksperimen.** Setting sama persis dengan run bf16 di Langkah 2 (300 step, seed 42, speed di step 100–159), dengan model dibungkus `torch.compile` dan cache compile yang kosong.

??? example "Kode Langkah 3: training dengan torch.compile"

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

**Hasil (Terukur):** compile berhasil di setup ini (WSL2, PyTorch 2.14, Triton 3.8).

| Varian | Waktu step pertama | Speed (step 100–159) | Peak memory | val loss |
|---|---|---|---|---|
| tanpa compile (bf16 dari Langkah 2) | 0,13 s | 108.099 tok/s | 1.341 MB | 4,3185 |
| `torch.compile` | 21,49 s | 152.590 tok/s | 1.152 MB | 4,3184 |

Output juga berisi peringatan `Not enough SMs to use max_autotune_gemm mode`. Peringatan ini muncul karena GPU ini hanya punya 20 SM, terlalu sedikit untuk mode autotune matmul yang paling agresif. Mode itu tidak dipakai, jadi peringatan ini tidak memengaruhi hasil.

**Cara membaca hasil:**

- **Speed naik 1,41 kali** (152.590 / 108.099), dan MFU terhadap 24,27 TFLOPS naik dari 35,6% menjadi 152.590 × 80.027.136 / 24,27 × 10¹² = 50,3% (Rumus). Matmul-nya sama (tetap cuBLAS), jadi percepatan ini datang dari operasi kecil yang digabung. Ini mendukung dugaan di Langkah 1 bahwa sebagian besar waktu yang hilang ada di operasi selain matmul.
- **Peak memory turun 189 MB** (1.341 − 1.152), karena kernel gabungan tidak perlu menyimpan semua hasil antara.
- **Loss sama** (4,3184 dan 4,3185): compile mengubah cara menghitung, bukan apa yang dihitung.
- **Biaya compile sekitar 21,4 detik** (21,49 − 0,13). Setiap step menghemat 8.192 / 108.099 − 8.192 / 152.590 = 75,8 − 53,7 = 22,1 ms (Rumus), jadi biaya compile tertutup setelah sekitar 21,4 / 0,0221 ≈ 967 step. Untuk training 3.000 step, compile menghemat sekitar 3.000 × 22,1 ms − 21,4 s = 45 detik dari 4 menit (Rumus).
- **Kapan tidak dipakai:** untuk eksperimen di bawah sekitar 1.000 step atau kode yang sering diubah, compile tidak sebanding. Run lain di modul ini tetap tanpa compile, supaya speed-nya bisa dibandingkan dengan modul-modul sebelumnya.

## Langkah 4: sweep learning rate

Learning rate menentukan seberapa besar weight diubah di setiap step. Polanya hampir selalu sama:

| lr | Yang terjadi |
|---|---|
| terlalu kecil | loss turun dengan aman tetapi lambat; di akhir budget step, model belum sampai sejauh yang bisa dicapai |
| pas | loss turun paling cepat tanpa gangguan |
| terlalu besar | update terlalu jauh; loss turun lambat atau naik turun, grad_norm sering besar, dan di kasus berat loss melonjak (loss spike) atau training gagal |

lr terbaik berbeda untuk setiap model, ukuran batch, dan panjang training. Cara yang paling umum untuk mencarinya adalah sweep: training pendek dengan beberapa lr yang jaraknya kira-kira 3 kali, lalu dipilih yang val loss-nya terendah.

**Eksperimen.** Tiga run dengan lr puncak 3e-4, 1e-3, dan 3e-3, masing-masing 1.500 step dengan warmup 200 step dan cosine turun ke lr puncak / 10. Setting lain sama dengan baseline (seed 42, bf16, batch 32 × 256 token).

??? example "Kode Langkah 4: sweep learning rate"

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

??? example "Kode Langkah 4: tabel dan grafik sweep"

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

**Hasil (Terukur):** ketiga run selesai tanpa loss spike, masing-masing 2,0 menit.

| lr puncak | lr akhir | val loss step 500 (20 batch) | val loss akhir | bpb | Selisih dengan 1e-3 | grad_norm maks setelah warmup |
|---|---|---|---|---|---|---|
| 3e-4 | 3e-5 | 4,4267 | 3,7206 | 1,6192 | +0,4538 | 1,92 |
| 1e-3 | 1e-4 | 4,1345 | 3,2668 | 1,4217 | 0 | 1,05 |
| 3e-3 | 3e-4 | 4,1333 | 3,1629 | 1,3765 | −0,1039 | 0,87 |

![Sweep learning rate, 1.500 step](../assets/charts/modul6_lr.svg)

**Cara membaca hasil:**

- **3e-4 terlalu kecil.** val loss-nya 0,4538 lebih tinggi dari 1e-3. Model belajar dengan aman tetapi terlalu lambat untuk budget 1.500 step.
- **3e-3 lebih baik dari 1e-3 di sweep ini**, dengan selisih 0,1039, lima kali batas seri ±0,02. Jadi lr 1e-3 yang dipakai sejak Modul 2A bukan yang terbaik untuk model ini. Di step 500 keduanya sama (4,1345 dan 4,1333); selisih muncul di pertengahan, saat lr 3e-3 masih tinggi.
- **Sisi "terlalu besar" belum tercapai di range ini.** Tidak ada loss spike, dan grad_norm maksimum justru paling kecil di lr 3e-3 (0,87). Bukti untuk sisi itu ada di [Modul 3](modul3.md): training 1.000 step tanpa QK-norm di lr 3e-2 (30 kali 1e-3) berakhir di val loss 5,9127 (Terukur, Modul 3). Jadi lr terbaik model lab ada di antara 3e-3 dan 3e-2. Untuk menemukannya, sweep perlu dilanjutkan dengan 1e-2.
- **Sweep pendek punya batas.** Sweep ini 1.500 step dengan satu seed, dan lr terbaik untuk 1.500 step belum tentu sama dengan lr terbaik untuk 3.000 step atau lebih (Perkiraan). Karena itu Langkah 5 dan 6 tetap memakai 1e-3, supaya hasilnya bisa dibandingkan dengan baseline dan modul lain.

## Langkah 5: schedule cosine dan WSD

Dua schedule yang dibandingkan:

| Fase | Cosine | WSD (warmup-stable-decay) |
|---|---|---|
| warmup | lr naik linear dari hampir 0 ke puncak | sama |
| setelah warmup | lr langsung turun mengikuti kurva cosinus, sampai minimum tepat di step terakhir | lr konstan di puncak (fase stable) |
| akhir | | lr turun cepat ke minimum (fase decay), di modul ini linear selama 20% step terakhir |

<div class="viz" data-viz="lrschedule"></div>

Masalah praktis cosine: bentuk kurvanya ditentukan oleh jumlah step total. Kalau setelah 3.000 step kita ingin melanjutkan sampai 6.000 step, kurva cosine 3.000 step sudah turun ke minimum, dan training harus diulang dari awal dengan kurva 6.000 step. Selama fase stable WSD, lr tidak bergantung pada panjang training. Dari snapshot mana pun di fase stable, kita bisa membuat cabang decay pendek untuk mendapatkan model jadi, sementara run utama terus berjalan. MiniCPM (Hu dkk., 2024) memperkenalkan WSD dan memakainya untuk melanjutkan training tanpa mengulang. Hägele dkk. (2024) menunjukkan bahwa WSD dengan decay sekitar 20% step terakhir menyamai cosine (Literatur).

??? example "Kode Langkah 5: dua jadwal learning rate"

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

**Dua jadwal untuk 3.000 step, puncak 1e-3 (Rumus):**

| Step | Cosine | WSD |
|---|---|---|
| 0 | 5,00 × 10⁻⁶ | 5,00 × 10⁻⁶ |
| 199 (akhir warmup) | 1,00 × 10⁻³ | 1,00 × 10⁻³ |
| 1.000 | 8,31 × 10⁻⁴ | 1,00 × 10⁻³ |
| 1.500 | 6,00 × 10⁻⁴ | 1,00 × 10⁻³ |
| 2.399 | 1,98 × 10⁻⁴ | 1,00 × 10⁻³ |
| 2.400 (awal decay WSD) | 1,98 × 10⁻⁴ | 9,99 × 10⁻⁴ |
| 2.700 | 1,25 × 10⁻⁴ | 5,48 × 10⁻⁴ |
| 2.999 (step terakhir) | 1,00 × 10⁻⁴ | 1,00 × 10⁻⁴ |

Rata-rata lr selama 3.000 step: cosine 5,47 × 10⁻⁴, WSD 8,77 × 10⁻⁴, 1,6 kali lebih tinggi.

**Eksperimen.** Dua run 3.000 step dengan seed 42, jadi weight awal dan urutan batch-nya sama; yang berbeda hanya jadwal lr. Run cosine adalah ulangan baseline Modul 2B dengan fungsi training baru. Run WSD menyimpan snapshot (weight, state AdamW, dan state RNG) di awal step 1.200. Dari snapshot itu, notebook menjalankan cabang 300 step dengan lr turun linear dari 1e-3 ke 1e-4. Hasilnya model 1.500 step dengan jadwal WSD (decay 20% terakhir = 300 step). Pembanding yang adil untuk cabang ini adalah run cosine 1.500 step dengan lr puncak 1e-3 dari Langkah 4, yang memakai jumlah token sama.

??? example "Kode Langkah 5: training cosine dan WSD"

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

??? example "Kode Langkah 5: cabang decay dari snapshot step 1.200"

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

??? example "Kode Langkah 5: grafik val loss cosine dan WSD"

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

**Hasil (Terukur):**

| Run | Total step | Step yang benar-benar dijalankan | val loss | bpb |
|---|---|---|---|---|
| cosine 1.500 (Langkah 4, lr 1e-3) | 1.500 | 1.500 | 3,2668 | 1,4217 |
| cabang WSD dari step 1.200 | 1.500 | 300 (dari snapshot) | 3,1352 | 1,3645 |
| cosine 3.000 (ulangan baseline) | 3.000 | 3.000 | 2,9034 | 1,2636 |
| WSD 3.000 | 3.000 | 3.000 | 2,8639 | 1,2464 |

Kedua run 3.000 step masing-masing butuh 4,0 menit, dengan speed 103.555 tok/s (cosine) dan 102.975 tok/s (WSD); cabang berjalan 0,4 menit. Val loss 20 batch selama training:

| Step | cosine | WSD | Selisih (WSD − cosine) |
|---|---|---|---|
| 500 | 4,1458 | 4,1495 | +0,0037 |
| 1.000 | 3,5873 | 3,5948 | +0,0075 |
| 1.500 | 3,2555 | 3,3012 | +0,0458 |
| 2.000 | 3,0959 | 3,1752 | +0,0793 |
| 2.250 | 3,0293 | 3,1239 | +0,0946 |
| 2.500 | 2,9875 | 3,0670 | +0,0795 |
| 2.750 | 2,9590 | 2,9765 | +0,0175 |
| 2.999 | 2,9422 | 2,9000 | −0,0421 |

![Cosine dan WSD, 3.000 step](../assets/charts/modul6_schedule.svg)

**Cara membaca hasil:**

- **Ulangan baseline memberi 2,9034, sama persis dengan Modul 2B** (selisih +0,0000). Fungsi training yang baru menjalankan training yang identik, dan training di lab ini bisa diulang sampai empat angka di belakang koma.
- **WSD lebih baik 0,0395** (2,8639 − 2,9034), di atas batas seri ±0,02. Ini hasil satu seed, jadi WSD lebih baik di lab ini, tetapi belum terbukti umum.
- **Kenapa WSD menang di sini?** Dugaan kami (Perkiraan): Langkah 4 menunjukkan lr puncak 1e-3 lebih kecil dari lr terbaik model ini. Cosine menurunkan lr sejak step 200, sedangkan WSD menahan lr di puncak sampai step 2.400, sehingga rata-rata lr WSD 1,6 kali lebih tinggi. Kalau lr puncaknya sudah optimal, keunggulan ini kemungkinan mengecil; Hägele dkk. (2024) melaporkan WSD menyamai cosine, bukan selalu mengalahkannya (Literatur).
- **Selama fase stable, WSD tertinggal**, sampai +0,0946 di step 2.250. Di fase decay, val loss WSD turun 0,2239 dalam 600 step terakhir (3,1239 menjadi 2,9000), sedangkan cosine hanya turun 0,0871 di rentang yang sama. Penurunan tajam saat lr diturunkan ini juga dilaporkan MiniCPM (Literatur). Akibatnya, loss di tengah fase stable tidak menggambarkan kualitas akhir model; untuk menilai model di tengah training WSD, buat cabang decay pendek.
- **Cabang WSD 1.500 step lebih baik 0,1316 dari cosine 1.500 step** (3,1352 − 3,2668), dengan jumlah token training yang sama, dan hanya butuh 300 step baru, karena 1.200 step pertama sudah dikerjakan run WSD 3.000. Dari satu run WSD, kita bisa mendapatkan model jadi untuk beberapa panjang training. Dengan cosine, setiap panjang training butuh run baru dari step 0.
- **Syaratnya:** snapshot harus berisi state optimizer dan state RNG, bukan hanya weight. Tanpa state optimizer, AdamW mulai lagi dari nol dan beberapa step pertama cabang menjadi tidak stabil (Perkiraan); tanpa state RNG, urutan batch berubah.

## Langkah 6: ukuran model untuk compute yang tetap

Dengan compute C yang tetap, kita bisa memilih model besar dengan sedikit token, atau model kecil dengan banyak token, karena C ≈ 6 × N × D. Kaplan dkk. (2020) menyimpulkan bahwa sebagian besar tambahan compute sebaiknya dipakai untuk memperbesar model. Hoffmann dkk. (2022), di paper Chinchilla, men-train lebih dari 400 model dan menyimpulkan bahwa N dan D sebaiknya naik dengan laju yang sama, sering diringkas sebagai sekitar 20 token per parameter (Literatur). Perbedaan kedua kesimpulan itu sebagian besar berasal dari cara menghitung N: Kaplan memakai parameter non-embedding dan model kecil, Chinchilla memakai semua parameter (Pearce dan Song, 2024, Literatur). Karena itu modul ini memakai semua parameter.

Baseline lab memakai 24.576.000 token untuk 12.158.208 parameter, yaitu 2,02 token per parameter (Rumus), jauh di bawah 20. Menurut aturan Chinchilla, model lab terlalu besar untuk compute-nya.

**Rencana (Rumus).** C = 6 × 12.158.208 × 24.576.000 = 1,793 × 10¹⁵ FLOP. Untuk setiap `n_embd` (6 layer, `n_head` = `n_embd` / 64 supaya panjang per head tetap 64), D = C / (6 × N_total), dan jumlah step = D / 8.192:

??? example "Kode Langkah 6: rencana N, D, dan jumlah step"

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

| `n_embd` | `n_head` | N_total | N_nonemb | D (token) | Step | Token per parameter | Epoch data train | FLOP nyata (6N + attention) |
|---|---|---|---|---|---|---|---|---|
| 192 | 3 | 3.424.896 | 2.656.704 | 87.244.800 | 10.650 | 25,47 | 1,03 | 2,102 × 10¹⁵ |
| 256 | 4 | 5.746.176 | 4.721.920 | 52.002.816 | 6.348 | 9,05 | 0,61 | 2,038 × 10¹⁵ |
| 384 | 6 | 12.158.208 | 10.621.824 | 24.576.000 | 3.000 | 2,02 | 0,29 | 1,967 × 10¹⁵ |
| 512 | 8 | 20.929.536 | 18.881.024 | 14.278.656 | 1.743 | 0,68 | 0,17 | 1,928 × 10¹⁵ |

Menurut aturan 20 token per parameter: kalau D = 20N, maka C = 120N², jadi N_opt = √(1,793 × 10¹⁵ / 120) = 3.865.230 parameter dan D_opt = 77.304.608 token.

- **Model compute-optimal menurut Chinchilla hanya 3,9 juta parameter**, sepertiga model lab. Model `n_embd` 256 (5,7 juta parameter, 9,05 token per parameter) paling dekat dengan titik itu di antara model yang di-train.
- **Model `n_embd` 192 tidak di-train karena data kita tidak cukup.** Model ini butuh 87.244.800 token, 1,03 kali seluruh data train (84.984.943 token), jadi harus mengulang sebagian data, sedangkan model lain melihat setiap token paling banyak satu kali. Dengan 85 juta token, rasio 20 token per parameter hanya bisa dicapai model di bawah 4,2 juta parameter (84.984.943 / 20, Rumus).
- **FLOP nyata tidak persis sama.** Suku attention relatif lebih besar di model kecil: model 256 memakai FLOP nyata 3,6% lebih banyak dari model 384 (2,038 / 1,967), dan model 512 2,0% lebih sedikit.

**Eksperimen.** Model `n_embd` 256 dan 512 di-train dengan jumlah step dari tabel rencana, warmup 200 dan cosine 1e-3 ke 1e-4 sepanjang step masing-masing. lr puncak 1e-3 dipakai untuk ketiga ukuran tanpa sweep ulang. Model 384 tidak di-train lagi; hasilnya diambil dari run cosine 3.000 step di Langkah 5.

??? example "Kode Langkah 6: training dua ukuran baru"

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

??? example "Kode Langkah 6: tabel dan grafik perbandingan ukuran"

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

**Hasil (Terukur):** kedua run baru selesai tanpa loss spike.

| `n_embd` | N_total | Step | Token per parameter | val loss | bpb | Selisih dengan 384 | Speed | Peak memory | Durasi |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 5.746.176 | 6.348 | 9,05 | 2,8183 | 1,2266 | −0,0851 | 174.240 tok/s | 993 MB | 5,0 menit |
| 384 (baseline) | 12.158.208 | 3.000 | 2,02 | 2,9034 | 1,2636 | 0 | 103.555 tok/s | 1.341 MB | 4,0 menit |
| 512 | 20.929.536 | 1.743 | 0,68 | 3,0585 | 1,3311 | +0,1551 | 68.484 tok/s | 1.744 MB | 3,5 menit |

![Compute sama, ukuran model berbeda](../assets/charts/modul6_chinchilla.svg)

**Cara membaca hasil:**

- **Dengan compute yang sama, model terkecil paling baik.** Model 256 lebih baik 0,0851 dari baseline, dan model 512 lebih buruk 0,1551, keduanya jauh di atas batas ±0,02. Arahnya sesuai dengan Chinchilla: di 2,02 token per parameter, model lab terlalu besar untuk compute-nya, dan memindahkan compute dari ukuran model ke jumlah token menurunkan loss. Kurva val loss model 256 juga berada di bawah dua model lain di sepanjang sumbu compute, bukan hanya di titik akhir.
- **Titik optimumnya belum ditemukan.** Loss masih turun dari 384 ke 256, jadi ukuran terbaik ada di 5,7 juta parameter atau lebih kecil. Chinchilla memprediksi sekitar 3,9 juta. Model 192 atau lebih kecil tidak bisa diuji dengan adil karena datanya kurang.
- **Angka 20 tidak bisa dibaca harfiah di skala ini.** Ada empat batasan: (1) hanya tiga titik dan satu seed; (2) lr 1e-3 dipakai untuk semua ukuran tanpa sweep ulang, padahal Langkah 4 menunjukkan 1e-3 belum optimal untuk model 384, dan lr terbaik biasanya berubah dengan ukuran model (Perkiraan); (3) aturan 20 token per parameter berasal dari model 70 juta sampai 16 miliar parameter di paper Chinchilla (Literatur); (4) di model sekecil ini embedding adalah bagian besar dari N (17,8% untuk model 256: 1.024.256 / 5.746.176), sehingga hasilnya peka terhadap cara menghitung N.
- **Compute-optimal dalam FLOP belum tentu tercepat di laptop.** FLOP-nya sama, tetapi model 256 butuh 5,0 menit dan model 512 hanya 3,5 menit. Dari speed terukur, FLOP/s model 256 adalah 174.240 × 39.195.648 = 6,83 TFLOP/s, model 384 103.555 × 80.027.136 = 8,29 TFLOP/s, dan model 512 68.484 × 135.014.400 = 9,25 TFLOP/s (Rumus). Model yang lebih besar memakai GPU lebih efisien karena matmul-nya lebih besar. Kalau yang dibatasi adalah waktu, bukan FLOP, titik terbaiknya bergeser sedikit ke model yang lebih besar.
- **LLM modern sengaja di-train jauh di atas 20 token per parameter.** Aturan Chinchilla hanya mengoptimalkan biaya training. Model yang akan dipakai jutaan kali lebih murah dijalankan kalau ukurannya kecil. Llama 3 8B, misalnya, di-train dengan sekitar 15 triliun token, hampir 1.900 token per parameter (Literatur).

## Langkah 7: rekomendasi dan batasan

Semua hasil di modul ini dari model lab (12,2 juta parameter kecuali di Langkah 6, RoPE, context length 256, batch 32 × 256 token), satu seed.

| Keputusan | Rekomendasi | Alasan |
|---|---|---|
| Perencanaan | hitung FLOP dengan 6N + 12 × `n_layer` × `n_embd` × T per token, lalu perkirakan waktu dengan MFU 30–50% | cocok dengan waktu terukur baseline (Langkah 1) |
| Presisi | bf16 autocast, weight dan optimizer tetap fp32 | 2,21 kali lebih cepat, 32,5% lebih hemat peak memory, loss sama (Langkah 2) |
| `torch.compile` | pakai untuk training panjang (lebih dari sekitar 1.000 step); matikan selama kode masih sering diubah | 1,41 kali lebih cepat, tetapi compile butuh sekitar 21 detik setiap kali dijalankan (Langkah 3) |
| Learning rate | sweep dengan jarak sekitar 3 kali (misalnya 3e-4, 1e-3, 3e-3, 1e-2) di training pendek, sebelum training panjang | lr bawaan 1e-3 belum optimal untuk model lab (Langkah 4) |
| Schedule | WSD dengan decay sekitar 20% terakhir; simpan snapshot lengkap (weight, optimizer, RNG) di fase stable | setara atau lebih baik dari cosine, dan training bisa diperpanjang atau dicabangkan tanpa mengulang (Langkah 5) |
| Ukuran model | untuk compute budget tertentu, mulai dari sekitar 20 token per parameter; naikkan token per parameter kalau model akan sering dipakai | model yang terlalu besar untuk compute-nya kalah (Langkah 6) |

**Batasan:**

| Batasan | Dampaknya |
|---|---|
| Satu seed untuk setiap run | selisih di bawah ±0,02 dianggap seri; selisih yang lebih besar (WSD, sweep lr, ukuran model) tetap perlu dicek dengan seed lain sebelum dianggap umum |
| Sweep lr berhenti di 3e-3 | sisi "terlalu besar" belum terlihat; lr terbaik model lab belum ditemukan |
| Model kecil, context length 256, data 85 juta token | rasio 20 token per parameter tidak bisa dicapai model di atas 4,2 juta parameter; hasil Langkah 6 hanya menunjukkan arah |
| lr 1e-3 dipakai di Langkah 5 dan 6 | lr ini belum optimal; keunggulan WSD dan urutan ukuran model bisa berubah dengan lr yang di-sweep untuk setiap setting |
| Puncak bf16 RTX 4050 Laptop diturunkan dari whitepaper RTX 4090 dan angka AI TOPS | NVIDIA tidak menerbitkan angka TFLOPS bf16 untuk GPU laptop ini, dan clock berbeda antar laptop; MFU ditampilkan untuk empat angka puncak |
| Speed hanya dibandingkan di sesi yang sama | speed antar modul bisa berbeda beberapa persen karena kondisi GPU laptop |

## Ringkasan

1. **Biaya training model lab 80.027.136 FLOP per token** (6N = 72.949.248, attention 8,8%), atau 1,967 × 10¹⁵ FLOP untuk 3.000 step (Rumus). MFU-nya 35,0% terhadap puncak spesifikasi 24,27 TFLOPS dan 38,1% terhadap puncak di clock terukur 2.175 MHz.
2. **bf16 autocast 2,21 kali lebih cepat dari fp32** (108.099 dan 49.005 tok/s), dengan peak memory 646 MB lebih kecil dan val loss sama (4,3185 dan 4,3180). tf32 1,41 kali lebih cepat tanpa menghemat memori.
3. **`torch.compile` 1,41 kali lebih cepat** (152.590 tok/s, MFU 50,3%) dan menghemat 189 MB, dengan biaya compile 21,4 detik yang tertutup setelah sekitar 967 step.
4. **Sweep lr 1.500 step:** 3e-4 terlalu kecil (3,7206), 1e-3 memberi 3,2668, dan 3e-3 terbaik (3,1629). Sisi "terlalu besar" belum tercapai di range ini.
5. **WSD 3.000 step memberi 2,8639, cosine 2,9034.** Cabang decay 300 step dari snapshot WSD memberi 3,1352, lebih baik dari cosine 1.500 step (3,2668) dengan jumlah token sama.
6. **Dengan compute sama, model 5,7 juta parameter terbaik** (2,8183), di atas model 12,2 juta (2,9034) dan 20,9 juta (3,0585). Arahnya sesuai dengan Chinchilla; titik optimumnya belum ditemukan karena data terbatas.

Modul berikutnya, [Modul 7](modul7.md), menggabungkan temuan semua modul menjadi satu model.

## Latihan

**1.** Hitung FLOP per token dan total FLOP training untuk model `n_embd` 512 (6 layer, T = 256, N_total = 20.929.536) yang di-train 1.743 step × 8.192 token.

<details markdown="1"><summary>Jawaban</summary>

6 × 20.929.536 = 125.577.216; suku attention 12 × 6 × 512 × 256 = 9.437.184; total 135.014.400 FLOP per token. D = 1.743 × 8.192 = 14.278.656 token, jadi total 135.014.400 × 14.278.656 ≈ 1,928 × 10¹⁵ FLOP, sama dengan kolom FLOP nyata di tabel rencana Langkah 6.

</details>

**2.** Dengan MFU 35% terhadap puncak 24,27 TFLOPS, berapa lama training model 124 juta parameter dengan 10 miliar token di laptop ini? Abaikan suku attention.

<details markdown="1"><summary>Jawaban</summary>

C = 6 × 124 × 10⁶ × 10 × 10⁹ = 7,44 × 10¹⁸ FLOP. FLOP/s efektif = 0,35 × 24,27 × 10¹² = 8,49 × 10¹² FLOP/s. Waktu = 7,44 × 10¹⁸ / 8,49 × 10¹² ≈ 876.000 detik ≈ 243 jam ≈ 10,1 hari.

</details>

**3.** Kenapa bf16 autocast menurunkan peak memory, sedangkan tf32 tidak?

<details markdown="1"><summary>Jawaban</summary>

Di bawah autocast, hasil matmul (activation yang disimpan untuk backward) disimpan dalam bf16, 2 byte per angka, bukan 4 byte. tf32 hanya mengubah cara Tensor Core mengalikan; semua tensor tetap disimpan dalam fp32, jadi memorinya sama dengan fp32 (1.987 MB di keduanya).

</details>

**4.** Di Langkah 3, compile butuh 21,4 detik dan menghemat 22,1 ms per step. Berapa waktu yang dihemat (atau hilang) untuk training 500 step dan 6.000 step?

<details markdown="1"><summary>Jawaban</summary>

500 step: hemat 500 × 22,1 ms = 11,1 detik, dikurangi compile 21,4 detik, jadi rugi 10,4 detik. 6.000 step: hemat 6.000 × 22,1 ms = 132,6 detik, dikurangi 21,4 detik, jadi untung 111,2 detik (sekitar 1,9 menit).

</details>

**5.** Dari run WSD 3.000 step, kita ingin model jadi untuk total 2.000 step dengan decay 20%. Di step berapa snapshot harus diambil, dan berapa step cabang decay-nya?

<details markdown="1"><summary>Jawaban</summary>

Decay 20% dari 2.000 step = 400 step, jadi snapshot diambil di awal step 1.600. Step itu masih di fase stable run 3.000, yang baru mulai decay di step 2.400. Cabang berjalan dari step 1.600 sampai 1.999 dengan lr turun linear ke 1e-4.

</details>

## Bacaan lanjutan

Buku dan sumber di bagian atas tabel menjelaskan topik modul ini dengan bahasa yang mudah diikuti. Paper di bagian bawah adalah sumber asli rumus dan tekniknya.

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Bab 5, *Pretraining on unlabeled data* (training loop dan evaluasi loss); Lampiran D, *Adding bells and whistles to the training loop* (warmup, cosine decay, gradient clipping) | membangun training loop dan schedule langkah demi langkah dengan PyTorch |
| Jacob Austin dkk. (Google DeepMind), *How to Scale Your Model*, 2025, gratis di [jax-ml.github.io/scaling-book](https://jax-ml.github.io/scaling-book/) | bagian *All About Rooflines* dan *All the Transformer Math You Need to Know* | cara menghitung FLOP training (termasuk 6ND dan attention) dan batas kecepatan hardware, dijelaskan dari dasar |
| Stas Bekman, *Machine Learning Engineering Open Book*, gratis di [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | bagian accelerator (TFLOPS dan MFU) dan bagian training (performance, presisi, stabilitas) | catatan praktis dari pengalaman men-train LLM besar |
| Andrej Karpathy, video *Let's reproduce GPT-2 (124M)*, 2024, di YouTube, dan repo [nanoGPT](https://github.com/karpathy/nanoGPT) | bagian TF32, bf16 autocast, `torch.compile`, dan learning rate schedule; fungsi `estimate_mfu` di nanoGPT | menunjukkan bagaimana setiap trik di Langkah 1–4 menaikkan speed training GPT-2 |
| Dokumentasi PyTorch, [Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html) dan [tutorial `torch.compile`](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) | daftar operasi yang dijalankan autocast dalam bf16 dan fp32; cara kerja dan batasan compile | sumber resmi untuk Langkah 2 dan 3 |
| NVIDIA, *NVIDIA Ada GPU Architecture* (whitepaper), [PDF](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf), dan [halaman perbandingan GeForce Laptop](https://www.nvidia.com/en-us/geforce/laptops/compare/) | Appendix A, Table 2 (TFLOPS Tensor Core RTX 4090); spesifikasi RTX 4050 Laptop | sumber angka puncak di Langkah 1 |
| Jared Kaplan dkk., *Scaling Laws for Neural Language Models*, 2020, [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | Bagian 2.1 dan Tabel 1 (menghitung parameter dan FLOP per token) | asal rumus C ≈ 6ND dan cara menghitung N tanpa embedding |
| Jordan Hoffmann dkk., *Training Compute-Optimal Large Language Models* (Chinchilla), 2022, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | tabel ukuran model compute-optimal dan Appendix F (menghitung FLOP termasuk attention) | sumber aturan N dan D naik bersama di Langkah 6 |
| Tim Pearce dan Jinyeop Song, *Reconciling Kaplan and Chinchilla Scaling Laws*, 2024, [arXiv:2406.12907](https://arxiv.org/abs/2406.12907) | penjelasan perbedaan hasil Kaplan dan Chinchilla | alasan modul ini memakai semua parameter sebagai N |
| Aakanksha Chowdhery dkk., *PaLM: Scaling Language Modeling with Pathways*, 2022, [arXiv:2204.02311](https://arxiv.org/abs/2204.02311) | Appendix B, definisi MFU | sumber definisi MFU dan rumus FLOP dengan suku attention |
| Shengding Hu dkk., *MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies*, 2024, [arXiv:2404.06395](https://arxiv.org/abs/2404.06395) | bagian WSD learning rate scheduler | sumber schedule WSD dan pola loss yang turun tajam saat decay |
| Alexander Hägele dkk., *Scaling Laws and Compute-Optimal Training Beyond Fixed Training Durations*, 2024, [arXiv:2405.18392](https://arxiv.org/abs/2405.18392) | perbandingan WSD (dengan cooldown) dan cosine | menunjukkan WSD menyamai cosine dan bisa dipakai ulang untuk beberapa panjang training |
| Paulius Micikevicius dkk., *Mixed Precision Training*, 2018, [arXiv:1710.03740](https://arxiv.org/abs/1710.03740) | salinan weight fp32 dan loss scaling | sumber asli mixed precision |
| Dhiraj Kalamkar dkk., *A Study of BFLOAT16 for Deep Learning Training*, 2019, [arXiv:1905.12322](https://arxiv.org/abs/1905.12322) | perbandingan training bf16 dan fp32 | bukti bahwa bf16 bisa menggantikan fp32 tanpa loss scaling |
| Ilya Loshchilov dan Frank Hutter, *SGDR: Stochastic Gradient Descent with Warm Restarts*, 2016, [arXiv:1608.03983](https://arxiv.org/abs/1608.03983) | rumus cosine annealing | asal schedule cosine |

## Unduh

- [Notebook Modul 6 (.ipynb)](../downloads/modul6.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 1](modul1.md), [Modul 2A](modul2a.md), dan [Modul 2B](modul2b.md) dulu. Notebook ini memakai `tokenizer/bpe_idwiki_4000.json`, `data/*.bin`, `data/meta.json`, dan `ckpt/modul2_rope.pt`. Langkah 0 notebook memuat semua alat dan memeriksa bahwa checkpoint Modul 2B memberi val loss 2,9034.
- Paket: `torch` dengan CUDA (lab ini memakai 2.14.0, dengan `triton` 3.8 untuk `torch.compile`), `numpy`, `pandas`, `matplotlib`, `regex`. Langkah 1 memakai program `nvidia-smi` untuk membaca clock GPU.
- Waktu di RTX 4050 Laptop: total 1.634 detik ≈ 27,2 menit (Terukur), dengan 13 run training sepanjang 110 sampai 6.348 step. Langkah 2 sekitar 2,1 menit, Langkah 3 0,7 menit, Langkah 4 6,3 menit, Langkah 5 8,8 menit, Langkah 6 8,9 menit.
- Jalankan sel dari atas ke bawah. Langkah 5 dan 6 memakai hasil training Langkah 4 dan 5. Kalau kernel di-restart, mulai lagi dari Langkah 0.
- Hasil dicatat ke `results/modul6.csv`, `results/modul6_presisi.csv`, `results/modul6_compile.csv`, dan `results/modul6_chinchilla.csv`; checkpoint ke `ckpt/modul6_cosine.pt` dan `ckpt/modul6_wsd.pt`.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
