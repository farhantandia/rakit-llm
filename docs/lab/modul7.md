# Modul 7 · Penutup

Setelah [Modul 0](modul0.md) sampai [Modul 6](modul6.md) menguji komponen model bahasa satu per satu (tokenizer, posisi, attention, normalisasi, FFN, dan konfigurasi training), modul ini melanjutkan ke tahap penggabungan penuh. Pada eksperimen tunggal sebelumnya (disebut **ablation**), hanya satu bagian yang ditukar agar kita tahu pasti sumber selisih `val_loss`.

LLM modern seperti LLaMA, OLMo 2, dan Qwen3 tidak memakai satu komponen baru saja, melainkan menggabungkan semuanya sekaligus. Di modul ini, istilah **resep** berarti **paket arsitektur model** (susunan 5 komponen utama: posisi, normalisasi, FFN, attention, dan QK-norm), bukan sekadar kiasan. Kita membandingkan dua paket arsitektur lengkap:

| | Resep GPT-2 | Resep modern |
|---|---|---|
| Posisi | learned position embedding (tabel `wpe`) | RoPE |
| Normalisasi | LayerNorm, pre-norm | RMSNorm, pre-norm |
| FFN | GELU, hidden 4 × 384 = 1.536 | SwiGLU, hidden 1.024 |
| Attention | MHA, 6 head q dan 6 head kv | GQA, 6 head q dan 2 head kv |
| QK-norm | tidak | ya |

Contoh sederhananya: [Modul 2B](modul2b.md) menemukan RoPE 0,0898 lebih baik dari learned position embedding, dan [Modul 3](modul3.md) menemukan QK-norm 0,0477 lebih baik dari model RoPE tanpa QK-norm. Kalau keduanya dipasang bersama, apakah perbaikannya menjadi 0,0898 + 0,0477 = 0,1375 (Rumus)? Modul ini menjawab pertanyaan itu untuk kelima komponen sekaligus.

Kedua resep di-train dengan setting yang sama persis dengan modul-modul sebelumnya, di sesi yang sama, lalu dibandingkan: val loss, speed, memori, ukuran KV cache, dan contoh teks. Modul ini juga merangkum seluruh lab: apa yang ditanyakan setiap modul, angka apa yang terukur, dan apa yang tidak dicakup lab ini.

## Tujuan modul

Setelah modul ini selesai, kita bisa:

1. Menyebutkan pertanyaan dan jawaban terukur setiap modul di lab ini.
2. Menjelaskan beda resep GPT-2 dan resep modern komponen demi komponen, beserta modul yang membahasnya.
3. Membandingkan kedua resep secara adil: val loss, bpb, speed training, peak memory, dan jumlah parameter, diukur di sesi yang sama.
4. Menilai apakah perbaikan dari setiap modul menjumlah ketika digabung, dan menjelaskan kenapa jawabannya tidak selalu ya.
5. Menghitung ukuran KV cache kedua resep dengan rumus, lalu membaca hasil pengukuran speed generate dengan dan tanpa KV cache.
6. Membaca contoh teks model kecil dengan kritis: teksnya terlihat lancar, tetapi isinya sering salah.
7. Menyebutkan hal-hal penting yang tidak dicakup lab ini, beserta bacaan untuk mempelajarinya.

## Kenapa ini penting

| Hal | Masalahnya | Dibahas di |
|---|---|---|
| Hasil satu ablation belum tentu berlaku saat digabung | dua perbaikan yang masing-masing 0,05 tidak otomatis menjadi 0,10; bisa lebih kecil, bisa juga lebih besar | Langkah 3 |
| Komponen modern tidak hanya dipilih karena val loss | GQA hampir tidak mengubah val loss, tetapi memperkecil KV cache 3 kali. Ukuran KV cache menentukan biaya saat model dipakai. Qwen3 memakai GQA (Literatur) | Langkah 4 |
| val loss rendah belum berarti model berguna | model 11–12 juta parameter bisa menulis kalimat yang rapi tetapi faktanya salah | Langkah 5 |
| Lab ini kecil | banyak keputusan penting LLM sungguhan (skala, data, fine-tune, evaluasi) tidak terukur di sini | Langkah 6 |

Resep modern di modul ini mengikuti model publik. LLaMA (Touvron dkk., 2023) mengganti tiga komponen GPT sekaligus: RMSNorm pre-norm, SwiGLU, dan RoPE. Qwen3 (Qwen Team, 2025) memakai kelimanya, termasuk GQA dan QK-norm (Literatur). Dengan menggabungkannya di model kecil, kita bisa melihat sendiri berapa yang didapat dan berapa biayanya.

## Prasyarat

- **Pengetahuan:** [Modul 0](modul0.md) (alat ukur), [Modul 2A](modul2a.md) (training GPT kecil), [Modul 2B](modul2b.md) (posisi, RoPE), dan [Modul 3](modul3.md) (attention, KV cache, GQA, QK-norm). [Modul 4](modul4.md), [Modul 5](modul5.md), dan [Modul 6](modul6.md) membantu, tetapi kode yang dibutuhkan sudah ditulis ulang di notebook modul ini. Teori dasarnya ada di [Fondasi](../teori/fondasi.md) dan [Sistem](../teori/sistem.md).
- **File dari modul sebelumnya:** tokenizer, data, empat checkpoint, dan file hasil `results/modul*.csv`. Daftar lengkapnya ada di bagian Unduh.
- **Untuk menjalankan notebook:** GPU NVIDIA yang mendukung bf16 dan FlashAttention (generasi Ampere atau lebih baru), PyTorch dengan CUDA, dan sekitar 9 menit di laptop lab ini (RTX 4050 Laptop 6 GB).

Sebelum membandingkan apa pun, notebook memuat ulang semua alat dari modul sebelumnya (Langkah 0 di notebook). Kelas model di modul ini punya semua pilihan komponen sekaligus, sehingga satu kelas bisa membangun kedua resep. Hasil cek kelas ini ada di Langkah 2.

**Kode persiapan.** Empat blok berikut berisi kode Langkah 0 di notebook: alat ukur, tokenizer dan data, kelas model, serta fungsi training. Blok kode di halaman ini tertutup; klik judulnya untuk membuka.

??? example "Kode persiapan 1: alat ukur (bench, memori, seed, log CSV)"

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

??? example "Kode persiapan 3: model GPT dengan semua pilihan komponen"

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

??? example "Kode persiapan 4: training, evaluasi, dan generate"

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

## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 1 | Apa yang ditanyakan dan ditemukan setiap modul? | lihat tabel di Langkah 1; semua angka dibaca dari file CSV hasil setiap modul |
| 2 | Apa beda kedua resep, dan berapa parameter masing-masing? | 12.256.512 parameter untuk resep GPT-2, 10.979.328 untuk resep modern (10,4% lebih kecil); FFN sama besar |
| 3 | Kalau di-train dengan setting yang sama, berapa selisihnya? Apakah perbaikan menjumlah? | val loss 2,8546 dibanding 2,9932 (−0,1386); 27% lebih lambat per step; 83% dari jumlah perbaikan masing-masing |
| 4 | Berapa ukuran KV cache dan speed generate? | 9 KB dan 3 KB per token (Rumus); KV cache mempercepat generate 5,61 × dan 3,59 × di batch 16, tidak di batch 1 |
| 5 | Seperti apa teks yang ditulis kedua model? | bahasa Indonesia yang lancar dengan format Wikipedia, tetapi faktanya karangan |
| 6 | Apa yang tidak dicakup lab ini? | skala, kualitas data, SFT, RLHF, evaluasi dengan benchmark, beberapa seed, training di banyak GPU |

!!! note "Label angka"
    Setiap angka diberi label **Terukur** (keluar dari menjalankan notebook lab), **Rumus** (dihitung, hitungannya ditulis), **Perkiraan** (taksiran atau dugaan yang belum diukur langsung), atau **Literatur** (dari paper atau technical report model lain). Definisinya ada di [halaman utama](../index.md).

## Glosarium

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| Resep | Satu susunan lengkap pilihan komponen model: posisi, normalisasi, FFN, attention. | resep GPT-2, resep modern |
| Ablation | Eksperimen yang hanya mengganti satu komponen, sementara semua yang lain tetap, supaya efek komponen itu terlihat sendiri. | Modul 2B, 3, 4, 5 |
| Menjumlah (additive) | Keadaan ketika efek beberapa perubahan yang digabung sama dengan jumlah efek masing-masing. | Langkah 3c |
| Token | Potongan teks yang menjadi satuan input model. | "Pembangkit" menjadi `'Pemb'`, `'angk'`, `'it'` |
| Embedding | Vektor angka yang mewakili satu token atau satu posisi. | 384 angka per token |
| Learned position embedding, `wpe` | Tabel posisi yang di-train: satu vektor 384 angka untuk setiap posisi 0–255, ditambahkan ke embedding token. | 256 × 384 = 98.304 parameter |
| RoPE (rotary position embedding) | Cara memberi informasi posisi dengan memutar q dan k sesuai posisi token, di setiap layer. Tidak punya parameter. | Modul 2B |
| Normalisasi | Operasi yang menskalakan ulang vektor activation supaya besarnya terjaga dari layer ke layer. | `ln_1`, `ln_2`, `ln_f` |
| LayerNorm | Normalisasi yang mengurangi rata-rata vektor, membaginya dengan simpangan baku, lalu mengalikannya dengan weight gamma. | `nn.LayerNorm(384, bias=False)` |
| RMSNorm | Normalisasi yang hanya membagi vektor dengan akar rata-rata kuadratnya (root mean square), tanpa mengurangi rata-rata, lalu mengalikannya dengan gamma. | `nn.RMSNorm(384)` |
| Pre-norm, post-LN | Pre-norm menormalkan input sebelum attention dan sebelum FFN: x + attn(norm(x)). Post-LN menormalkan sesudah penjumlahan: norm(x + attn(x)), dipakai Transformer asli. | kedua resep memakai pre-norm |
| Residual stream | Vektor setiap token yang mengalir dari block ke block; attention dan FFN menambahkan hasilnya ke vektor ini. Di lab ini disimpan dalam fp32. | `x = x + self.attn(self.ln_1(x))` |
| FFN (feed-forward network) | Bagian block sesudah attention yang memproses setiap token sendiri-sendiri: perbesar, fungsi aktivasi, perkecil lagi. | kelas `MLP` |
| Hidden size FFN | Lebar lapisan tengah FFN. | GELU 1.536, SwiGLU 1.024 |
| GELU | Fungsi aktivasi GPT-2: mirip ReLU, tetapi melengkung halus di sekitar 0. | `F.gelu` |
| SwiGLU, SiLU | SwiGLU memakai dua proyeksi: satu dilewatkan SiLU (x × sigmoid(x)) sebagai gerbang, lalu dikalikan elemen demi elemen dengan proyeksi kedua. | `F.silu(gate) * up` |
| MoE (mixture of experts) | FFN yang terdiri dari beberapa expert; router memilih sebagian expert untuk setiap token. | Modul 5 |
| Param-matched | Dua varian disamakan jumlah parameternya, supaya selisih hasil tidak bisa dijelaskan oleh model yang lebih besar. | SwiGLU 3 × 384 × 1.024 = GELU 2 × 384 × 1.536 |
| q, k, v | Query, key, value: tiga vektor per token per head di attention. | 64 angka per head |
| MHA, GQA, MQA | MHA (multi-head attention): setiap head q punya k dan v sendiri. GQA (grouped-query attention): beberapa head q berbagi satu k dan v. MQA (multi-query attention): semua head q berbagi satu k dan v. | MHA 6 head kv, GQA-2 2 head kv |
| `n_kv_head` | Jumlah head k dan v. | 6 untuk resep GPT-2, 2 untuk resep modern |
| QK-norm | RMSNorm pada q dan k setiap head sebelum skor attention dihitung. | Modul 3 |
| FlashAttention | Algoritma attention yang menghitung per blok tanpa menyimpan tabel skor T × T. | Modul 3 |
| Sliding window, hybrid | Sliding window: setiap token hanya melihat sejumlah token terakhir. Hybrid: sebagian layer memakai window, sebagian attention penuh. | window 64 di Modul 3 |
| ALiBi, YaRN | ALiBi: memberi posisi dengan mengurangi skor attention sebanding jarak. YaRN: cara memperpanjang context length model RoPE tanpa training ulang. | Modul 2B |
| Weight tying | Matriks embedding token dipakai ulang sebagai matriks output (`lm_head`). | 4.001 × 384 parameter dipakai dua kali |
| Parameter | Angka di dalam model yang diubah oleh training. | 12.256.512 di resep GPT-2 |
| Loss, val loss | Ukuran seberapa salah tebakan token berikutnya; val loss dihitung di data validasi yang tidak dipakai training. | patokan Modul 2B: 2,9034 |
| bpb (bits per byte) | val loss / ln 2 / byte per token. Bisa dibandingkan antar tokenizer. | 3,31 byte per token di data validasi |
| Seri | Selisih val loss di bawah ±0,02, batas variasi akibat seed di lab ini. | RMSNorm dibanding LayerNorm |
| Seed | Angka awal pembangkit bilangan acak. Seed yang sama memberi weight awal dan urutan batch yang sama. | seed 42 |
| Learning rate, warmup, cosine, WSD | Learning rate: besar perubahan weight per step. Warmup: naik pelan di awal. Cosine: turun mengikuti kurva cosinus. WSD (warmup-stable-decay): warmup, datar lama, lalu turun cepat di akhir. | 1e-3, warmup 200 step, cosine sampai 1e-4 |
| AdamW, weight decay, gradient clipping | AdamW: optimizer standar LLM. Weight decay: menarik weight sedikit ke 0 di setiap step. Gradient clipping: membatasi panjang gradient. | weight decay 0,1; clipping 1,0 |
| grad_norm | Panjang vektor gradient di satu step, dicetak di log training. | 0,55–0,75 untuk resep modern |
| bf16, fp32, tf32 | Format angka: bf16 16 bit, fp32 32 bit, tf32 format matmul GPU NVIDIA dengan presisi lebih rendah dari fp32. Autocast menjalankan matmul dalam bf16 sementara weight tetap fp32. | Modul 0, Modul 6 |
| tok/s | Token per detik, ukuran speed training atau generate. | 135.091 tok/s |
| Peak memory | Pemakaian memori GPU tertinggi selama training. | 1.605 MB |
| Checkpoint | File berisi config dan weight model yang sudah di-train. | `ckpt/modul7_modern.pt` |
| KV cache | Tempat menyimpan k dan v semua token yang sudah diproses, di setiap layer, supaya tidak dihitung ulang saat generate. | Langkah 4 |
| Prefill, decode | Prefill: memproses seluruh prompt sekaligus. Decode: membuat token baru satu per satu. | prompt 16 token, lalu 240 token decode |
| Generate, prompt | Generate: membuat teks token demi token. Prompt: teks awal yang diberikan ke model. | "Sejarah kota Jakarta" |
| Greedy, sampling | Greedy: selalu memilih token dengan skor tertinggi. Sampling: memilih token secara acak sesuai peluangnya. | greedy di Langkah 4, sampling di Langkah 5 |
| Temperature, top-k | Temperature: pembagi logits sebelum softmax; di bawah 1 membuat pilihan lebih yakin. Top-k: hanya k token dengan skor tertinggi yang boleh dipilih. | temperature 0,8; top-k 50 |
| Logits | Skor mentah model untuk setiap token di kamus, sebelum diubah menjadi peluang. | 4.001 angka per posisi |
| Batch, B | Sekelompok sequence yang diproses bersamaan; B adalah jumlahnya. | B=1 dan B=16 di Langkah 4 |
| Biaya peluncuran (launch overhead) | Waktu tetap yang dibutuhkan CPU untuk menyuruh GPU menjalankan satu operasi. Untuk operasi yang sangat kecil, biaya ini lebih besar dari waktu hitungnya. | Langkah 4 |
| Fused kernel, `torch.compile` | Fused kernel: beberapa operasi kecil digabung menjadi satu program GPU. `torch.compile`: fungsi PyTorch yang menerjemahkan model menjadi kernel yang lebih efisien. | Langkah 3b, Modul 6 |
| FLOP | Satu operasi hitung pada bilangan desimal. Training kira-kira butuh 6 × parameter × token FLOP. | Modul 6 |
| Pretraining | Training awal model dengan tugas menebak token berikutnya pada teks dalam jumlah besar. Semua training di lab ini adalah pretraining. | |
| SFT (supervised fine-tuning) | Training lanjutan dengan contoh pasangan instruksi dan jawaban yang baik, supaya model belajar menjawab instruksi. | Langkah 6 |
| RLHF, DPO, GRPO | RLHF (reinforcement learning from human feedback): training lanjutan dengan sinyal "jawaban mana yang lebih baik" dari manusia. DPO (direct preference optimization): memakai pasangan jawaban lebih baik dan lebih buruk tanpa reward model terpisah. GRPO (group relative policy optimization): membandingkan beberapa jawaban model untuk soal yang sama. | Langkah 6 |
| Benchmark evaluasi | Kumpulan soal standar untuk mengukur kemampuan model. | MMLU |
| Scaling law | Hubungan terukur antara ukuran model, jumlah token training, compute, dan loss. | Langkah 6 |
| Deduplication | Menghapus dokumen yang sama atau hampir sama dari data training. | Langkah 6 |
| Hallucination | Teks model yang terdengar meyakinkan tetapi isinya tidak benar. | Langkah 5 |
| CSV | File tabel berbentuk teks, satu baris per data. | `results/modul7.csv` |

## Langkah 1: Ringkasan perjalanan

Setiap modul di lab ini menulis hasilnya ke file CSV di folder `results/`. Output sel notebook bisa hilang saat notebook dijalankan ulang, sedangkan file CSV tetap ada. Karena itu ringkasan di langkah ini dibaca dari file CSV, bukan disalin dari teks modul.

**Eksperimen:** notebook membaca semua file `results/modul*.csv` dari Modul 0 sampai 6 (19 file) dan mencetak setiap run training yang mencatat val loss (44 baris). Tidak ada model yang di-train di langkah ini.

??? example "Kode Langkah 1: membaca semua file CSV hasil dan mencetak ringkasannya"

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

**Hasil (Terukur):**

| Modul | Pertanyaan | Temuan utama |
|---|---|---|
| [0 · GPU dan alat ukur](modul0.md) | Bagaimana mengukur waktu, memori, dan pengaruh seed dengan benar? | tanpa `torch.cuda.synchronize()` matmul terlihat 0,785 ms, padahal 27,201 ms; matmul 4.096 × 4.096 di bf16 sekitar 4 kali lebih cepat dari fp32 (6,82 ms dan 20,2 TFLOPS dibanding 27,29 ms dan 5,0 TFLOPS); seed saja membuat loss model kecil berbeda sampai 2,3 kali |
| [1 · Tokenizer](modul1.md) | Berapa token per kata untuk bahasa Indonesia, dan perlukah kamus sendiri? | BPE dengan kamus 4.000 yang dibangun dari Wikipedia Indonesia: 2,22 token per kata; GPT-2 2,69; Qwen3 2,31; Qwen3.5 1,86; char-level 7,22 |
| [2A · GPT mini pertama](modul2a.md) | Bisakah GPT kecil di-train dari nol di laptop? | 12.256.512 parameter, 3.000 step dalam 3,6 menit; val loss 2,9932, bpb 1,3027, lebih baik dari kompresi gzip (bpb 2,673) dan xz (2,031) |
| [2B · Positional encoding](modul2b.md) | Cara memberi posisi mana yang terbaik? | learned 2,9932, sinusoidal 3,0000, RoPE 2,9034, ALiBi 2,8949; di 1.024 token RoPE rusak (3,9261) dan ALiBi stabil (2,7902); YaRN memperbaiki RoPE di posisi 256 ke atas dari 4,2769 ke 2,8445. RoPE dipilih untuk modul berikutnya |
| [3 · Attention](modul3.md) | Bagaimana attention dihitung lebih murah, dan mekanisme mana yang layak dipakai? | FlashAttention di T = 2.048: 6,53 ms dan 169 MB, manual 112,44 ms dan 3.149 MB; KV cache 3,0 kali lebih cepat; GQA-2 2,8961 dan MQA 2,8944 (seri dengan MHA); window 64 di semua layer 2,9594, hybrid 2,9016; QK-norm 2,8557 dan tetap belajar di lr 0,03 (3,7923, tanpa QK-norm 5,9127) |
| [4 · Normalisasi](modul4.md) | LayerNorm atau RMSNorm, dan di mana letaknya? | pre-LN 2,9034, pre-RMSNorm 2,9006 (seri); post-LN 2,8815 di lr normal, tetapi macet di sekitar 6,9 pada lr 3e-3 dan 1e-2; letak norm ala OLMo 2 tanpa QK-norm 3,2492. Speed training pre-RMSNorm 89.481 tok/s, pre-LN 104.959 tok/s |
| [5 · Feed-forward network](modul5.md) | GELU, ReLU, SwiGLU, atau MoE? | GELU 2,9034, ReLU 2,8966, SwiGLU dengan hidden 1.024 2,8832 (−0,0202, di batas seri); MoE 4 expert top-2 2,8271 dengan 19,2 juta parameter total dan 12,2 juta parameter aktif, tetapi speed 58.938 tok/s dibanding 98.759 tok/s untuk SwiGLU |
| [6 · Resep training](modul6.md) | Presisi, learning rate, schedule, dan ukuran model mana yang terbaik untuk compute yang sama? | fp32, tf32, dan bf16 memberi loss sama setelah 300 step (4,3180; 4,3180; 4,3185), dengan speed 48.038; 65.823; 101.770 tok/s; `torch.compile` 152.590 dibanding 108.099 tok/s per step, setelah kompilasi 21,5 detik di step pertama; schedule WSD 2,8639 dibanding cosine 2,9034; dengan compute yang sama (sekitar 1,79 × 10¹⁵ FLOP), model d = 256 dengan 9,05 token per parameter 2,8183, model lab d = 384 2,9034, model d = 512 3,0585 |

**Cara membaca hasil:**

- Semua val loss di tabel ini dihitung dengan protokol yang sama: data, tokenizer, batch 32 × 256 token, dan evaluasi pada seluruh data validasi. Karena itu val loss antar modul bisa dibandingkan langsung. Speed dan peak memory hanya adil dibandingkan di dalam satu modul (satu sesi), karena kondisi laptop berubah antar sesi.
- Run patokan RoPE muncul berkali-kali dengan angka yang sama: `rope` di Modul 2B, `pre_ln` di Modul 4, `gelu` di Modul 5, dan `cosine_3000` di Modul 6, semuanya 2,9034. Keempatnya model yang sama yang di-train ulang di sesi masing-masing. Training di lab ini bisa diulang persis.
- Speed run patokan yang sama berbeda antar sesi: 105.562 tok/s di Modul 2B, 104.959 di Modul 4, 104.802 di Modul 5, dan 103.555 di Modul 6, selisih sekitar 2%.
- Perbaikan val loss terbesar di lab ini datang dari posisi (RoPE, −0,0898 terhadap learned), QK-norm (−0,0477), schedule WSD (−0,0395), MoE (−0,0763 terhadap GELU, dengan parameter total 1,6 kali), dan model lebih kecil dengan lebih banyak token di compute yang sama (−0,0851). Dua yang terakhir bukan perubahan arsitektur dense, jadi tidak ikut di resep modern. WSD adalah schedule training, jadi juga tidak ikut: kedua resep memakai cosine supaya hanya arsitekturnya yang berbeda.

## Langkah 2: Dua resep

Resep GPT-2 di lab ini mengikuti susunan GPT-2 (Radford dkk., 2019): learned position embedding, LayerNorm di depan setiap sub-block (pre-norm) ditambah satu LayerNorm terakhir, FFN dengan GELU dan hidden 4 kali lebar model, dan multi-head attention biasa (Literatur). Resep modern mengganti kelima komponen itu dengan pilihan yang dipakai model-model terbuka sesudahnya.

Kedua resep memakai protokol lab, jadi ada yang berbeda dari GPT-2 asli: lapisan linear dan normalisasi tanpa bias, context length 256 (GPT-2 asli 1.024), kamus 4.001 token (GPT-2 asli 50.257), serta 6 layer dengan lebar 384. Weight tying sama dengan GPT-2 asli.

### 2a. Komponen dan model publik yang memakainya

| Komponen | Resep GPT-2 | Resep modern | Dibahas di | Model publik (Literatur) |
|---|---|---|---|---|
| Posisi | learned position embedding | RoPE | [Modul 2A](modul2a.md), [2B](modul2b.md) | learned: GPT-2. RoPE: LLaMA, OLMo 2, Qwen3 |
| Normalisasi | LayerNorm, pre-norm | RMSNorm, pre-norm | [Modul 4](modul4.md) | LayerNorm pre-norm: GPT-2. RMSNorm pre-norm: LLaMA, Qwen3. OLMo 2 memakai RMSNorm, tetapi meletakkannya pada output attention dan FFN, bukan di depannya |
| FFN | GELU, hidden 4 × d | SwiGLU | [Modul 5](modul5.md) | GELU: GPT-2. SwiGLU: LLaMA (hidden 2/3 × 4d), OLMo 2, Qwen3 |
| Head k dan v | MHA | GQA | [Modul 3](modul3.md) | MHA: GPT-2, LLaMA versi pertama. GQA: Qwen3 |
| QK-norm | tidak | ya | [Modul 3](modul3.md) | tidak: GPT-2, LLaMA. ya: OLMo 2, Qwen3 |
| Bias di lapisan linear | GPT-2 asli memakai bias; di lab ini tidak | tidak | | LLaMA tanpa bias; Qwen3 menghapus bias q, k, v yang masih dipakai Qwen2 |

Model-model publik ini jauh lebih besar dari model lab dan berbeda di banyak hal lain (data, jumlah token training, context length). Tabel ini hanya membandingkan komponen arsitekturnya.

**Kenapa SwiGLU memakai hidden 1.024.** SwiGLU punya tiga matriks (gate, up, down), sedangkan FFN GELU punya dua (naik dan turun). Supaya jumlah parameternya sama (param-matched):

- GELU: 2 × 384 × 1.536 = 1.179.648 parameter per layer (Rumus);
- SwiGLU: 3 × 384 × 1.024 = 1.179.648 parameter per layer (Rumus).

### 2b. Jumlah parameter per bagian

**Eksperimen:** notebook membuat kedua model dengan seed 42, menjumlahkan parameter per bagian, lalu menjalankan satu batch tanpa mengubah weight untuk melihat loss awal. Embedding token dihitung sekali karena dipakai juga sebagai `lm_head` (weight tying).

??? example "Kode Langkah 2b: membuat kedua resep dan menghitung parameter per bagian"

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

**Hasil (Terukur):**

| Bagian | Resep GPT-2 | Resep modern | Selisih |
|---|---|---|---|
| embedding token (`wte` = `lm_head`) | 1.536.384 | 1.536.384 | 0 |
| posisi (`wpe`) | 98.304 | 0 | −98.304 |
| attention (`c_attn`, `c_proj`) | 3.538.944 | 2.359.296 | −1.179.648 |
| QK-norm | 0 | 768 | +768 |
| FFN | 7.077.888 | 7.077.888 | 0 |
| normalisasi | 4.992 | 4.992 | 0 |
| **total** | **12.256.512** | **10.979.328** | **−1.277.184** |

Loss awal: 8,334 untuk resep GPT-2 dan 8,354 untuk resep modern. Keduanya dekat dengan ln(4.001) = 8,294, loss model yang memberi peluang rata ke semua token (Rumus).

**Cara membaca hasil:**

- FFN kedua resep sama persis: 6 layer × 1.179.648 = 7.077.888 parameter (Rumus). Selisih val loss di Langkah 3 tidak bisa dijelaskan oleh FFN yang lebih besar.
- Resep modern 10,4% lebih kecil (1.277.184 / 12.256.512 = 0,104, Rumus). Selisihnya berasal dari tabel `wpe` (256 × 384 = 98.304) dan dari GQA. Dengan GQA, `c_attn` per layer turun dari 384 × 1.152 = 442.368 menjadi 384 × 640 = 245.760, selisih 196.608 per layer atau 1.179.648 untuk 6 layer (Rumus). QK-norm menambah 768 parameter. Hitungannya: −98.304 − 1.179.648 + 768 = −1.277.184.
- Parameter normalisasi sama karena `nn.LayerNorm(384, bias=False)` dan `nn.RMSNorm(384)` sama-sama hanya punya 384 gamma; 13 lapisan norm × 384 = 4.992 (Rumus).
- Loss awal resep GPT-2 (8,334) sama dengan loss awal di Modul 2A. Kedua loss awal sedikit di atas 8,294 karena weight acak tidak memberi peluang yang benar-benar rata.

### 2c. Cek: kelas model baru memberi angka yang sama dengan modul sebelumnya

Kalau kelas model di modul ini menghitung sesuatu sedikit berbeda dari modul asalnya, selisih di Langkah 3 bisa berasal dari perbedaan kode, bukan dari pilihan komponen. Karena itu notebook memuat empat checkpoint lama dan menghitung ulang val loss-nya.

??? example "Kode Langkah 2c: memuat empat checkpoint lama dan menghitung ulang val loss"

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

**Hasil (Terukur):**

| Checkpoint | Dibuat di | Komponen yang ikut diuji | val loss | bpb | Angka di modul asal |
|---|---|---|---|---|---|
| `ckpt/modul2_learned.pt` | Modul 2A | learned position (`wpe`) | 2,9932 | 1,3027 | 2,9932 |
| `ckpt/modul2_rope.pt` | Modul 2B | RoPE | 2,9034 | 1,2636 | 2,9034 |
| `ckpt/modul3_gqa2.pt` | Modul 3 | GQA-2 | 2,8961 | 1,2604 | 2,8961 |
| `ckpt/modul3_qknorm.pt` | Modul 3 | QK-norm | 2,8557 | 1,2428 | 2,8557 |

**Cara membaca hasil:** keempat angka sama persis sampai empat angka di belakang koma, jadi kelas baru menghitung learned position, RoPE, GQA, dan QK-norm dengan cara yang sama. RMSNorm dan SwiGLU tidak punya checkpoint lama yang bisa dipakai di sini; keduanya diperiksa lewat jumlah parameter di 2b dan lewat training di Langkah 3.

## Langkah 3: Training kedua resep

Kedua resep di-train dengan protokol yang sama dengan semua modul sebelumnya: 3.000 step, batch 32 chunk × 256 token = 8.192 token per step, jadi 3.000 × 8.192 = 24.576.000 token (Rumus); learning rate 1e-3 dengan warmup 200 step dan cosine sampai 1e-4; AdamW; seed 42; bf16. Satu-satunya yang berbeda adalah config model.

### 3a. Hasil training

**Eksperimen:** resep GPT-2 di-train lebih dulu, lalu resep modern, di sesi yang sama. Kedua checkpoint disimpan ke `ckpt/modul7_gpt2.pt` dan `ckpt/modul7_modern.pt`.

??? example "Kode Langkah 3a: training kedua resep"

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

??? example "Kode Langkah 3a: tabel perbandingan dan kurva loss"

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

**Hasil (Terukur):**

| Resep | Parameter | val loss | bpb | Speed training | Peak memory | Durasi |
|---|---|---|---|---|---|---|
| GPT-2 | 12.256.512 | 2,9932 | 1,3027 | 135.091 tok/s | 1.296 MB | 3,0 menit |
| modern | 10.979.328 | 2,8546 | 1,2423 | 98.037 tok/s | 1.605 MB | 4,2 menit |
| selisih (modern − GPT-2) | −1.277.184 | −0,1386 | −0,0604 | −37.054 tok/s (rasio 0,726) | +309 MB | |

![val loss akhir resep GPT-2 dan resep modern setelah 3.000 step](../assets/charts/modul7_val.svg)

Val loss selama training (20 batch, dari log training):

| Step | Resep GPT-2 | Resep modern | Selisih |
|---|---|---|---|
| 250 | 4,826 | 4,510 | −0,316 |
| 1.000 | 3,832 | 3,373 | −0,459 |
| 2.000 | 3,209 | 3,015 | −0,194 |
| 3.000 | 3,030 | 2,883 | −0,147 |

Kedua training berjalan tanpa loss spike. Setelah step 300, grad_norm berada di range 0,66–0,87 untuk resep GPT-2 dan 0,55–0,75 untuk resep modern.

**Cara membaca hasil:**

- **Resep GPT-2 memberi 2,9932, sama persis dengan model learned Modul 2A.** Config, seed, dan urutan batch-nya sama, jadi hasil ini memang diharapkan. Ini juga menunjukkan bahwa kode training di modul ini sama dengan Modul 2A.
- **Resep modern 0,1386 lebih baik**, hampir tujuh kali batas seri ±0,02, dengan 10,4% parameter lebih sedikit. Dalam bpb, 1,3027 menjadi 1,2423, turun 4,6% (0,0604 / 1,3027, Rumus).
- **Dibanding model RoPE Modul 2B (2,9034), resep modern hanya 0,0488 lebih baik.** Angka ini hampir sama dengan model QK-norm Modul 3 (2,8557), yang hanya berisi RoPE ditambah QK-norm. Jadi hampir seluruh selisih dengan resep GPT-2 bisa dijelaskan oleh RoPE dan QK-norm. Langkah 3c memeriksanya lebih teliti.
- **Selisih paling besar di awal training.** Di step 1.000 selisihnya 0,459, di step 3.000 tinggal 0,147. Resep modern belajar lebih cepat di awal, lalu resep GPT-2 sebagian mengejar.
- **Resep modern 27% lebih lambat per step** (rasio speed 0,726) dan peak memory-nya 309 MB lebih besar. Walaupun lebih lambat per step, resep modern mencapai val loss akhir resep GPT-2 lebih dulu: 3,015 di step 2.000 setelah 166 detik, sedangkan resep GPT-2 mencapai 3,030 di step 3.000 setelah 182 detik (Terukur, dari log training; waktu ini termasuk evaluasi tiap 250 step).
- Tambahan peak memory sebagian besar cocok dengan dua komponen yang pernah diukur di sesi yang sama dengan pembandingnya: QK-norm +148 MB (Modul 3) dan SwiGLU +128 MB (Modul 5), jumlahnya 276 MB dari 309 MB. Keduanya menyimpan activation tambahan untuk backward pass.
- Ini satu seed per resep. Selisih 0,1386 jauh di atas batas seri, jadi arahnya cukup jelas, tetapi besarnya bisa bergeser sekitar ±0,02 kalau diulang dengan seed lain (Perkiraan).

### 3b. Speed diukur bergantian

Speed di 3a diukur selama training, satu resep sesudah yang lain. GPU laptop menyesuaikan kecepatannya dengan suhu, jadi resep yang di-train kedua bisa sedikit dirugikan atau diuntungkan. Pengukuran yang lebih adil: kedua model diukur bergantian beberapa kali dengan batch yang sama.

**Eksperimen:** satu batch training tetap; tiga putaran, di setiap putaran waktu forward + backward (tanpa langkah optimizer) diukur untuk resep GPT-2 lalu resep modern, masing-masing median dari 20 ulangan.

??? example "Kode Langkah 3b: forward + backward kedua model secara bergantian"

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

**Hasil (Terukur):**

| Resep | Putaran 1 | Putaran 2 | Putaran 3 | Median | Speed forward + backward |
|---|---|---|---|---|---|
| GPT-2 | 62,11 ms | 60,26 ms | 59,16 ms | 60,26 ms | 135.954 tok/s |
| modern | 83,60 ms | 80,94 ms | 81,32 ms | 81,32 ms | 100.738 tok/s |

Waktu resep modern dibagi resep GPT-2: 1,350.

**Cara membaca hasil:**

- Ketiga putaran hanya berbeda sekitar 5%, dan urutan pengukuran tidak mengubah hasil. Selisih speed di 3a tidak disebabkan oleh resep modern yang di-train belakangan saat GPU lebih panas.
- Resep modern butuh 1,35 kali waktu resep GPT-2 untuk forward + backward. Kebalikannya, 1 / 1,350 = 0,741 (Rumus), dekat dengan rasio speed training di 3a (0,726). Langkah optimizer dan evaluasi tidak banyak mengubah perbandingan.
- **Dari mana perlambatan itu? (Perkiraan)** Setiap modul pernah mengukur speed komponennya. Kalau rasio-rasio itu dikalikan:

| Komponen | Rasio speed | Sumber |
|---|---|---|
| RoPE dibanding learned | 105.562 / 114.247 = 0,924 | Modul 2B (dua run di hari yang sama) |
| RMSNorm dibanding LayerNorm | 89.481 / 104.959 = 0,853 | Modul 4 (sesi yang sama) |
| SwiGLU dibanding GELU | 98.759 / 104.802 = 0,942 | Modul 5 (sesi yang sama) |
| GQA-2 dibanding MHA | 116.795 / 105.562 = 1,106 | Modul 3 dibanding Modul 2B (sesi berbeda) |
| QK-norm | sekitar 0,89 | Modul 3, run learning rate tinggi (sesi yang sama) |

0,924 × 0,853 × 0,942 × 1,106 × 0,89 = 0,73 (Rumus dari angka Terukur), dekat dengan 0,726 yang terukur. Dua rasio berasal dari sesi berbeda, jadi kecocokan ini hanya petunjuk. Yang bisa disimpulkan: perlambatan datang dari beberapa operasi kecil yang ditambahkan (RMSNorm yang dijalankan di residual stream fp32, dua RMSNorm untuk q dan k, rotasi RoPE, pemotongan dan perkalian di SwiGLU), dan GQA hanya menutup sebagian. Di training skala besar, operasi kecil seperti ini biasanya digabung menjadi fused kernel sehingga biayanya jauh lebih kecil (Perkiraan). [Modul 6](modul6.md) mengukur bahwa `torch.compile` mempercepat setiap step.

### 3c. Apakah perbaikan dari setiap modul menjumlah?

Setiap komponen resep modern pernah diuji sendiri di modulnya, dan setiap ablation memberi satu selisih val loss terhadap pembandingnya. Kalau efek komponen-komponen itu tidak saling memengaruhi, selisih resep modern terhadap resep GPT-2 seharusnya kira-kira sama dengan jumlah selisih-selisih itu.

Ada tiga alasan jumlahnya bisa berbeda:

1. **Interaksi.** Dua komponen bisa memperbaiki masalah yang sama. QK-norm dan RMSNorm sama-sama menjaga skala activation; kalau satu sudah dipasang, yang lain mungkin tidak menambah banyak (Perkiraan).
2. **Pembanding yang berbeda.** Selisih posisi diukur terhadap model learned, sedangkan selisih GQA dan QK-norm diukur terhadap model RoPE. Efek sebuah komponen pada model RoPE belum tentu sama dengan efeknya pada model learned.
3. **Noise seed.** Setiap selisih membawa ketidakpastian sekitar ±0,02. Kalau lima selisih dijumlahkan, ketidakpastian jumlahnya ikut bertambah.

**Eksperimen:** notebook mengambil val loss dari file CSV setiap modul, menghitung selisih setiap ablation, menjumlahkannya, lalu membandingkan jumlah itu dengan selisih yang terukur di 3a. Tidak ada training baru.

??? example "Kode Langkah 3c: selisih val loss setiap ablation dari file CSV"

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

**Hasil (Terukur):**

| Komponen | Modul | Pembanding | Dengan komponen | Selisih |
|---|---|---|---|---|
| posisi: learned menjadi RoPE | Modul 2B | 2,9932 | 2,9034 | −0,0898 |
| normalisasi: LayerNorm menjadi RMSNorm | Modul 4 | 2,9034 | 2,9006 | −0,0028 |
| FFN: GELU 4 × menjadi SwiGLU | Modul 5 | 2,9034 | 2,8832 | −0,0202 |
| attention: MHA menjadi GQA-2 | Modul 3 | 2,9034 | 2,8961 | −0,0073 |
| QK-norm | Modul 3 | 2,9034 | 2,8557 | −0,0477 |
| **jumlah kelima selisih** | | | | **−0,1678** |
| **terukur: resep modern − resep GPT-2 (3a)** | | | | **−0,1386** |
| terukur − jumlah | | | | +0,0292 |

**Cara membaca hasil:**

- **Perbaikannya tidak menjumlah penuh.** Gabungan kelima komponen memberi 83% dari jumlah perbaikan masing-masing (0,1386 / 0,1678 = 0,826, Rumus).
- **Posisi tetap memberi bagian terbesar.** Tanpa RoPE (−0,0898), empat komponen lainnya diharapkan memberi −0,0780 (Rumus: −0,0028 − 0,0202 − 0,0073 − 0,0477). Yang terukur, resep modern dibanding model RoPE Modul 2B, hanya −0,0488 (2,8546 − 2,9034). Angka ini hampir sama dengan QK-norm saja (−0,0477).
- **Komponen yang sudah seri di modulnya juga tidak terlihat saat digabung.** RMSNorm (−0,0028) dan GQA (−0,0073) di modulnya memang di bawah batas seri. SwiGLU (−0,0202) tepat di batas seri, dan perbaikannya tidak muncul lagi di gabungan.
- **Kenapa? Satu seed tidak cukup untuk memastikannya.** Selisih +0,029 kira-kira sebesar noise seed satu run. Dua penjelasan sama-sama mungkin (Perkiraan): interaksi (QK-norm, RMSNorm, dan SwiGLU sama-sama mengubah skala activation, sehingga setelah QK-norm dipasang sisanya tidak banyak menambah), atau noise (setiap angka membawa ketidakpastian sekitar ±0,02, dan jumlah lima selisih membawa ketidakpastian yang lebih besar). Untuk membedakan keduanya, kita perlu beberapa seed per run, atau ablation dari arah sebaliknya: mulai dari resep modern, lalu lepas satu komponen setiap kali.
- **Pelajaran praktisnya:** hasil ablation satu komponen adalah perkiraan atas. Komponen dengan efek besar (RoPE, QK-norm) tetap terlihat saat digabung; komponen dengan efek di sekitar batas noise bisa hilang. GQA tetap layak dipakai walaupun tidak memperbaiki val loss, karena keuntungannya ada di KV cache (Langkah 4).

## Langkah 4: KV cache

Saat generate, setiap token baru hanya perlu q miliknya sendiri, tetapi butuh k dan v semua token sebelumnya di setiap layer. KV cache menyimpan k dan v itu supaya tidak dihitung ulang ([Modul 3](modul3.md); teori lengkapnya di [Sistem](../teori/sistem.md)). Ukurannya per token:

$$\text{KV per token} = 2 \times n_\text{layer} \times n_\text{kv head} \times \text{head dim} \times 2 \text{ byte (bf16)}$$

Angka 2 pertama untuk k dan v. Resep GPT-2 punya 6 head kv, resep modern 2. Komponen lain (posisi, normalisasi, FFN, QK-norm) tidak mengubah ukuran KV cache.

### 4a. Ukuran KV cache dari rumus

**Contoh hitungan per layer (Rumus):** resep GPT-2: 2 × 6 × 64 × 2 byte = 1.536 byte per token per layer; resep modern: 2 × 2 × 64 × 2 byte = 512 byte. Dikali 6 layer: 9.216 byte = 9 KB dan 3.072 byte = 3 KB per token (1 KB = 1.024 byte).

<div class="viz" data-viz="gqa"></div>

??? example "Kode Langkah 4a: ukuran KV cache dari rumus"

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

**Hasil (Rumus):**

| Resep | `n_kv_head` | Byte per token per layer | Byte per token (6 layer) | T = 256 | T = 4.096 | T = 32.768 |
|---|---|---|---|---|---|---|
| GPT-2 | 6 | 1.536 | 9.216 | 2,25 MB | 36 MB | 288 MB |
| modern | 2 | 512 | 3.072 | 0,75 MB | 12 MB | 96 MB |

Contoh untuk resep GPT-2 di T = 32.768: 9.216 byte × 32.768 token = 301.989.888 byte = 288 MB (1 MB = 2²⁰ byte).

**Cara membaca hasil:**

- KV cache resep modern tepat 3 kali lebih kecil, karena 6 head q berbagi 2 head kv (6 / 2 = 3).
- Untuk model lab, angka ini kecil. Untuk model besar, selisihnya menentukan berapa pengguna atau berapa panjang teks yang muat di satu GPU. Di Modul 3, Qwen3-4B (36 layer, 8 head kv, head_dim 128) butuh 4,5 GB KV cache per pengguna di 32.768 token; seandainya memakai MHA dengan 32 head kv, 18 GB (Rumus).
- Kolom T = 4.096 dan T = 32.768 hanya hitungan seandainya. Model lab di-train dengan 256 token, dan resep GPT-2 sama sekali tidak bisa membaca token ke-257 karena `wpe` hanya punya 256 baris ([Modul 2B](modul2b.md)).

### 4b. Speed generate dengan dan tanpa KV cache

Tanpa KV cache, model menjalankan ulang seluruh teks untuk setiap token baru. Dengan KV cache, prompt diproses sekali (prefill), lalu setiap token baru melewati model sendirian (decode) memakai k dan v yang tersimpan. Untuk resep GPT-2, token baru di posisi p harus mendapat baris `wpe[p]`; untuk resep modern, q dan k token baru diputar RoPE dengan sudut posisi p.

<div class="viz" data-viz="kvcache"></div>

**Eksperimen:** generate greedy dalam fp32, prompt 16 token, lalu 240 token baru sampai total 256 token. Empat cara: tanpa dan dengan cache, masing-masing untuk satu sequence (B=1) dan 16 sequence sekaligus (B=16). Kedua resep diukur bergantian dalam tiga putaran, lalu diambil mediannya. Sebelum itu ada dua cek: logits prefill dengan cache harus sama dengan forward biasa, dan token hasil generate dengan dan tanpa cache harus sama persis.

??? example "Kode Langkah 4b: generate dengan dan tanpa KV cache, cek, dan pengukuran speed"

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

**Hasil (Terukur):**

| Resep | Selisih maks logits prefill | Token sama dengan dan tanpa cache? | KV cache terpakai, 16 sequence × 256 token, fp32 |
|---|---|---|---|
| GPT-2 | 0 | ya | 72,0 MB |
| modern | 0 | ya | 24,0 MB |

Speed generate (token baru per detik, median 3 putaran):

| Resep | Tanpa cache, B=1 | Pakai cache, B=1 | Tanpa cache, B=16 | Pakai cache, B=16 |
|---|---|---|---|---|
| GPT-2 | 467,6 | 451,3 | 1.092,2 | 6.131,2 |
| modern | 239,8 | 254,4 | 1.021,5 | 3.664,7 |
| cache / tanpa cache, GPT-2 | | 0,97 × | | 5,61 × |
| cache / tanpa cache, modern | | 1,06 × | | 3,59 × |

**Cara membaca hasil:**

- **Generate dengan cache benar untuk kedua resep.** Logits prefill sama persis dengan forward biasa, dan 240 token hasil greedy sama persis dengan dan tanpa cache. Baris `wpe` dan sudut RoPE dipilih di posisi yang benar.
- **Memori KV cache yang terukur cocok dengan rumus.** fp32 memakai 4 byte, dua kali bf16: 9.216 byte × 2 × 16 sequence × 256 token = 75.497.472 byte = 72 MB untuk resep GPT-2, dan sepertiganya, 24 MB, untuk resep modern (Rumus).
- **Di batch 1, KV cache tidak mempercepat apa pun di lab ini** (0,97 × dan 1,06 ×). Tanpa cache, setiap step memproses ulang sampai 256 token, tetapi waktunya sama dengan memproses 1 token, jadi GPU bukan yang membatasi. Model ini sangat kecil, sehingga waktu satu step habis untuk menjalankan puluhan operasi kecil satu per satu dari Python, masing-masing dengan biaya peluncuran yang tetap (Perkiraan, sesuai dengan data ini).
- **Di batch 16, KV cache mempercepat 5,61 × dan 3,59 ×.** Tanpa cache, setiap step memproses 16 × 256 token, pekerjaan yang sudah membebani GPU. Dengan cache, hanya 16 token baru yang diproses.
- **Modul 3 mengukur 3,0 × di batch 1** (96,3 menjadi 293,1 tok/s). Di sesi ini, generate tanpa cache sudah jauh lebih cepat (467,6 tok/s). Ada dua perbedaan yang kami ketahui: tabel RoPE di modul ini dihitung sekali, sedangkan di Modul 3 tabel baru dihitung untuk setiap panjang teks; dan kondisi laptop berbeda antar sesi. Penyebab pastinya tidak kami ukur.
- **Resep modern lebih lambat di keempat cara**, sekitar 0,56–0,60 kali resep GPT-2 saat memakai cache (254,4 / 451,3 dan 3.664,7 / 6.131,2, Rumus). Saat decode, setiap layer resep modern menjalankan lebih banyak operasi kecil (RMSNorm untuk q dan k, rotasi RoPE, SwiGLU). KV cache yang 3 kali lebih kecil tidak membantu di sini, karena KV cache model lab paling besar 72 MB. Keuntungan GQA baru terasa ketika KV cache yang membatasi jumlah sequence atau panjang teks yang muat di GPU (Perkiraan).
- Angka di batch 1 peka terhadap beban CPU laptop: antar putaran, speed resep modern tanpa cache berkisar 230,1–273,6 tok/s. Speed di batch 1 sebaiknya hanya dibandingkan dalam pengukuran yang sama.
- **Teks greedy mengulang frasa.** Resep modern menulis: "Pembangkit listrik tenaga uap adalah pembangkit yang digunakan untuk mengurangi biaya yang digunakan untuk mengurangi biaya ...". Greedy selalu memilih token yang sama untuk konteks yang sama, sehingga model kecil mudah masuk ke putaran seperti ini. Karena itu Langkah 5 memakai sampling.

## Langkah 5: Contoh teks

val loss mengukur seberapa baik model menebak token berikutnya, rata-rata di seluruh data validasi. Angka itu tidak memberi tahu apakah teks yang ditulis model benar. Cara paling sederhana untuk melihatnya adalah membaca teks yang dihasilkan.

**Eksperimen:** tiga prompt, "Indonesia adalah", "Pembangkit listrik tenaga uap", dan "Sejarah kota Jakarta", masing-masing di-generate dengan kedua resep: sampling, 80 token baru, temperature 0,8, top-k 50, seed 42. Seed sampling sama untuk kedua resep dan ketiga prompt, jadi perbedaan teks hanya berasal dari model. Keenam teks lengkap tersimpan di `results/modul7_teks.csv`.

??? example "Kode Langkah 5: contoh teks dari kedua resep"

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

!!! warning "Model ini mengarang fakta"
    Teks di bawah ini dikutip apa adanya dari output notebook. Nama, angka, tahun, dan hubungan sebab-akibat di dalamnya karangan model. Jangan dibaca sebagai informasi.

**Hasil (Terukur), dua potongan:**

| Resep | Prompt | Potongan teks |
|---|---|---|
| GPT-2 | "Indonesia adalah" | "Awalnya, pada tahun 2016, Rendral Banyang telah diumumkan bahwa Rendral merupakan ratus anggota DPRD Kabupaten Bangka Belitung." |
| modern | "Pembangkit listrik tenaga uap" | "Pembangkit listrik tenaga uap dari gas bumi (rute gas bumi) dan gas listrik tenaga yang tersebar di seluruh dunia selama Perang Dunia Kedua." |

**Cara membaca hasil:**

- **Bentuknya meyakinkan.** Hampir semua kata adalah kata bahasa Indonesia yang benar, kalimat punya pola subjek dan predikat, dan kedua model meniru struktur artikel Wikipedia: di teks lain muncul judul bagian seperti "Bibliografi", "Jenis", "Pranala luar", dan "Riwayat Jabatan" dengan tahun dalam kurung.
- **Isinya salah atau tidak bermakna.** "Rendral Banyang" adalah nama karangan, dan "ratus anggota" bukan jumlah yang masuk akal. Pembangkit listrik tenaga uap tidak ada hubungannya dengan Perang Dunia Kedua di kalimat itu. Teks resep modern untuk prompt yang sama juga mengulang frasa "gas listrik tenaga uap".
- **Kedua resep sama-sama tidak bisa dipercaya untuk fakta.** Dari tiga contoh, kita tidak bisa menyatakan resep mana yang menulis lebih baik. Selisih val loss 0,1386 adalah rata-rata dari 872.246 token validasi, dan selisih sebesar itu tidak terlihat dari beberapa paragraf.
- **Kenapa begini.** Model dengan 11–12 juta parameter yang melihat 24,6 juta token belajar pola permukaan: ejaan, tata bahasa, dan format. Model ini belum menyimpan fakta tentang dunia. Teks yang terdengar meyakinkan tetapi salah disebut hallucination, dan model besar juga bisa mengalaminya. Model sekecil ini juga belum bisa menjawab pertanyaan, karena belum pernah di-fine-tune dengan contoh instruksi dan jawaban (Langkah 6).

## Langkah 6: Batas lab ini dan langkah berikutnya

Semua eksperimen di lab ini memakai model kecil (sekitar 11–12 juta parameter), sekitar 24,6 juta token training, context length 256, dan satu seed per run. Dengan ukuran itu kita bisa menguji banyak pilihan arsitektur dan training di satu laptop dalam hitungan menit. Beberapa hal yang menentukan kualitas LLM sungguhan tidak diukur di sini. Tabel berikut memetakannya, supaya hasil lab tidak dibaca lebih jauh dari yang diukurnya.

| Topik | Yang dilakukan lab ini | Yang tidak dicakup | Bacaan untuk mulai |
|---|---|---|---|
| Skala model dan data | model 12,3 juta parameter, 24,6 juta token, sekitar 2 token per parameter (24.576.000 / 12.256.512 = 2,0, Rumus) | hubungan ukuran model, jumlah token, dan loss (scaling law). Hoffmann dkk. (2022) menemukan bahwa untuk compute tertentu, jumlah token yang optimal sekitar 20 token per parameter (Literatur). Untuk model lab, itu sekitar 245 juta token, 10 kali yang kita pakai (12.256.512 × 20 = 245.130.240, Rumus). LLaMA di-train dengan 1–1,4 triliun token dan Qwen3 dengan 36 triliun token (Literatur) | Kaplan dkk. (2020) dan Hoffmann dkk. (2022); Chip Huyen, *AI Engineering*, Bab 2 |
| Kualitas data | Wikipedia bahasa Indonesia apa adanya, termasuk ribuan artikel template yang hampir identik ([Modul 1](modul1.md) dan [Modul 2A](modul2a.md)) | filter kualitas, deduplication, mencampur sumber data, data kode dan matematika. Penedo dkk. (2024) menunjukkan bahwa cara memfilter dan menghapus duplikat data web memengaruhi kinerja model (Literatur) | FineWeb (Penedo dkk., 2024); Chip Huyen, *AI Engineering*, Bab 8 |
| SFT | tidak ada; model hanya melanjutkan teks, tidak bisa mengikuti instruksi | membuat dataset pasangan instruksi dan jawaban, format chat, fine-tune model yang sudah di-pretrain | Raschka, Bab 7; Alammar dan Grootendorst, Bab 12 |
| RLHF, preference tuning, GRPO | tidak ada | training dengan sinyal "jawaban mana yang lebih baik" (RLHF, DPO), atau dengan hadiah dari jawaban yang bisa diperiksa, misalnya soal matematika (GRPO) | InstructGPT (Ouyang dkk., 2022); DeepSeekMath (Shao dkk., 2024) |
| Evaluasi | val loss, bpb, dan membaca contoh teks | benchmark evaluasi (misalnya MMLU), evaluasi untuk tugas tertentu, evaluasi dengan model lain sebagai penilai | Chip Huyen, *AI Engineering*, Bab 3 dan 4; MMLU (Hendrycks dkk., 2020) |
| Ketidakpastian hasil | satu seed per run; selisih di bawah ±0,02 dianggap seri | beberapa seed per varian, interval kepercayaan | [Modul 0](modul0.md) |
| Training di banyak GPU | satu GPU laptop, model dan optimizer muat di 6 GB | membagi model dan data ke banyak GPU, menyimpan dan melanjutkan training panjang | Stas Bekman, *Machine Learning Engineering Open Book* |

**Yang tetap berlaku di skala besar** adalah cara kerjanya: ubah satu hal, samakan semua yang lain, ukur di sesi yang sama, catat ke CSV, dan bedakan angka terukur dari dugaan. Besar selisihnya belum tentu berlaku. Komponen yang seri di model 12 juta parameter bisa berbeda di model miliaran parameter, ke arah mana pun.

## Ringkasan

1. **Kelas model gabungan memberi angka yang sama dengan modul sebelumnya.** Empat checkpoint dari Modul 2A, 2B, dan 3 memberi val loss yang sama persis, dan resep GPT-2 yang di-train ulang memberi 2,9932, sama dengan Modul 2A.
2. **Resep modern lebih baik dengan parameter lebih sedikit.** val loss 2,8546 dibanding 2,9932 (−0,1386), bpb 1,2423 dibanding 1,3027, dengan 10.979.328 dibanding 12.256.512 parameter.
3. **Biayanya speed dan memori.** Speed training 98.037 dibanding 135.091 tok/s (0,726 kali); forward + backward 1,35 kali lebih lama saat diukur bergantian; peak memory +309 MB. Resep modern tetap mencapai val loss sekitar 3,03 lebih dulu (166 detik dibanding 182 detik).
4. **Perbaikan tidak menjumlah penuh.** Jumlah lima ablation −0,1678, gabungannya −0,1386 (83%). Hampir seluruhnya berasal dari RoPE dan QK-norm; penyebab sisanya tidak bisa dipastikan dengan satu seed.
5. **GQA memperkecil KV cache 3 kali.** 9 KB dan 3 KB per token, 288 MB dan 96 MB untuk 32.768 token (Rumus); terukur 72 MB dan 24 MB untuk 16 × 256 token dalam fp32.
6. **KV cache mempercepat generate hanya kalau GPU benar-benar terbebani.** Di batch 1 tidak (0,97 × dan 1,06 ×), di batch 16 ya (5,61 × dan 3,59 ×).
7. **Teksnya lancar tetapi faktanya karangan.** Kedua resep menulis bahasa Indonesia dengan format Wikipedia, dan keduanya mengarang nama, angka, dan peristiwa.

**Kalau membangun model sendiri**, hasil lab ini mendukung pilihan berikut. Semuanya dari model kecil dan satu seed, jadi perlu diuji ulang di ukuran yang dituju.

| Komponen | Pilihan | Alasan dari lab ini |
|---|---|---|
| Posisi | RoPE | perbaikan val loss terbesar (−0,0898, Modul 2B), dan tetap terlihat saat digabung |
| Stabilitas | QK-norm | −0,0477 dan tetap belajar di learning rate 30 kali normal (Modul 3); hampir seluruh sisa perbaikan resep modern |
| Normalisasi | pre-norm; LayerNorm atau RMSNorm sama baiknya | seri (Modul 4); post-LN macet di learning rate tinggi |
| FFN | SwiGLU atau GELU | −0,0202 di Modul 5, tidak terlihat saat digabung |
| Head kv | GQA | val loss tidak turun, KV cache 3 kali lebih kecil |
| Speed | fused kernel atau `torch.compile` | tanpa itu, operasi kecil resep modern membuatnya 27% lebih lambat |

### Seluruh lab dalam satu tabel

| Modul | Pertanyaan | Jawaban terukur |
|---|---|---|
| [0 · GPU dan alat ukur](modul0.md) | Bagaimana mengukur waktu, memori, dan pengaruh seed dengan benar? | waktu GPU harus diakhiri `torch.cuda.synchronize()` (0,785 ms tanpa, 27,201 ms dengan); bf16 sekitar 4 kali lebih cepat dari fp32 untuk matmul besar; seed saja bisa mengubah loss sampai 2,3 kali |
| [1 · Tokenizer](modul1.md) | Berapa token per kata, dan perlukah kamus sendiri? | BPE 4.000 token yang dibangun dari Wikipedia Indonesia: 2,22 token per kata, lebih hemat dari GPT-2 (2,69) dan Qwen3 (2,31) |
| [2A · GPT mini pertama](modul2a.md) | Bisakah GPT kecil di-train dari nol di laptop? | ya: 12,3 juta parameter, 3,6 menit, val loss 2,9932, bpb 1,3027 |
| [2B · Positional encoding](modul2b.md) | Cara memberi posisi mana yang terbaik? | posisi relatif lebih baik: RoPE 2,9034 dan ALiBi 2,8949 dibanding learned 2,9932; RoPE dipilih, dengan YaRN untuk teks yang lebih panjang |
| [3 · Attention](modul3.md) | Bagaimana attention lebih murah, dan mekanisme mana yang layak? | FlashAttention 17 kali lebih cepat di T = 2.048; GQA seri dengan MHA dengan KV cache 3 kali lebih kecil; hybrid window setara attention penuh; QK-norm 2,8557 dan stabil di learning rate tinggi |
| [4 · Normalisasi](modul4.md) | LayerNorm atau RMSNorm, dan di mana? | RMSNorm seri dengan LayerNorm (2,9006 dan 2,9034); pre-norm stabil di semua learning rate yang diuji, post-LN macet di learning rate tinggi |
| [5 · Feed-forward network](modul5.md) | GELU, ReLU, SwiGLU, atau MoE? | SwiGLU 2,8832 (di batas seri); MoE 2,8271 dengan parameter total 1,6 kali, tetapi 0,60 kali speed |
| [6 · Resep training](modul6.md) | Presisi, learning rate, schedule, dan ukuran model mana? | bf16 sama akuratnya dengan fp32 dan 2,1 kali lebih cepat; WSD 2,8639 dibanding cosine 2,9034; untuk compute yang sama, model lebih kecil dengan lebih banyak token lebih baik (2,8183 dibanding 2,9034) |
| 7 · Penutup (halaman ini) | Kalau semua komponen modern digabung, berapa hasilnya? | 2,8546 dibanding 2,9932 untuk resep GPT-2; 83% dari jumlah perbaikan masing-masing; 27% lebih lambat per step; KV cache 3 kali lebih kecil |

## Latihan

1. Resep modern punya 1.277.184 parameter lebih sedikit dari resep GPT-2. Uraikan dari mana saja selisih itu.
2. Hitung KV cache per token (bf16) untuk model 32 layer dengan head_dim 128, kalau memakai 32 head kv (MHA) dan kalau memakai 8 head kv (GQA). Berapa KV cache masing-masing untuk 8.192 token?
3. SwiGLU memberi −0,0202 di Modul 5, tetapi tidak terlihat di resep modern. Bolehkah kita menyimpulkan SwiGLU tidak berguna? Apa yang perlu dilakukan untuk menjawabnya?
4. Kenapa KV cache tidak mempercepat generate di batch 1, tetapi mempercepat 5,61 kali di batch 16 untuk resep GPT-2?
5. Hoffmann dkk. (2022) menyarankan sekitar 20 token per parameter. Berapa token dan berapa step (8.192 token per step) yang dibutuhkan resep modern?

<details>
<summary>Jawaban</summary>

1. Tabel `wpe`: 256 × 384 = 98.304. GQA: `c_attn` per layer turun dari 384 × 1.152 = 442.368 menjadi 384 × 640 = 245.760, selisih 196.608; untuk 6 layer 1.179.648. QK-norm menambah 6 × 2 × 64 = 768. Total: 98.304 + 1.179.648 − 768 = 1.277.184. FFN dan normalisasi sama jumlahnya.
2. MHA: 2 × 32 × 32 × 128 × 2 byte = 524.288 byte = 512 KB per token; untuk 8.192 token 524.288 × 8.192 = 4.294.967.296 byte = 4 GB. GQA dengan 8 head kv: 4 kali lebih kecil, 131.072 byte = 128 KB per token dan 1 GB untuk 8.192 token.
3. Belum boleh. Selisih −0,0202 tepat di batas noise seed, dan selisih gabungan (+0,029 dari jumlah) juga sebesar noise satu run. Cara menjawabnya: train resep modern dengan GELU 4 × sebagai pengganti SwiGLU, lalu bandingkan dengan resep modern lengkap, masing-masing dengan 2–3 seed.
4. Di batch 1, model sekecil ini tidak membebani GPU; waktu satu step ditentukan oleh peluncuran operasi-operasi kecil dari Python, dan jumlah operasinya sama dengan atau tanpa cache. Di batch 16 tanpa cache, setiap step memproses 16 × 256 token, pekerjaan yang cukup besar untuk membebani GPU; cache memangkasnya menjadi 16 token per step.
5. 10.979.328 × 20 = 219.586.560 token; 219.586.560 / 8.192 = 26.805 step, hampir 9 kali 3.000 step yang dipakai di lab ini.

</details>

## Bacaan lanjutan

Buku di bagian atas tabel menjelaskan topik modul ini dan langkah sesudah lab ini dengan bahasa yang mudah diikuti. Paper di bagian bawah adalah sumber asli komponen dan model yang dibahas.

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Bab 4, *Implementing a GPT model from scratch to generate text*; Bab 5, *Pretraining on unlabeled data*; Bab 7, *Fine-tuning to follow instructions* | Bab 4 dan 5 sejalan dengan Modul 2A; Bab 7 adalah langkah paling langsung sesudah lab ini: SFT pada model GPT buatan sendiri |
| Jay Alammar dan Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Bab 3, *Looking Inside Large Language Models*; Bab 12, *Fine-Tuning Generation Models* | Bab 3 merangkum komponen arsitektur yang dibahas di lab ini dengan gambar yang jelas; Bab 12 membahas SFT dan preference tuning |
| Daniel Jurafsky dan James H. Martin, *Speech and Language Processing*, edisi ke-3 (draft), gratis di [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/) | bab *Transformers* dan bab *Large Language Models* (nomor bab berubah antar versi draft) | buku teks yang runtut dan gratis; menjelaskan dasar teorinya dengan notasi yang rapi |
| Chip Huyen, *AI Engineering*, O'Reilly, 2025 | Bab 2, *Understanding Foundation Models*; Bab 3 dan 4 (evaluasi); Bab 7, *Finetuning*; Bab 8, *Dataset Engineering* | menjelaskan hal-hal yang tidak dicakup lab ini (data, fine-tune, evaluasi) dari sudut pandang orang yang membangun aplikasi dengan model |
| Stas Bekman, *Machine Learning Engineering Open Book*, gratis di [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | bagian training di banyak GPU, stabilitas training, dan inference | praktis, ditulis dari pengalaman men-train LLM besar |
| Alec Radford dkk., *Language Models are Unsupervised Multitask Learners*, OpenAI, 2019, [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) | bagian 2.3, *Model* | sumber asli resep GPT-2: LayerNorm dipindah ke input setiap sub-block, ditambah LayerNorm terakhir |
| Hugo Touvron dkk., *LLaMA: Open and Efficient Foundation Language Models*, 2023, [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) | bagian 2.2, *Architecture* | satu paragraf pendek yang merangkum tiga perubahan dari GPT: pre-normalization dengan RMSNorm, SwiGLU, dan RoPE |
| Team OLMo, *2 OLMo 2 Furious*, 2025, [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | bagian arsitektur dan stabilitas training | model terbuka yang menjelaskan alasan setiap pilihan arsitekturnya, termasuk QK-norm dan letak RMSNorm |
| Qwen Team, *Qwen3 Technical Report*, 2025, [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) | bagian arsitektur | contoh resep modern lengkap: GQA, SwiGLU, RoPE, RMSNorm pre-norm, dan QK-norm |
| Noam Shazeer, *GLU Variants Improve Transformer*, 2020, [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) | perbandingan varian GLU, termasuk SwiGLU | sumber asli SwiGLU dan cara menyamakan jumlah parameternya |
| Biao Zhang dan Rico Sennrich, *Root Mean Square Layer Normalization*, 2019, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) | definisi RMSNorm | sumber asli RMSNorm |
| Jordan Hoffmann dkk., *Training Compute-Optimal Large Language Models*, 2022, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | hasil utama tentang jumlah token per parameter | dasar angka "sekitar 20 token per parameter" di Langkah 6 |
| Jared Kaplan dkk., *Scaling Laws for Neural Language Models*, 2020, [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | grafik loss terhadap ukuran model, data, dan compute | paper awal scaling law |
| Guilherme Penedo dkk., *The FineWeb Datasets*, 2024, [arXiv:2406.17557](https://arxiv.org/abs/2406.17557) | bagian filter dan deduplication | contoh terbuka tentang pengaruh kualitas data |
| Long Ouyang dkk., *Training language models to follow instructions with human feedback*, 2022, [arXiv:2203.02155](https://arxiv.org/abs/2203.02155) | gambaran tiga tahap: SFT, reward model, reinforcement learning | sumber asli alur SFT lalu RLHF |
| Zhihong Shao dkk., *DeepSeekMath*, 2024, [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) | bagian GRPO | sumber asli GRPO |
| Dan Hendrycks dkk., *Measuring Massive Multitask Language Understanding*, 2020, [arXiv:2009.03300](https://arxiv.org/abs/2009.03300) | cara benchmark disusun dan dinilai | sumber asli MMLU, salah satu benchmark evaluasi yang paling sering dikutip |

## Unduh

- [Notebook Modul 7 (.ipynb)](../downloads/modul7.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 1](modul1.md) sampai [Modul 6](modul6.md) dulu. Notebook ini memakai file berikut:

| File | Isinya | Dibuat di |
|---|---|---|
| `tokenizer/bpe_idwiki_4000.json` | kamus tokenizer BPE, 4.000 token | Modul 1 |
| `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` | data training dan validasi dalam bentuk token | Modul 2A |
| `ckpt/modul2_learned.pt`, `ckpt/modul2_rope.pt` | model learned position dan model RoPE, 3.000 step | Modul 2A, Modul 2B |
| `ckpt/modul3_gqa2.pt`, `ckpt/modul3_qknorm.pt` | model GQA-2 dan model QK-norm, 3.000 step | Modul 3 |
| `results/modul*.csv` | hasil semua modul; dibaca di Langkah 1 dan 3 | Modul 0–6 |

- Paket: `torch` dengan CUDA (lab ini memakai 2.14.0, yang punya `nn.RMSNorm` dan argumen `enable_gqa`), `numpy`, `pandas`, `matplotlib`, `regex`.
- Waktu: sekitar 9 menit di RTX 4050 Laptop 6 GB (Terukur; jumlah waktu semua sel 526 detik). Training kedua resep 452 detik, pengukuran speed generate 41 detik, cek checkpoint 16 detik, pengukuran speed bergantian 10 detik; sel lain masing-masing di bawah 4 detik.
- Jalankan sel dari atas ke bawah. Banyak sel memakai variabel dan fungsi dari sel sebelumnya; kalau kernel di-restart, mulai lagi dari Langkah 0.
- Hasil dicatat ke `results/modul7.csv`, `results/modul7_kv.csv`, dan `results/modul7_teks.csv`; checkpoint ke `ckpt/modul7_gpt2.pt` dan `ckpt/modul7_modern.pt`.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
