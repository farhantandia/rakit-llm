# Modul 2B · Positional encoding

Di [Modul 2A](modul2a.md), kita merakit GPT mini 12,3 juta parameter dengan tabel posisi yang dipelajari (*learned*, seperti GPT-2) dan mencapai val loss 2,993. Namun tabel posisi tetap punya satu keterbatasan: model langsung gagal saat diberi teks yang lebih panjang dari panjang training-nya. Modul 2B memperbaiki keterbatasan tersebut dengan membandingkan tabel posisi lama melawan tiga metode modern (Sinusoidal, RoPE, dan ALiBi) pada arsitektur, data, dan konfigurasi training yang persis sama; yang berubah hanya `GPTConfig(pos=...)`.

**Positional encoding** adalah mekanisme untuk memberi tahu model urutan token. Informasi ini wajib ditambahkan karena attention menghitung relevansi antar token hanya dari isi vektornya, tanpa mengenal urutan. Ambil dua kalimat "anjing menggigit orang" dan "orang menggigit anjing". Keduanya berisi tiga token yang sama. Tanpa informasi posisi, attention memberi skor yang sama untuk pasangan "anjing" dan "menggigit" di kedua kalimat, sehingga model tidak tahu siapa menggigit siapa.

| Metode | Di mana posisi masuk | Dipelajari saat training? | Dipakai di (Literatur) |
|---|---|---|---|
| Learned (Modul 2A) | vektor posisi ditambahkan ke embedding token, sekali di input | ya, berupa tabel | GPT-2, BERT |
| Sinusoidal (Langkah 6) | vektor posisi ditambahkan ke embedding token, sekali di input | tidak, dihitung dari rumus sin dan cos | Transformer asli (Vaswani dkk., 2017) |
| RoPE (Langkah 7) | query dan key **diputar** sesuai posisinya, di setiap layer | tidak, dihitung dari rumus rotasi | Llama, Qwen, Mistral, DeepSeek, dan sebagian besar LLM baru |
| ALiBi (Langkah 8) | skor attention **dikurangi** sebanding dengan jarak, di setiap layer | tidak, slope-nya tetap | BLOOM, MPT |

```mermaid
flowchart LR
  E[embedding token] --> X["x"]
  P1[learned / sinusoidal<br/>ditambahkan ke x] -.-> X
  X --> Q[q, k, v]
  P2[RoPE<br/>memutar q dan k] -.-> Q
  Q --> S["skor = q·k / √d"]
  P3[ALiBi<br/>skor − slope × jarak] -.-> S
  S --> SM[softmax] --> O[output attention]
```

Learned dan sinusoidal disebut posisi **absolut**: setiap token diberi vektor sesuai nomor posisinya. RoPE dan ALiBi disebut posisi **relatif**: yang sampai ke skor attention hanya jarak antar token.

## Tujuan modul

Setelah modul ini selesai, kita bisa:

1. Menjelaskan kenapa attention tidak mengenal urutan, dan perbedaan posisi absolut dengan posisi relatif.
2. Menulis sendiri empat metode posisi (learned, sinusoidal, RoPE, ALiBi) dan memasangnya ke model yang sama tanpa mengubah kelas model.
3. Membuktikan dengan angka bahwa skor attention RoPE hanya bergantung pada jarak antar token.
4. Membandingkan keempat metode dari sisi val loss, bits per byte, speed, dan peak memory.
5. Mengukur apa yang terjadi kalau model yang di-train dengan context length 256 token dipakai untuk teks 512 dan 1.024 token (extrapolation).
6. Memperbaiki extrapolation RoPE dengan YaRN tanpa training ulang.
7. Membedakan model yang sekadar tidak rusak di teks panjang dari model yang benar-benar bisa mengambil informasi dari token yang jauh, memakai copy test.

## Kenapa ini penting

Training dengan context length panjang mahal: biaya attention tumbuh sebanding dengan kuadrat panjang teks (T²). Karena itu model biasanya di-train dengan teks yang lebih pendek dari teks yang nanti harus dibacanya, misalnya dokumen teknis puluhan halaman. Metode posisi menentukan apakah model masih bekerja saat teksnya lebih panjang dari panjang training. Model terbuka menangani hal ini dengan cara yang bisa kita uji ulang dalam skala kecil: Llama 3 memakai RoPE dengan base 500.000, dan Qwen3 memakai YaRN untuk memperpanjang context length dari sekitar 32 ribu ke sekitar 128 ribu token (Literatur). Modul ini menunjukkan bahwa keempat metode berperilaku sangat berbeda di luar panjang training, dan bahwa val loss saja bisa menyesatkan.

## Prasyarat

- **Hasil [Modul 2A](modul2a.md):** `tokenizer/bpe_idwiki_4000.json` (kamus 4.000 token ditambah 1 token akhir dokumen), `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json`, checkpoint `ckpt/modul2_learned.pt`, dan `results/modul2.csv`.
- **Pengetahuan:** isi Modul 2A, terutama embedding, attention dengan query, key, dan value, dan cara membaca val loss serta bits per byte. Sedikit trigonometri (sin, cos, sudut dalam radian) membantu di Langkah 6 dan 7; rumus yang dipakai dijelaskan saat muncul.
- **Untuk menjalankan notebook:** GPU NVIDIA dengan CUDA. Peak memory satu training di modul ini paling tinggi 1.491 MB (Terukur), jadi GPU 6 GB cukup. Paket dan waktu jalan ada di bagian Unduh.

Nomor langkah **melanjutkan Modul 2A**, yang berisi Langkah 1–5. Modul ini dimulai dari Langkah 6.

### Kode persiapan

Notebook dijalankan di kernel baru. Lima sel persiapan (S1–S5) menyalin semua alat dari Modul 2A, sehingga notebook bisa berdiri sendiri. Satu perubahan penting ada di S3: semua kode yang berhubungan dengan posisi dipindah ke dua fungsi, `absolute_position(model, T, device)` untuk vektor yang ditambahkan ke embedding token, dan `attention_core(attn, q, k, v)` untuk inti attention. Python mencari fungsi berdasarkan namanya saat fungsi itu dipanggil, jadi kalau Langkah 6, 7, atau 8 mendefinisikan ulang fungsi ini, model yang dibuat sesudahnya otomatis memakai versi baru tanpa mengubah kelas `GPT`.

Sel S5 memuat `ckpt/modul2_learned.pt` dan mengevaluasinya. Hasilnya val loss 2,9932 dan bpb 1,3027, sama persis dengan Modul 2A sampai empat desimal (Terukur). Artinya kode di notebook ini berperilaku identik dengan Modul 2A, dan semua perbandingan di modul ini adil.

Kode kelima sel persiapan:

??? example "Kode persiapan S1: alat ukur dari Modul 0"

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

??? example "Kode persiapan S2: tokenizer dan data"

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

??? example "Kode persiapan S3: model GPT dengan absolute_position dan attention_core"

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

??? example "Kode persiapan S4: training, evaluate, dan generate"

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

??? example "Kode persiapan S5: cek checkpoint learned"

    ```python
    # ═══ Setup 5: cek apakah checkpoint learned dari Modul 2A harus memberi angka yang sama ═══
    model_learned = load_ckpt("ckpt/modul2_learned.pt")
    vl, bpb = evaluate(model_learned)
    print(f"learned (dari ckpt): val_loss {vl:.4f} | bpb {bpb:.4f}   ← Modul 2A: 2.9932 | 1.3027")

    # ── Hasil yang sudah tercatat di results/modul2.csv ──
    print()
    print(pd.read_csv(LOG)[["nama", "pos", "steps", "val_loss", "bpb", "tok_per_s", "peak_mb", "menit"]])
    ```

## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 6 | Apakah posisi dari rumus sinusoidal sama baiknya dengan tabel yang dipelajari? | ya: sinusoidal 3,000, learned 2,993 |
| 7 | Bagaimana RoPE membuat skor attention hanya bergantung pada jarak? | skor sama (−4,9559) di posisi 5, 50, 200, dan 1.000; val loss 2,903 |
| 8 | Bagaimana ALiBi memberi penalti jarak langsung ke skor? | val loss 2,895, seri dengan RoPE |
| 9 | Apa yang terjadi di teks 512 dan 1.024 token? | sinusoidal (4,458) dan RoPE (3,926) rusak di T = 1.024; ALiBi stabil (2,790) |
| 10 | Bisakah RoPE diperbaiki tanpa training ulang? | ya, dengan YaRN: loss di posisi 256 ke atas turun dari 4,277 ke 2,844 |
| 11 | Apakah ALiBi benar-benar membaca token yang jauh? | tidak: di jarak 900 ALiBi gagal menyalin (2,955 dibanding 2,953 tanpa salinan); RoPE + YaRN masih bisa (2,651) |
| 12 | Metode mana yang dipilih, dan kenapa? | RoPE dengan strategi context length yang direncanakan |

!!! note "Label angka"
    Setiap angka diberi label asalnya: **Terukur** (keluar dari menjalankan notebook ini atau Modul 2A), **Rumus** (dihitung dari rumus), **Perkiraan** (taksiran kasar), dan **Literatur** (dari paper atau dokumentasi model). Penjelasan lengkapnya ada di [halaman utama](../index.md).

## Glosarium

Istilah teknis ditulis dalam bahasa Inggris karena dalam bentuk itulah istilah tersebut muncul di paper, kode, dan dokumentasi.

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| Token, posisi | Token adalah potongan teks hasil tokenizer. Posisi adalah nomor urut token di dalam chunk, dimulai dari 0. | token pertama di posisi 0 |
| Chunk, context length | Chunk adalah potongan teks sepanjang T token. Context length adalah jumlah token maksimum yang dibaca model sekaligus. | 256 token saat training |
| Panjang training, panjang test | Panjang chunk saat model di-train dan saat model di-test. Di Langkah 9 keduanya sengaja dibuat berbeda. | train 256, test 512 dan 1.024 |
| Embedding | Vektor angka yang mewakili sebuah token, diambil dari tabel `wte`. | satu token menjadi 384 angka |
| Positional encoding | Cara apa pun untuk memberi model informasi urutan token. | learned, sinusoidal, RoPE, ALiBi |
| Posisi absolut | Setiap token diberi vektor sesuai nomor posisinya; jarak harus disimpulkan sendiri oleh model. | learned, sinusoidal |
| Posisi relatif | Yang masuk ke perhitungan hanya jarak antar token. | RoPE, ALiBi |
| Learned positional embedding | Tabel posisi berisi satu vektor per posisi, yang nilainya diubah oleh training. | tabel `wpe` [256, 384], 98.304 angka |
| Sinusoidal | Vektor posisi yang dihitung dari rumus sin dan cos dengan frekuensi berbeda di setiap pasangan dimensi. | fungsi `sinusoidal()` |
| Frekuensi, periode | Frekuensi: berapa radian sudut bertambah setiap kali posisi naik satu. Periode: jumlah token sampai sudut menempuh satu putaran penuh (2π radian), yaitu 2π / frekuensi. | 1 rad/token, periode 6,3 token |
| Radian | Satuan sudut. Satu putaran penuh = 2π ≈ 6,283 radian. | |
| Base | Angka di rumus frekuensi sinusoidal dan RoPE yang menentukan seberapa lambat pasangan dimensi terakhir berputar. | 10.000 |
| Query, key, value (q, k, v) | Tiga vektor dari setiap token di attention. Skor q·k menentukan besar perhatian; v adalah isi yang diambil. | `[B, 6, T, 64]` |
| Head, head_dim | Attention dibagi menjadi beberapa head paralel; head_dim adalah ukuran vektor per head. | 6 head × 64 |
| Dot product, cosine similarity | Dot product adalah jumlah hasil kali elemen dua vektor. Cosine similarity adalah dot product setelah kedua vektor dinormalkan, dari −1 sampai 1. | kemiripan posisi 0 dan 1: 0,973 |
| RoPE (Rotary Position Embedding) | Metode posisi yang memutar q dan k sesuai posisinya, di setiap layer, sebelum skor dihitung. | Langkah 7 |
| Rotasi | Memutar vektor 2 dimensi sebesar suatu sudut. Panjang vektor tidak berubah, hanya arahnya. | `rotate2d()` |
| ALiBi (Attention with Linear Biases) | Metode posisi yang mengurangi skor attention sebesar slope × jarak. | Langkah 8 |
| Bias, slope | Bias adalah angka yang ditambahkan ke skor sebelum softmax. Slope adalah besar penalti per token jarak, berbeda per head dan tidak dipelajari. | slope 0,5 sampai 0,0039 |
| Softmax, attention weight | Softmax mengubah deret skor menjadi weight positif yang jumlahnya 1; hasilnya disebut attention weight. | |
| Causal mask | Aturan bahwa token hanya boleh melihat token di posisi yang sama atau sebelumnya; token masa depan diberi skor −inf. | `is_causal=True` |
| Flash attention | Cara menghitung attention yang cepat dan hemat memori di GPU, lewat `F.scaled_dot_product_attention`. | |
| Logits | Skor mentah model untuk setiap token di kamus, sebelum softmax. | `[B, T, 4001]` |
| Loss, val loss | Loss (cross-entropy) mengukur seberapa salah tebakan token berikutnya. Val loss dihitung di data validation. | 2,993 |
| Bits per byte (bpb) | Loss dalam satuan bit untuk setiap byte teks asli: val loss / ln 2 / byte per token. | 1,303 |
| Loss unigram | Loss model yang hanya tahu frekuensi setiap token, tanpa konteks. | 6,901 (Modul 2A) |
| Loss per posisi | Loss rata-rata di posisi ke-0, ke-1, dan seterusnya di dalam chunk. | Langkah 9 |
| Extrapolation | Memakai model pada teks yang lebih panjang dari panjang training. | train 256, test 1.024 |
| Interpolation | Posisi baru dipetakan ke range posisi yang sudah pernah dilihat saat training. | Position Interpolation, YaRN |
| YaRN | Teknik yang mengubah frekuensi RoPE supaya model bisa membaca teks lebih panjang, tanpa mengubah weight. | Langkah 10 |
| Faktor s, mscale | s adalah rasio panjang target terhadap panjang training. mscale adalah pengali cos dan sin di YaRN. | s = 4, mscale 1,1386 |
| Copy test | Test buatan: sepotong teks diulang setelah jarak D token. Model yang bisa melihat sejauh D menebak salinannya dengan loss rendah. | Langkah 11 |
| Sliding window | Membaca teks panjang dengan memotongnya per 256 token. Di notebook ini chunk-nya tidak tumpang tindih. | Langkah 9 |
| Checkpoint | File berisi semua weight model dan config-nya. | `ckpt/modul2_rope.pt` |
| Weight, parameter | Angka di dalam model yang diubah optimizer saat training. | 12.256.512 parameter |
| Gradient, `grad_norm` | Gradient adalah arah dan besar perubahan setiap weight; `grad_norm` adalah ukuran besar gradient keseluruhan. | 0,37 |
| Step | Satu kali update weight. | 3.000 step |
| Activation | Hasil antara di dalam model selama forward pass; disimpan untuk menghitung gradient. | |
| Peak memory, throughput | Peak memory adalah pemakaian memori GPU tertinggi. Throughput adalah jumlah token yang diproses per detik. | 1.491 MB; 134.002 tok/s |
| Standar deviasi (std), variance | Ukuran sebaran angka di sekitar rata-ratanya. Variance = std². | std sinusoidal 0,638 |
| LayerNorm | Operasi yang menormalkan setiap vektor token. | |
| Cache | Hasil hitungan yang disimpan supaya tidak dihitung ulang. | `_rope_cache` |
| Seed | Angka awal pembangkit bilangan acak; seed sama menghasilkan urutan acak yang sama. | seed 42 |
| Rounding | Pembulatan karena format angka hanya menyimpan sejumlah digit. | selisih 0,0001 di posisi 1.000 |

## Langkah 6: sinusoidal

**Konsep.** Model learned menyimpan satu vektor 384 angka untuk setiap posisi 0 sampai 255, dan nilainya dipelajari. Metode sinusoidal dari paper Transformer asli menggantinya dengan rumus tetap:

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

*pos* adalah nomor posisi, *d* = 384 adalah jumlah dimensi, dan *i* adalah nomor pasangan dimensi (0 sampai 191). Kolom genap berisi sin, kolom ganjil berisi cos dengan frekuensi yang sama. Setiap pasangan (sin, cos) bisa dibayangkan sebagai jarum jam dengan speed berbeda. Pasangan pertama berputar 1 radian per token, seperti jarum detik, sehingga membedakan posisi yang berdekatan. Pasangan terakhir berputar sangat lambat, sehingga membedakan posisi yang berjauhan. Tabel ini tidak punya parameter, jadi 98.304 angka tabel `wpe` hilang dari model.

### Tabel sinusoidal dan periodenya

**Eksperimen.** Fungsi `sinusoidal(T, d)` menghitung tabel `[256, 384]` sekaligus, lalu periode beberapa dimensi dicetak.

??? example "Kode Langkah 6: fungsi sinusoidal dan periodenya"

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

**Hasil (Terukur).**

| Posisi | dim0 | dim1 | dim2 | dim3 |
|---|---|---|---|---|
| 0 | +0,000 | +1,000 | +0,000 | +1,000 |
| 1 | +0,841 | +0,540 | +0,815 | +0,579 |
| 2 | +0,909 | −0,416 | +0,944 | −0,329 |

| Dimensi | 0 | 60 | 120 | 200 | 382 |
|---|---|---|---|---|---|
| Periode | 6,3 token | 26,5 token | 111,7 token | 761,2 token | 59.888,9 token |

**Cara membaca hasil:**

- Posisi 0 selalu (0, 1, 0, 1, ...) karena sin 0 = 0 dan cos 0 = 1. Posisi 1 di dim0 adalah sin(1) = 0,841.
- Di dim2, frekuensinya 1 / 10000^(2/384) = 0,953 radian per token, jadi nilainya sin(0,953) = 0,815 (Rumus). Pasangan kedua berputar sedikit lebih lambat.
- Periode dim0 adalah 2π / 1 = 6,3 token, sedangkan dim382 hampir 60.000 token. Dimensi di sekitar 250 ke atas hampir tidak berubah sepanjang 256 posisi, karena periodenya jauh lebih panjang dari 256.

### Tiga sifat sinusoidal

**Konsep.** Ada tiga sifat yang membuat rumus ini cocok untuk posisi: setiap posisi unik; makin jauh dua posisi, makin tidak mirip; dan dot product dua vektor posisi hanya bergantung pada jaraknya. Sifat terakhir berasal dari identitas trigonometri untuk satu pasangan dengan frekuensi $\omega$:

$$\sin(\omega p)\sin(\omega(p+k)) + \cos(\omega p)\cos(\omega(p+k)) = \cos(\omega k)$$

Hasilnya hanya bergantung pada jarak $k$, bukan pada letak $p$.

**Eksperimen.** Jarak Euclid antar semua pasangan posisi dihitung, lalu `pe[p] · pe[p+5]` untuk beberapa *p* pada tabel 2.000 posisi, dan cosine similarity posisi 0 dengan posisi *k*.

??? example "Kode Langkah 6: tiga sifat sinusoidal"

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

**Hasil (Terukur).** Jarak terkecil antara dua posisi berbeda 3,235, jadi tidak ada posisi yang kembar. `pe[p] · pe[p+5]` = 142,116 untuk p = 0, 50, 200, dan 1.000.

| k | 0 | 1 | 2 | 5 | 10 | 50 | 100 | 500 |
|---|---|---|---|---|---|---|---|---|
| Cosine similarity posisi 0 dan posisi k | 1,000 | 0,973 | 0,904 | 0,740 | 0,678 | 0,512 | 0,439 | 0,277 |

**Cara membaca hasil:** angka 142,116 yang sama di keempat letak membuktikan bahwa dot product hanya bergantung pada jarak. Posisi 1.000 bisa dihitung, padahal model nanti hanya di-train sampai posisi 255. Kemiripan turun perlahan dan masih 0,277 di jarak 500, karena dimensi-dimensi lambat hampir konstan dan membuat semua posisi tetap agak mirip.

### Memasang sinusoidal dengan skala yang benar

**Konsep.** Vektor posisi ditambahkan ke embedding token, jadi keduanya harus punya besar yang sebanding. Embedding token diinisialisasi dengan std 0,02 (cara GPT-2), sedangkan sinusoidal bernilai −1 sampai 1. Kalau std posisi sekitar 32 kali std token, variance-nya 32² ≈ 1.024 kali lebih besar, sehingga sekitar 1.024 / 1.025 = 99,9% isi vektor input adalah posisi (Rumus). Solusinya: kalikan sinusoidal dengan `SKALA_SIN` = 0,02 / std sinusoidal. Paper Transformer asli menyelesaikan masalah yang sama dengan mengalikan embedding token dengan √d.

**Eksperimen.** `absolute_position()` didefinisikan ulang dengan cabang `"sinusoidal"`: tabel dari cache dikalikan `SKALA_SIN`. Model sinusoidal dibuat, lalu jumlah parameter dan loss awal dicetak.

??? example "Kode Langkah 6: SKALA_SIN dan cabang sinusoidal di absolute_position"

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

**Hasil (Terukur).**

| Ukuran | Nilai |
|---|---|
| std sinusoidal | 0,638 |
| `SKALA_SIN` | 0,0314 |
| parameter learned | 12.256.512 |
| parameter sinusoidal | 12.158.208 (berkurang 98.304, yaitu tabel `wpe`) |
| loss awal sinusoidal | 8,364 |

**Cara membaca hasil:** std posisi 0,638 sekitar 32 kali std token (0,638 / 0,02 = 31,9; Rumus). Loss awal 8,364 dekat dengan ln 4.001 = 8,294, loss model yang menebak semua token dengan peluang sama. Std terukur lebih kecil dari std gelombang sin murni (0,707), karena dimensi-dimensi lambat hampir konstan sepanjang 256 posisi.

### Eksperimen: seberapa penting skala itu

**Eksperimen.** Dua model sinusoidal di-train masing-masing 600 step: satu dengan rumus asli (×1), satu dengan `SKALA_SIN` (×0,031). Val loss diukur setiap 100 step dari 20 batch validation. Hasilnya tidak dicatat ke CSV.

??? example "Kode Langkah 6: eksperimen skala 600 step"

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

**Hasil (Terukur).**

| Step | ×1 (rumus asli) | ×0,031 |
|---|---|---|
| 100 | 6,910 | 5,841 |
| 300 | 6,912 | 4,596 |
| 500 | 6,906 | 4,245 |
| 599 | 6,901 | 4,139 |
| seluruh data validation, akhir | 6,918 (bpb 3,011) | 4,054 (bpb 1,764) |

**Cara membaca hasil:**

- Rumus asli macet di 6,9, sama dengan loss unigram (6,901). Model ×1 hanya belajar frekuensi kata dan tidak memakai konteks, karena informasi token di input tenggelam oleh posisi.
- `grad_norm` model ×1 sekitar 0,26–0,37, sedangkan model ×0,031 sekitar 0,83–1,17 (Terukur). Gradient kecil adalah tanda sinyal ke embedding token sangat lemah.

!!! warning "Jebakan umum: skala"
    Memakai rumus dari paper belum cukup. Skala sinusoidal harus cocok dengan bagian lain model, di sini inisialisasi embedding 0,02. Kesalahan seperti ini tidak menimbulkan error; satu-satunya tanda adalah curve loss yang macet di level unigram.

### Training penuh dan perbandingan dengan learned

**Eksperimen.** `train_model()` yang sama persis dengan Modul 2A (3.000 step, seed 42) dijalankan dengan `pos="sinusoidal"`. Checkpoint disimpan ke `ckpt/modul2_sinusoidal.pt`. Lalu kemiripan antar posisi di tabel `wpe` hasil training (model learned) dibandingkan dengan rumus sinusoidal.

??? example "Kode Langkah 6: training penuh sinusoidal"

    ```python
    # ── Training penuh: sinusoidal (skala benar), setting SAMA PERSIS dengan learned ──
    model_sin, riwayat_sin, hasil_sin = train_model(GPTConfig(pos="sinusoidal"), nama="sinusoidal")
    log_result(hasil_sin)
    os.makedirs("ckpt", exist_ok=True)
    torch.save({"cfg": model_sin.cfg.__dict__, "state": model_sin.state_dict()}, "ckpt/modul2_sinusoidal.pt")
    print("tersimpan: ckpt/modul2_sinusoidal.pt")
    ```

??? example "Kode Langkah 6: tabel hasil, generate, dan kemiripan tabel wpe"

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

**Hasil (Terukur).**

| | learned | sinusoidal |
|---|---|---|
| val loss | 2,9932 | 3,0000 |
| bpb | 1,3027 | 1,3056 |
| val loss di step 1.000 (20 batch) | 3,832 | 3,724 |
| throughput | 114.247 tok/s | 134.002 tok/s |
| peak memory | 1.313 MB | 1.286 MB |
| waktu | 3,6 menit | 3,1 menit |

| Kemiripan posisi 10 dengan posisi | 11 | 15 | 30 | 110 |
|---|---|---|---|---|
| learned (tabel hasil training) | +0,222 | +0,179 | +0,107 | −0,042 |
| sinusoidal | +0,973 | +0,740 | +0,615 | +0,439 |

**Cara membaca hasil:**

- Kualitasnya setara. Selisih val loss 3,0000 − 2,9932 = 0,007, jauh di bawah ambang seri sekitar 0,02 untuk satu seed. Untuk context length 256, posisi tidak perlu dipelajari: rumus tetap sama baiknya, dengan 98.304 parameter lebih sedikit.
- Tabel learned sama sekali tidak mirip gelombang: posisi bertetangga hanya mirip 0,22. Model tidak butuh vektor posisi yang halus; yang dibutuhkan hanya posisi yang bisa dibedakan, dan weight query dan key belajar sendiri cara memakainya.
- Speed tidak bisa dibandingkan dari tabel ini. Learned di-train di kernel Modul 2A yang memuat banyak tensor lain, sinusoidal di kernel baru. Perbandingan speed yang adil diukur berdampingan di Langkah 8.
- Keduanya di-test di 256 token. Sinusoidal bisa menghitung posisi 1.000, tetapi model tidak pernah melihat vektor itu saat training. Langkah 9 menguji apakah model tetap bekerja di 512 dan 1.024 token.

## Langkah 7: RoPE (Rotary Position Embedding)

**Konsep.** Di learned dan sinusoidal, vektor posisi *p* ditambahkan ke vektor token *x* sekali di awal. Skor attention antara token di posisi *m* dan *n* lalu berisi campuran isi dan posisi:

$$(x_m + p_m)W_q \cdot (x_n + p_n)W_k = x_m W_q \cdot x_n W_k + x_m W_q \cdot p_n W_k + p_m W_q \cdot x_n W_k + p_m W_q \cdot p_n W_k$$

Suku-suku itu bergantung pada posisi absolut *m* dan *n*, bukan hanya jaraknya, dan model harus belajar sendiri memisahkannya. Informasi posisi juga hanya masuk di layer pertama.

RoPE (Su dkk., 2021) tidak menambahkan apa pun ke `x`. Di setiap layer, tepat sebelum skor dihitung, q milik token di posisi *m* diputar sebesar *m* × θ dan k milik token di posisi *n* diputar sebesar *n* × θ. Dot product dua vektor yang diputar hanya bergantung pada selisih sudutnya:

$$\text{skor}(m, n) = (R_{m\theta}\, q) \cdot (R_{n\theta}\, k) = q \cdot R_{(n-m)\theta}\, k$$

$R$ dengan sudut tertentu berarti "putar sebesar sudut itu". Contoh angka (Rumus): dengan θ = 0,3 radian per posisi, q di posisi 5 diputar 1,5 radian dan k di posisi 3 diputar 0,9 radian, jadi sudut di antara keduanya berubah 0,6 radian. Kalau keduanya digeser ke posisi 100 dan 98, keduanya berputar jauh lebih banyak, tetapi selisihnya tetap 0,6 radian, dan dot product-nya sama.

<div class="viz" data-viz="rope"></div>

### Rotasi 2 dimensi

**Eksperimen.** Fungsi `rotate2d(v, a)` memutar vektor (v0, v1) menjadi (v0·cos *a* − v1·sin *a*, v0·sin *a* + v1·cos *a*). Dengan q = (1, 2) dan k = (3, 1), skor q·k dihitung setelah q diputar sesuai posisi *m* dan k sesuai posisi *n*.

??? example "Kode Langkah 7: rotasi 2 dimensi"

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

**Hasil (Terukur).** Panjang q tetap 2,2361 (= √5) setelah diputar 1,234 radian. Skor tanpa posisi adalah 1 × 3 + 2 × 1 = 5.

| Posisi q | Posisi k | Jarak | Skor |
|---|---|---|---|
| 5 | 3 | 2 | +1,3035 |
| 10 | 8 | 2 | +1,3035 |
| 100 | 98 | 2 | +1,3035 |
| 7 | 3 | 4 | −2,8484 |

**Cara membaca hasil:** panjang vektor tidak berubah, jadi informasi isi di q dan k tetap utuh. Jarak 2 memberi skor yang sama di posisi 5, 10, maupun 100; jarak 4 memberi skor lain. Skor membawa informasi jarak, dan hanya jarak.

### RoPE untuk 64 dimensi

**Konsep.** Setiap head punya q dan k berukuran 64. RoPE membaginya menjadi 32 pasangan, dan setiap pasangan diputar dengan speed berbeda, seperti jarum jam sinusoidal. Frekuensi pasangan *i* adalah 1 / 10000^(2i/64). Kode ini memasangkan angka ke-*i* dengan angka ke-(*i* + 32), seperti implementasi Llama di Hugging Face; paper asli memasangkan angka yang bertetangga. Keduanya setara karena urutan dimensi hanya konvensi. Perhitungan dikerjakan dalam float32, karena sudut untuk posisi besar butuh presisi yang lebih baik dari bf16.

**Eksperimen.** `rope_cos_sin()` menghitung tabel cos dan sin per posisi dan pasangan, `apply_rope()` memutar q atau k, lalu tiga cek dijalankan pada tensor acak 8 posisi × 64 dimensi: panjang vektor tidak berubah, posisi 0 tidak berubah, dan posisi 1 berubah.

??? example "Kode Langkah 7: rope_cos_sin dan apply_rope"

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

**Hasil (Terukur).** Ketiga cek bernilai `True`.

| Pasangan | Frekuensi | Periode |
|---|---|---|
| 0 | 1,00000 rad/token | 6 token |
| 8 | 0,10000 rad/token | 63 token |
| 16 | 0,01000 rad/token | 628 token |
| 31 | 0,00013 rad/token | 47.117 token |

**Cara membaca hasil:** pasangan cepat membedakan token 1 atau 2 posisi sebelumnya; pasangan lambat membedakan 100 atau 1.000 posisi sebelumnya. Model besar memakai base yang lebih besar dari 10.000, misalnya Llama 3 memakai 500.000 dan Qwen3 memakai 1.000.000 (Literatur), sehingga pasangan paling lambat berputar jauh lebih pelan dan konteks ratusan ribu token tetap bisa dibedakan.

### Bukti numerik di 64 dimensi

**Eksperimen.** Satu q dan satu k acak berukuran 64 ditempatkan di posisi *m* dan *n*. Untuk jarak yang sama (2) di letak berbeda, skor RoPE dibandingkan dengan skor cara ditambahkan, (q + pe[m]) · (k + pe[n]), memakai tabel sinusoidal.

??? example "Kode Langkah 7: bukti numerik di 64 dimensi"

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

**Hasil (Terukur).**

| (*m*, *n*) | Skor RoPE | Skor ditambahkan |
|---|---|---|
| (5, 3) | −4,9559 | +29,5415 |
| (50, 48) | −4,9559 | +40,1898 |
| (200, 198) | −4,9559 | +31,5535 |
| (1.000, 998) | −4,9560 | +29,5313 |

**Cara membaca hasil:** skor RoPE −4,9559 di semua letak; di posisi 1.000 berbeda 0,0001 karena rounding sudut besar dalam float32. Skor cara ditambahkan berubah dari 29,5 sampai 40,2 walaupun jaraknya sama, karena suku campuran isi dan posisi bergantung pada *m* dan *n* masing-masing. Informasi posisi yang masuk ke skor RoPE murni relatif.

### Memasang RoPE dan eksperimen geser

**Konsep.** Hanya q dan k yang diputar, v tidak: posisi seharusnya memengaruhi siapa yang diperhatikan, bukan isi yang dibawa. Rotasi dilakukan di setiap layer, dan attention tetap memakai `F.scaled_dot_product_attention` dengan `is_causal=True`, jadi kernel flash attention tetap bisa dipakai. Kalau skor hanya bergantung pada jarak, menggeser nomor semua posisi (0–255 menjadi 100–355) tanpa mengubah token seharusnya tidak mengubah output.

**Eksperimen.** `attention_core()` didefinisikan ulang dengan cabang `"rope"`. Model RoPE yang sama dijalankan pada batch yang sama dua kali, dengan posisi pertama 0 dan 100, lalu selisih terbesar logits kedua run dibandingkan dengan std logits.

??? example "Kode Langkah 7: cabang rope di attention_core dan eksperimen geser"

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

**Hasil (Terukur).**

| Ukuran | Nilai |
|---|---|
| parameter RoPE | 12.158.208 |
| loss awal | 8,376 |
| selisih terbesar logits, posisi mulai 0 dan 100 | 2,9 × 10⁻⁶ |
| std logits | 0,39 |

**Cara membaca hasil:** selisih 2,9 × 10⁻⁶ sekitar 134.000 kali lebih kecil dari skala logits (0,39 / 0,0000029; Rumus), jadi hanya rounding float32. Menggeser semua posisi tidak mengubah output. RoPE tidak menambah parameter: yang diputar adalah q dan k, yaitu activation, bukan weight. Sinusoidal, RoPE, dan ALiBi sama-sama 12.158.208 parameter; learned 12.256.512.

### Training penuh: RoPE

**Eksperimen.** `train_model()` yang sama persis (3.000 step, seed 42) dengan `pos="rope"`. Checkpoint disimpan ke `ckpt/modul2_rope.pt`.

??? example "Kode Langkah 7: training penuh RoPE"

    ```python
    # ── Training penuh: RoPE, setting SAMA PERSIS dengan learned dan sinusoidal ──
    model_rope, riwayat_rope, hasil_rope = train_model(GPTConfig(pos="rope"), nama="rope")
    log_result(hasil_rope)
    torch.save({"cfg": model_rope.cfg.__dict__, "state": model_rope.state_dict()}, "ckpt/modul2_rope.pt")
    print("tersimpan: ckpt/modul2_rope.pt")
    ```

??? example "Kode Langkah 7: tabel hasil, val loss curve, dan generate"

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

**Hasil (Terukur).**

| Ukuran | RoPE | Sinusoidal | Learned |
|---|---|---|---|
| val loss di step 1.000 (20 batch) | 3,587 | 3,724 | 3,832 |
| val loss di step 2.000 (20 batch) | 3,096 | 3,215 | |
| val loss seluruh data validation | 2,903 | 3,000 | 2,993 |
| bpb | 1,264 | 1,306 | 1,303 |
| throughput | 105.562 tok/s | 134.002 tok/s | 114.247 tok/s |
| peak memory | 1.491 MB | 1.286 MB | 1.313 MB |
| waktu | 3,9 menit | 3,1 menit | 3,6 menit |

**Cara membaca hasil:**

- val loss RoPE 0,090 lebih baik dari learned dan 0,097 lebih baik dari sinusoidal, sekitar 13 kali selisih learned dan sinusoidal (0,090 / 0,007; Rumus).
- RoPE sudah lebih baik sejak awal: 3,587 di step 1.000, dibanding 3,832 untuk learned. Informasi jarak sudah ada langsung di skor, jadi model tidak perlu menemukannya sendiri.
- Peak memory RoPE 1.491 − 1.286 = 205 MB lebih tinggi dari sinusoidal. Rotasi float32 di setiap layer menyimpan hasil antara untuk backward pass. Biaya ini diukur berdampingan di Langkah 8.

## Langkah 8: ALiBi (Attention with Linear Biases)

**Konsep.** ALiBi (Press, Smith, dan Lewis, 2021) tidak memakai vektor posisi dan tidak memakai rotasi. Skor attention langsung dikurangi sebanding dengan jarak:

$$\text{skor}(i, j) = \frac{q_i \cdot k_j}{\sqrt{64}} - m_h \times (i - j)$$

*i* adalah token yang menghitung attention, *j* adalah token yang dilihat, dan *i* − *j* adalah jaraknya. $m_h$ adalah **slope** untuk head *h*: tetap, tidak dipelajari, dan berbeda untuk setiap head. Pembagi √64 bukan bagian ALiBi; pembagi √head_dim dipakai semua metode attention ([Modul 2A](modul2a.md)). Makin jauh sebuah token, makin besar penalti skornya. Head dengan slope besar hanya memperhatikan beberapa token terakhir; head dengan slope kecil masih bisa melihat jauh. Kecenderungan memperhatikan token dekat sudah ada sejak awal, sedangkan di sinusoidal dan RoPE kecenderungan itu harus dipelajari.

### Slope per head

**Konsep.** Untuk jumlah head yang merupakan pangkat 2, paper ALiBi memakai deret geometri $m_h = 2^{-8h/n}$ untuk *h* = 1 sampai *n*; untuk 8 head itu 1/2, 1/4, sampai 1/256. Model kita punya 6 head, bukan pangkat 2, jadi implementasi resmi ALiBi mengambil 4 slope dari deret 4 head lalu menambahkan 2 slope berselang-seling dari deret 8 head.

**Eksperimen.** `alibi_slopes(6)` menghitung slope, lalu penalti di jarak 10, 100, dan 255 dicetak, beserta jarak di mana penalti mencapai 1 (yaitu 1 / slope). Penalti 1 berarti attention weight dikalikan e⁻¹ ≈ 0,37 dibanding token di jarak 0 dengan skor isi yang sama.

??? example "Kode Langkah 8: slope per head"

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

**Hasil (Terukur).**

| Head | Slope | Penalti di jarak 10 | Jarak 100 | Jarak 255 | Penalti 1 di jarak |
|---|---|---|---|---|---|
| 0 | 0,25000 | 2,50 | 25,00 | 63,75 | 4 token |
| 1 | 0,06250 | 0,62 | 6,25 | 15,94 | 16 token |
| 2 | 0,01562 | 0,16 | 1,56 | 3,98 | 64 token |
| 3 | 0,00391 | 0,04 | 0,39 | 1,00 | 256 token |
| 4 | 0,50000 | 5,00 | 50,00 | 127,50 | 2 token |
| 5 | 0,12500 | 1,25 | 12,50 | 31,88 | 8 token |

**Cara membaca hasil:** head 4 (slope 0,5) memberi penalti 5 untuk token 10 posisi sebelumnya, sehingga weight-nya dikalikan e⁻⁵ ≈ 0,007 (Rumus); head ini praktis hanya melihat beberapa token terakhir. Head 3 (slope 0,0039) hanya memberi penalti 1 di jarak 255, jadi hampir tidak memedulikan jarak di dalam 256 token.

### Matriks bias

**Konsep.** Bias untuk semua pasangan (*i*, *j*) disimpan sebagai tensor `[1, 6, T, T]`: −slope × (*i* − *j*) kalau *j* ≤ *i*, dan −inf untuk token masa depan. Causal mask disatukan ke dalam bias, sehingga `is_causal=True` tidak dipakai lagi. Ukurannya kecil: 1 × 6 × 256 × 256 × 2 byte = 786.432 byte ≈ 0,75 MB (Rumus), dipakai bersama oleh 6 layer.

**Eksperimen.** `alibi_bias()` membuat tensor bias dan mencetak 6 token pertama untuk head paling curam dan head paling landai.

??? example "Kode Langkah 8: matriks bias ALiBi"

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

**Hasil (Terukur).** Head 4 (slope 0,5):

```text
     0    1    2    3    4    5
0 -0.0 -inf -inf -inf -inf -inf
1 -0.5 -0.0 -inf -inf -inf -inf
2 -1.0 -0.5 -0.0 -inf -inf -inf
3 -1.5 -1.0 -0.5 -0.0 -inf -inf
4 -2.0 -1.5 -1.0 -0.5 -0.0 -inf
5 -2.5 -2.0 -1.5 -1.0 -0.5 -0.0
```

Head 3 (slope 0,0039) punya pola yang sama dengan angka sangat kecil: −0,004, −0,008, sampai −0,020.

**Cara membaca hasil:** diagonal bernilai 0, setiap kolom ke kiri dikurangi satu slope lagi, dan segitiga kanan atas −inf (masa depan).

### Efek bias saja

**Eksperimen.** Skor isi q·k diandaikan 0 untuk semua pasangan, lalu attention weight token terakhir (posisi 255) ke semua token sebelumnya dihitung dari bias saja.

??? example "Kode Langkah 8: efek bias saja"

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

**Hasil (Terukur).**

| Head | Slope | Weight ke diri sendiri | Weight ke 10 token terakhir | Jarak rata-rata |
|---|---|---|---|---|
| 0 | 0,2500 | 0,221 | 0,918 | 3,5 |
| 1 | 0,0625 | 0,061 | 0,465 | 15,5 |
| 2 | 0,0156 | 0,016 | 0,147 | 58,7 |
| 3 | 0,0039 | 0,006 | 0,061 | 106,5 |
| 4 | 0,5000 | 0,393 | 0,993 | 1,5 |
| 5 | 0,1250 | 0,118 | 0,713 | 7,5 |

**Cara membaca hasil:** head 4 menaruh 99,3% weight di 10 token terakhir, dengan jarak rata-rata 1,5 token. Head 3 hanya 6,1%, dengan jarak rata-rata 106,5 token. Untuk head yang curam, jarak rata-rata ≈ 1 / slope − 0,5: 2 − 0,5 = 1,5; 4 − 0,5 = 3,5; 8 − 0,5 = 7,5; 16 − 0,5 = 15,5 (Rumus, sifat deret geometri).

### Memasang ALiBi, causal test, dan biaya

**Konsep.** Karena mask sekarang dibuat sendiri, causal test dari Modul 2A diulang: satu tanda yang tertukar (`j > i` dengan `j < i`) membuat model melihat masa depan tanpa error apa pun. Perkiraan sebelum menjalankan: ALiBi lebih lambat, karena dengan `attn_mask` berupa tensor bebas PyTorch tidak bisa memakai kernel flash yang tahu bentuk segitiga mask.

**Eksperimen.** `attention_core()` didefinisikan ulang dengan cabang `"alibi"`, yang memberikan bias sebagai `attn_mask`. Token di posisi 100 diganti, lalu logits di posisi 0–99 diperiksa. Satu training step (forward dan backward, bf16) untuk RoPE dan ALiBi diukur berdampingan di sesi yang sama.

??? example "Kode Langkah 8: cabang alibi di attention_core, causal test, dan waktu per step"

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

**Hasil (Terukur).** Parameter ALiBi 12.158.208, loss awal 8,372. Setelah token 100 diganti, selisih terbesar logits di posisi 0–99 adalah 0,0, dan di posisi 100–255 adalah 2,1.

| | Waktu per step | Throughput | Peak memory tambahan |
|---|---|---|---|
| RoPE | 73,0 ms | 112.221 tok/s | 1.178 MB |
| ALiBi | 57,5 ms | 142.524 tok/s | 1.071 MB |

**Cara membaca hasil:**

- Causal test lolos: selisih tepat 0 di posisi 0–99, jadi mask buatan kita benar.
- Perkiraan sebelum menjalankan ternyata salah. Throughput ALiBi 27% lebih tinggi dari RoPE (142.524 / 112.221 = 1,27; Rumus) dan memakai 107 MB lebih sedikit memori. Di ukuran model ini, kernel dengan bias hampir secepat flash attention, sedangkan rotasi RoPE (konversi ke float32 dan operasi per elemen untuk q dan k di 6 layer) memakan waktu nyata. Angka speed bisa berbeda di GPU dan versi PyTorch lain.
- Nol parameter tidak berarti nol biaya. Di model besar, porsi biaya rotasi RoPE mengecil, karena biaya perkalian matriks tumbuh sebanding d² sedangkan rotasi hanya sebanding d (Perkiraan). Implementasi produksi juga menggabungkan rotasi ke satu kernel (fused RoPE).

### Training penuh dan tabel empat metode

**Eksperimen.** `train_model()` yang sama persis (3.000 step, seed 42) dengan `pos="alibi"`. Checkpoint disimpan ke `ckpt/modul2_alibi.pt`, lalu keempat metode dibandingkan.

??? example "Kode Langkah 8: training penuh ALiBi"

    ```python
    # ── Training penuh: ALiBi, setting SAMA PERSIS dengan 3 metode lain ──
    model_alibi, riwayat_alibi, hasil_alibi = train_model(GPTConfig(pos="alibi"), nama="alibi")
    log_result(hasil_alibi)
    torch.save({"cfg": model_alibi.cfg.__dict__, "state": model_alibi.state_dict()}, "ckpt/modul2_alibi.pt")
    print("tersimpan: ckpt/modul2_alibi.pt")
    ```

??? example "Kode Langkah 8: tabel empat metode, grafik, dan generate"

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

**Hasil (Terukur).** Semua di-test di 256 token, setting sama, seed 42.

| | learned | sinusoidal | RoPE | ALiBi |
|---|---|---|---|---|
| val loss | 2,993 | 3,000 | 2,903 | 2,895 |
| bpb | 1,303 | 1,306 | 1,264 | 1,260 |
| val loss di step 1.000 | 3,832 | 3,724 | 3,587 | 3,470 |
| throughput training (tok/s) | 114.247 | 134.002 | 105.562 | 132.025 |
| peak memory training | 1.313 MB | 1.286 MB | 1.491 MB | 1.483 MB |
| parameter posisi | 98.304 | 0 | 0 | 0 |
| posisi 256 ke atas | tidak ada di tabel | bisa dihitung | bisa dihitung | bisa dihitung |

![Val loss per metode posisi](../assets/charts/modul2_val_loss.svg)

**Cara membaca hasil:**

- Ada dua kelompok yang jelas. Absolut (learned, sinusoidal) di sekitar 3,00; relatif (RoPE, ALiBi) di sekitar 2,90. Dalam bpb, 1,264 dibanding 1,303 berarti sekitar 3% lebih sedikit bit per byte ((1,303 − 1,264) / 1,303; Rumus).
- Selisih antar kelompok (sekitar 0,09) jauh lebih besar dari selisih di dalam kelompok (0,007 dan 0,008). Setiap metode hanya dijalankan dengan satu seed, dan selisih sekitar 0,01–0,02 bisa terjadi hanya karena seed. Jadi RoPE dan ALiBi dianggap seri; selisih antar kelompok kemungkinan nyata, walaupun belum diulang dengan seed lain.
- ALiBi paling cepat turun di awal (3,470 di step 1.000), sesuai efek bias: kecenderungan ke token dekat sudah ada sejak awal.
- Throughput di tabel ini dipengaruhi kondisi GPU saat setiap run. Perbandingan speed yang adil adalah pengukuran berdampingan sebelumnya (57,5 ms dibanding 73,0 ms per step).
- Teks hasil generate keempat model bergaya sama: ejaan dan struktur artikel Wikipedia benar, maknanya belum. Kemampuan menulis lebih ditentukan oleh ukuran model dan jumlah data daripada metode posisi.

## Langkah 9: test di teks yang lebih panjang (extrapolation)

**Konsep.** Keempat model di-train dengan chunk 256 token. **Extrapolation** berarti memakai model pada chunk yang lebih panjang, di sini 512 dan 1.024 token (2 dan 4 kali panjang training). Kemampuan ini berharga karena biaya attention sebanding dengan T²: kalau model bisa di-train pendek lalu dipakai panjang, biaya training turun banyak. Selain val loss rata-rata, kita mengukur **loss per posisi**. Token di awal chunk punya konteks sedikit, jadi loss-nya tinggi, lalu turun saat konteks bertambah. Model yang extrapolation-nya baik punya curve yang tetap rendah setelah posisi 256; model yang gagal punya curve yang melonjak di situ. Paper ALiBi melaporkan bahwa sinusoidal gagal begitu melewati panjang training, RoPE sedikit lebih tahan, dan ALiBi stabil (Literatur: Press dkk., 2021, Gambar 1).

### Fungsi `loss_per_position`

**Eksperimen.** `loss_per_position(model, T)` memotong data validation menjadi chunk T token yang tidak tumpang tindih dan menyimpan loss per token, lalu menjumlahkannya per posisi. Token per batch dibuat tetap sekitar 8.192 (32 chunk untuk T = 256, 16 untuk T = 512, 8 untuk T = 1.024), sehingga memori logits tetap sekitar 8.192 × 4.001 × 4 byte ≈ 125 MB (Rumus). Sebagai cek, fungsi ini dijalankan pada model learned di T = 256 dan dibandingkan dengan `evaluate()`.

??? example "Kode Langkah 9: fungsi loss_per_position"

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

**Hasil (Terukur).** Rata-rata per posisi 2,9932, sama persis dengan `evaluate()`. Loss di posisi 0 = 5,065; posisi 10 = 3,393; posisi 100 = 2,947; posisi 255 = 2,901.

**Cara membaca hasil:** fungsi baru benar. Di posisi 0 model hanya melihat token itu sendiri, jadi tebakannya lebih baik dari unigram (6,901) tetapi jauh lebih buruk dari tebakan dengan konteks. Setelah 100 token, loss melandai di sekitar 2,9.

### Keempat model di T = 256, 512, dan 1.024

**Eksperimen.** Keempat checkpoint dimuat, lalu loss per posisi diukur untuk setiap kombinasi metode dan T. Model learned hanya di-test di T = 256, karena tabel `wpe` hanya punya 256 baris dan mengambil baris ke-256 di GPU mematikan kernel Jupyter.

??? example "Kode Langkah 9: keempat checkpoint di T = 256, 512, dan 1024"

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

**Hasil (Terukur).** Val loss rata-rata seluruh posisi:

| | T = 256 | T = 512 | T = 1.024 |
|---|---|---|---|
| learned | 2,993 | tidak bisa | tidak bisa |
| sinusoidal | 3,000 | 3,828 | 4,458 |
| RoPE | 2,903 | 3,300 | 3,926 |
| ALiBi | 2,895 | 2,828 | 2,790 |

| | Posisi 0–255 (T = 1.024) | Posisi 256 ke atas (T = 512) | Posisi 256 ke atas (T = 1.024) |
|---|---|---|---|
| sinusoidal | 2,968 | 4,653 | 4,955 |
| RoPE | 2,874 | 3,694 | 4,277 |
| ALiBi | 2,864 | 2,759 | 2,766 |

![Val loss saat dievaluasi lebih panjang dari panjang training](../assets/charts/modul2_panjang.svg)

**Cara membaca hasil:**

- Sinusoidal rusak paling parah: loss di posisi 256 ke atas naik dari sekitar 3,0 ke 4,7–5,0. RoPE juga rusak, sedikit lebih ringan: 3,7 di T = 512 dan 4,3 di T = 1.024.
- ALiBi tidak rusak: loss di posisi 256 ke atas (2,766) malah sedikit lebih rendah dari posisi 0–255 (2,864), sehingga val loss rata-rata turun saat T bertambah. Langkah 11 menunjukkan bahwa penurunan ini hampir seluruhnya berasal dari cara rata-rata dihitung.
- Posisi 0–255 hampir sama di semua T (selisih paling besar 0,03), sesuai causal mask: token di posisi itu tidak melihat token sesudahnya.

### Loss per range posisi

**Eksperimen.** Loss per posisi di T = 1.024 dirata-rata per range (dan per 16 posisi untuk grafik di notebook), karena setiap posisi hanya punya sekitar 848 chunk validation (Rumus) sehingga angka per posisi masih bergerigi.

??? example "Kode Langkah 9: grafik dan loss per range posisi"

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

**Hasil (Terukur).**

| Range posisi | 0–15 | 128–255 | 256–319 | 320–511 | 512–767 | 768–1.023 |
|---|---|---|---|---|---|---|
| learned (T = 256) | 3,613 | 2,889 | | | | |
| sinusoidal | 3,584 | 2,877 | 4,274 | 4,802 | 5,059 | 5,135 |
| RoPE | 3,534 | 2,779 | 2,934 | 3,924 | 4,478 | 4,677 |
| ALiBi | 3,509 | 2,773 | 2,774 | 2,727 | 2,788 | 2,770 |

**Cara membaca hasil:** sinusoidal melonjak tepat setelah posisi 256 (2,877 menjadi 4,274). RoPE tahan sebentar: di posisi 256–319 loss hanya naik 0,155, lalu rusak cepat sampai 4,677. Jarak yang sedikit lebih dari 256 masih mirip dengan yang pernah dilihat saat training; jarak yang jauh lebih besar tidak. ALiBi datar di sekitar 2,77 sampai posisi 1.023. Di posisi 0–255, metode relatif sedikit lebih baik dari absolut (2,77 dibanding 2,88 di range 128–255).

### Apakah konteks yang lebih panjang membantu

**Konsep.** Curve yang datar belum tentu berarti model memanfaatkan konteks panjang. ALiBi bisa datar karena mengabaikan token yang jauh: di jarak 500, penalti head 4 adalah 0,5 × 500 = 250 (Rumus), jadi weight-nya praktis 0. Untuk memeriksanya, kita membandingkan token di posisi 192–255 pada chunk 256 dengan token di posisi 768–1.023 pada chunk 1.024. Kalau model memanfaatkan konteks yang lebih panjang, kelompok kedua harus punya loss lebih kecil. Pembandingnya **sliding window**: teks panjang dipotong per 256 token dan setiap chunk dibaca terpisah, sehingga hasilnya sama dengan val loss di T = 256.

**Eksperimen.** Loss kedua kelompok dan selisihnya dicetak untuk sinusoidal, RoPE, dan ALiBi.

??? example "Kode Langkah 9: apakah konteks yang lebih panjang membantu"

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

**Hasil (Terukur).**

| Metode | Posisi 192–255 (T = 256) | Posisi 768–1.023 (T = 1.024) | Selisih |
|---|---|---|---|
| sinusoidal | 2,871 | 5,135 | +2,264 |
| RoPE | 2,771 | 4,677 | +1,906 |
| ALiBi | 2,763 | 2,770 | +0,007 |

Sliding window 256: learned 2,993; sinusoidal 3,000; RoPE 2,903; ALiBi 2,895.

**Cara membaca hasil:** untuk sinusoidal dan RoPE, konteks panjang merusak, dan sliding window 256 jauh lebih baik. ALiBi tidak rusak, tetapi juga tidak terbantu: token di posisi 900 dengan 900 token konteks ditebak sama baiknya dengan token di posisi 200. ALiBi stabil karena praktis mengabaikan token yang jauh.

## Langkah 10: YaRN, memperbaiki RoPE tanpa training ulang

**Konsep.** RoPE rusak setelah posisi 256 karena di teks 1.024 token, pasangan dimensi yang lambat mencapai sudut yang belum pernah dilihat saat training. YaRN (Peng dkk., 2023) mengubah frekuensi setiap pasangan supaya sudut-sudut itu kembali ke range yang sudah dikenal. Yang berubah hanya perhitungan frekuensi; `apply_rope()`, attention, dan semua weight tetap. Di model sungguhan, YaRN diaktifkan lewat entri `rope_scaling` di config. Dengan faktor perpanjangan s = 1.024 / 256 = 4:

| Pasangan | Selama 256 token training | Perlakuan YaRN | Alasan |
|---|---|---|---|
| cepat (periode pendek) | berputar puluhan kali | tidak diubah | semua sudutnya sudah dilihat; pasangan ini membedakan token yang berdekatan |
| lambat (periode lebih dari 256) | belum sempat satu putaran | frekuensi dibagi s | sudut di posisi 1.024 menjadi sama dengan sudut di posisi 256 |
| tengah | di antaranya | campuran linear (ramp) | transisi halus |

Ditambah $\text{mscale} = 0{,}1 \ln s + 1$. Cos dan sin dikalikan mscale, sehingga skor attention dikalikan mscale². Dengan lebih banyak token, softmax cenderung lebih rata; pengali ini membuatnya sedikit lebih tajam lagi. Cara yang lebih sederhana, Position Interpolation, membagi frekuensi semua pasangan dengan s.

### Frekuensi YaRN per pasangan

**Eksperimen.** `rope_inv_freq(hd, faktor=...)` mencari batas pasangan cepat (berputar 32 kali atau lebih selama 256 token) dan lambat (kurang dari 1 kali), nilai bawaan paper YaRN, lalu mencampur frekuensi asli dan frekuensi / s sesuai ramp.

??? example "Kode Langkah 10: rope_inv_freq dengan YaRN"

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

**Hasil (Terukur).** Batas `low` = 0 dan `high` = 13, mscale 1,1386, jadi skor attention dikalikan 1,1386² = 1,2965.

| Pasangan | Periode tanpa YaRN | Periode dengan YaRN | Ramp | Perlakuan |
|---|---|---|---|---|
| 0 | 6 | 6 | 0,00 | tidak diubah |
| 4 | 20 | 26 | 0,31 | campuran |
| 8 | 63 | 117 | 0,62 | campuran |
| 12 | 199 | 646 | 0,92 | campuran |
| 13 | 265 | 1.060 | 1,00 | frekuensi / 4 |
| 31 | 47.117 | 188.469 | 1,00 | frekuensi / 4 |

**Cara membaca hasil:** pasangan 0 tidak berubah. Pasangan 13–31, yang periodenya lebih dari 256, diperlambat tepat 4 kali (265 × 4 = 1.060). Pasangan di tengah diperlambat sebagian; makin lambat pasangannya, makin besar porsinya. mscale = 0,1 × ln 4 + 1 = 0,1 × 1,386 + 1 = 1,1386 (Rumus).

### Evaluasi checkpoint RoPE dengan YaRN

**Eksperimen.** Checkpoint `ckpt/modul2_rope.pt` yang sama diukur dengan `loss_per_position()` tanpa YaRN, dengan YaRN s = 4 di T = 256 dan 1.024, dan dengan s = 2 di T = 512. YaRN juga di-test di T = 256 karena YaRN mengubah sudut di semua posisi, termasuk posisi 0–255.

??? example "Kode Langkah 10: evaluasi checkpoint RoPE dengan YaRN"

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

**Hasil (Terukur).**

| Konfigurasi | T | Val loss | Posisi 0–255 | Posisi 256 ke atas |
|---|---|---|---|---|
| RoPE tanpa YaRN | 256 | 2,903 | 2,903 | |
| RoPE tanpa YaRN | 1.024 | 3,926 | 2,874 | 4,277 |
| RoPE + YaRN s = 4 | 256 | 2,959 | 2,959 | |
| RoPE + YaRN s = 4 | 1.024 | 2,866 | 2,931 | 2,844 |
| RoPE + YaRN s = 2 | 512 | 2,852 | 2,924 | 2,779 |

**Cara membaca hasil:**

- RoPE tanpa YaRN memberi angka yang sama dengan Langkah 9, jadi kode baru dengan YaRN dimatikan identik dengan kode lama.
- YaRN s = 4 menurunkan loss di posisi 256 ke atas dari 4,277 ke 2,844 (turun 1,433) tanpa mengubah satu weight pun.
- Harganya: di T = 256, val loss naik dari 2,903 ke 2,959 (naik 0,056), karena sudut pasangan lambat berbeda dari yang dilihat saat training.
- Faktor s sebaiknya disesuaikan dengan panjang target: s = 2 di T = 512 memberi 2,852, dengan penalti di posisi 0–255 sedikit lebih kecil.

### Perbandingan dengan ALiBi

**Eksperimen.** Loss per range posisi di T = 1.024 untuk RoPE tanpa YaRN, RoPE + YaRN s = 4, dan ALiBi, lalu perbandingan konteks panjang dari Langkah 9 diulang.

??? example "Kode Langkah 10: grafik, range posisi, dan konteks panjang"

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

**Hasil (Terukur).**

| Range posisi | 0–15 | 128–255 | 256–319 | 320–511 | 512–767 | 768–1.023 |
|---|---|---|---|---|---|---|
| RoPE tanpa YaRN | 3,534 | 2,779 | 2,934 | 3,924 | 4,478 | 4,677 |
| RoPE + YaRN s = 4 | 3,558 | 2,843 | 2,845 | 2,807 | 2,872 | 2,845 |
| ALiBi | 3,509 | 2,773 | 2,774 | 2,727 | 2,788 | 2,770 |

Selisih loss posisi 768–1.023 dengan posisi 192–255 (2,771): RoPE tanpa YaRN +1,906; RoPE + YaRN +0,074.

**Cara membaca hasil:** setelah posisi 256, RoPE + YaRN datar di sekitar 2,8–2,9, hanya 0,07–0,08 di atas ALiBi di setiap range. Di range 128–255, YaRN sedikit lebih buruk dari RoPE tanpa YaRN (2,843 dibanding 2,779), sesuai penalti di T = 256. Konteks panjang tidak lagi merusak, tetapi juga belum membantu, sama seperti ALiBi. Langkah 11 memeriksa apakah keduanya benar-benar bisa mengambil informasi dari token yang jauh.

## Langkah 11: copy test, apakah model benar-benar membaca token yang jauh

**Konsep.** Tabel Langkah 9 membuat ALiBi terlihat menang di semua angka. Ada tiga klaim yang bisa dibaca dari tabel itu, dan masing-masing perlu diperiksa:

| Klaim dari tabel | Status | Alasan |
|---|---|---|
| ALiBi terbaik di 256 token (2,895 dibanding RoPE 2,903) | belum terbukti | selisih 0,008 terlalu kecil untuk satu seed; yang nyata adalah relatif dibanding absolut |
| Loss ALiBi turun di 1.024 token (2,895 menjadi 2,790) | efek cara merata-rata | token di awal chunk selalu sulit; di chunk 1.024 porsinya 4 kali lebih kecil |
| ALiBi stabil di luar panjang training | nyata, tetapi terbatas | tidak rusak, tetapi stabil karena mengabaikan token jauh |

Val loss tidak bisa membedakan "stabil" dari "mampu membaca jauh". Di Langkah 9, loss model learned di posisi 100 adalah 2,947 dan di posisi 255 adalah 2,901: konteks dari token ke-100 sampai ke-255 hanya menurunkan loss 0,046. Di teks Wikipedia, tebakan token berikutnya hampir seluruhnya ditentukan oleh sekitar 100 token terakhir. Padahal tugas seperti menjawab pertanyaan tentang halaman 1 saat membaca halaman 20 justru bergantung pada konteks jauh.

### Bukti dengan angka Langkah 9

**Eksperimen.** Dari loss per posisi ALiBi dihitung porsi dan loss token di posisi 0–15, rata-rata di posisi yang sama (16–255) untuk kedua T, loss token dengan konteks sekitar 200 dan sekitar 900, serta sisa weight e^(−slope × D) untuk setiap head.

??? example "Kode Langkah 11: bukti efek rata-rata"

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

**Hasil (Terukur).**

| Ukuran | T = 256 | T = 1.024 |
|---|---|---|
| porsi token di posisi 0–15 | 6,2% (16 / 256) | 1,6% (16 / 1.024) |
| loss di posisi 0–15 | 3,537 | 3,509 |
| rata-rata seluruh chunk | 2,895 | 2,790 |
| rata-rata posisi 16–255 | 2,852 | 2,821 |

Konteks sekitar 200 (posisi 192–255): 2,763. Konteks sekitar 900 (posisi 768–1.023): 2,770.

| Sisa weight di jarak D | head 0 | head 1 | head 2 | head 3 | head 4 | head 5 |
|---|---|---|---|---|---|---|
| D = 100 | 1,4 × 10⁻¹¹ | 1,9 × 10⁻³ | 0,21 | 0,68 | 1,9 × 10⁻²² | 3,7 × 10⁻⁶ |
| D = 500 | 5,2 × 10⁻⁵⁵ | 2,7 × 10⁻¹⁴ | 4,0 × 10⁻⁴ | 0,14 | 2,7 × 10⁻¹⁰⁹ | 7,2 × 10⁻²⁸ |
| D = 1.000 | 2,7 × 10⁻¹⁰⁹ | 7,2 × 10⁻²⁸ | 1,6 × 10⁻⁷ | 0,020 | 7,1 × 10⁻²¹⁸ | 5,2 × 10⁻⁵⁵ |

**Cara membaca hasil:**

- Di posisi yang sama (16–255), loss kedua T hanya berbeda 0,031. Kalau posisi 0–255 di T = 1.024 berperilaku seperti di T = 256 (2,895) dan posisi 256 ke atas berada di 2,766, rata-ratanya 0,25 × 2,895 + 0,75 × 2,766 ≈ 2,798 (Rumus). Komposisi saja sudah menjelaskan 0,097 dari penurunan 0,105.
- Token dengan konteks sekitar 900 tidak ditebak lebih baik dari token dengan konteks sekitar 200 (2,770 dibanding 2,763). Konteks jauh tidak dipakai.
- Di jarak 500, hanya head 3 yang masih punya weight berarti (0,14); di jarak 1.000 tinggal 0,020. Lima head lainnya praktis tidak bisa melihat token sejauh itu.

!!! warning "Jebakan umum: val loss turun belum tentu model lebih baik"
    Val loss ALiBi turun dari 2,895 (T = 256) ke 2,790 (T = 1.024), seolah konteks panjang membantu. Penyebab sebenarnya: token di awal chunk selalu sulit ditebak, dan porsinya di chunk 1.024 jauh lebih kecil (1,6% dibanding 6,2%). Kalau posisi 0–15 dibuang, loss-nya hampir sama: 2,852 dibanding 2,821.

### Fungsi copy test

**Konsep.** Copy test membuat urutan token buatan `[seg] + [filler] + [seg yang sama]`. `seg` adalah 100 token dari tempat acak di data validation, dan `filler` adalah N token dari tempat lain sebagai pengisi jarak, sehingga jarak dari setiap token di salinan ke aslinya adalah D = 100 + N. `loss_asli` adalah loss saat menebak `seg` pertama, ketika belum ada petunjuk. `loss_salin` adalah loss saat menebak `seg` kedua. Kalau model bisa melihat kembali sejauh D, jawabannya sudah ada di belakang, jadi `loss_salin` harus jauh lebih kecil. Ini versi sederhana dari test "needle in a haystack" untuk model berkonteks panjang.

**Eksperimen.** `copy_test(model, L, N)` membuat 32 sampel dengan posisi acak dari seed tetap, sehingga semua model di-test dengan urutan yang sama persis. Lima token pertama setiap salinan tidak dihitung. Sebagai cek, ALiBi di-test di D = 150, masih di dalam panjang training.

??? example "Kode Langkah 11: fungsi copy_test"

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

**Hasil (Terukur).** ALiBi di D = 150: `loss_asli` 2,953, `loss_salin` 1,799.

**Cara membaca hasil:** `loss_salin` turun 1,154 dari `loss_asli`, jadi model 12 juta parameter kita sudah belajar menyalin, dan copy test bisa dipakai untuk membandingkan metode.

### Copy test untuk 5 model dan 3 jarak

**Eksperimen.** Learned, sinusoidal, RoPE tanpa YaRN, RoPE + YaRN (s = 4), dan ALiBi di-test di D = 150 (total 250 token), D = 500 (600 token), dan D = 900 (1.000 token). Learned hanya di-test di D = 150.

??? example "Kode Langkah 11: copy test untuk semua model dan 3 jarak"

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

**Hasil (Terukur).**

| | `loss_asli` | D = 150 | D = 500 | D = 900 |
|---|---|---|---|---|
| learned | 3,089 | 1,982 | | |
| sinusoidal | 3,076 | 2,055 | 5,218 | 5,282 |
| RoPE tanpa YaRN | 2,957 | 1,869 | 4,137 | 4,819 |
| RoPE + YaRN | 3,017 | 1,788 | 2,211 | 2,651 |
| ALiBi | 2,953 | 1,799 | 2,694 | 2,955 |

![Copy test: loss di salinan terhadap jarak D](../assets/charts/modul2_copy.svg)

**Cara membaca hasil:** `loss_salin` di bawah `loss_asli` berarti model berhasil melihat kembali sejauh D.

- Di D = 150 semua model bisa menyalin; loss turun 1,02–1,23 dari `loss_asli`.
- Sinusoidal dan RoPE tanpa YaRN di D = 500 dan 900 lebih buruk dari `loss_asli` (4,1–5,3), sama dengan Langkah 9.
- ALiBi di D = 900 mendapat 2,955, sama dengan `loss_asli` (2,953). ALiBi sama sekali tidak bisa mengambil informasi sejauh 900 token, walaupun val loss-nya stabil. Di D = 500 masih sedikit bisa (2,694), kemungkinan lewat head 3 yang sisa weight-nya masih 0,14 di jarak 500 (Perkiraan).
- RoPE + YaRN adalah satu-satunya yang masih bisa menyalin di D = 500 (2,211) dan D = 900 (2,651), tanpa training ulang.
- Copy test hanya memakai 32 sampel per jarak, jadi angkanya bisa sedikit berubah dengan sampel lain.

## Langkah 12: memilih metode posisi

Model 12,3 juta parameter, 3.000 step (24.576.000 token, sekitar 0,29 epoch), seed 42, Wikipedia bahasa Indonesia (Terukur):

| | learned | sinusoidal | RoPE | ALiBi | RoPE + YaRN |
|---|---|---|---|---|---|
| Jenis | absolut | absolut | relatif | relatif | relatif |
| Parameter posisi | 98.304 | 0 | 0 | 0 | 0 |
| val loss di T = 256 | 2,993 | 3,000 | 2,903 | 2,895 | 2,959 |
| val loss di T = 1.024 | tidak bisa | 4,458 | 3,926 | 2,790 | 2,866 |
| loss posisi 768–1.023 | | 5,135 | 4,677 | 2,770 | 2,845 |
| copy test D = 900 (`loss_salin` / `loss_asli`) | | 5,282 / 3,076 | 4,819 / 2,957 | 2,955 / 2,953 | 2,651 / 3,017 |
| waktu per step, diukur berdampingan | | | 73,0 ms | 57,5 ms | |

| Metode | Kelebihan | Kekurangan |
|---|---|---|
| Learned | paling sederhana, satu tabel `nn.Embedding`; biaya hitung hampir nol | menambah parameter; sama sekali tidak bisa dipakai lebih dari panjang training; sekitar 0,09 lebih buruk dari metode relatif |
| Sinusoidal | 0 parameter; bisa dihitung untuk posisi berapa pun; biaya paling kecil | skala harus cocok dengan embedding token; extrapolation paling buruk (sekitar 5,0 di posisi 256 ke atas) |
| RoPE | skor terbukti hanya bergantung pada jarak; kualitas terbaik bersama ALiBi; tetap memakai flash attention; dipakai sebagian besar LLM modern; punya teknik perpanjangan konteks yang matang | tanpa teknik tambahan rusak di luar panjang training; di implementasi kita paling lambat dan memakai sekitar 200 MB lebih banyak memori |
| ALiBi | kualitas terbaik bersama RoPE; paling cepat turun di awal; satu-satunya yang stabil di 1.024 token tanpa perubahan | stabil karena mengabaikan token jauh, gagal menyalin di D = 900; causal mask harus dibuat dan di-test sendiri; jarang dipakai model baru |

**Pilihan untuk model yang perlu membaca dokumen panjang: RoPE, dengan strategi context length yang direncanakan sejak awal.** Training utama memakai context length menengah, misalnya 2.048–4.096 token, karena biaya attention sebanding dengan T². Base RoPE dibuat lebih besar dari 10.000, misalnya 500.000 seperti Llama 3, supaya pasangan lambat berputar lebih pelan. Di akhir, model di-train lanjutan dengan dokumen panjang, dan/atau memakai YaRN saat dipakai; Llama 3 dan Qwen2.5 memakai pendekatan ini (Literatur). ALiBi unggul di sebagian besar angka val loss lab ini, tetapi gagal mengambil informasi dari bagian yang jauh, sedangkan RoPE dengan training lanjutan sudah terbukti di model terbuka sampai context length 128 ribu token atau lebih (Literatur, misalnya Llama 3.1). ALiBi tetap layak dipertimbangkan kalau prioritasnya stabil di teks panjang tanpa anggaran training tambahan, dan tugasnya tidak perlu mengambil fakta dari bagian yang jauh.

**Batasan eksperimen ini:** satu seed per metode (selisih kurang dari sekitar 0,02 tidak bisa dibedakan dari variasi acak), model kecil dengan 3.000 step, context length training 256 (model sungguhan memakai ribuan token), RoPE dengan base 10.000 (kasus terburuk untuk extrapolation), copy test 32 sampel per jarak, dan hanya data Wikipedia. Dokumen teknis panjang, misalnya manual peralatan, bisa berperilaku lain.

## Ringkasan

1. Posisi tidak perlu dipelajari: sinusoidal 3,000 dan learned 2,993 di 256 token, dengan 98.304 parameter lebih sedikit, asalkan sinusoidal dikalikan 0,0314. Tanpa skala itu training macet di level unigram (6,918 setelah 600 step) (Terukur).
2. Skor RoPE hanya bergantung pada jarak: −4,9559 di posisi 5, 50, 200, dan 1.000, dan menggeser semua posisi sejauh 100 hanya mengubah logits 2,9 × 10⁻⁶ (Terukur).
3. Posisi relatif lebih baik dari absolut di panjang training: RoPE 2,903 dan ALiBi 2,895, sekitar 0,09 di bawah learned dan sinusoidal. RoPE dan ALiBi seri (Terukur).
4. Nol parameter tidak berarti nol biaya: di implementasi kita, satu step RoPE 73,0 ms dan ALiBi 57,5 ms, kebalikan dari perkiraan awal (Terukur).
5. Di T = 1.024, learned tidak bisa dipakai, sinusoidal (4,458) dan RoPE (3,926) rusak, dan ALiBi stabil (2,790). Penurunan val loss ALiBi hampir seluruhnya efek komposisi rata-rata (Terukur dan Rumus).
6. YaRN menurunkan loss RoPE di posisi 256 ke atas dari 4,277 ke 2,844 tanpa training ulang, dengan harga +0,056 di T = 256 (Terukur).
7. Stabil tidak berarti bisa membaca jauh: di copy test D = 900, ALiBi mendapat 2,955 (sama dengan tanpa salinan, 2,953), sedangkan RoPE + YaRN masih bisa menyalin (2,651) (Terukur).

[Modul 3](modul3.md) membahas attention itu sendiri: biaya yang tumbuh sebanding T², flash attention, KV cache, serta MHA, GQA, dan MQA. Eksperimen di sana memakai RoPE, sesuai pilihan di Langkah 12.

## Latihan

1. Sinusoidal tanpa skala macet di loss 6,9. Kenapa angkanya sama dengan loss unigram, dan bukan 8,3 (menebak rata semua token)?
2. Kenapa RoPE hanya memutar q dan k, tidak v? Apa yang terjadi pada eksperimen geser kalau v ikut diputar?
3. Kenapa YaRN tidak memperlambat pasangan cepat (pasangan 0), padahal Position Interpolation memperlambat semua pasangan?
4. YaRN memperbaiki extrapolation tanpa training. Kenapa model sungguhan tetap melakukan fine-tune singkat dengan dokumen panjang setelah memasang YaRN?
5. ALiBi gagal copy test di D = 900, tetapi val loss-nya di posisi jauh tetap sekitar 2,77. Apa yang sebenarnya diukur val loss di posisi jauh?

<details>
<summary>Jawaban</summary>

1. Input setiap posisi hampir hanya berisi informasi posisi (99,9% variance), jadi model praktis tidak tahu token apa yang sedang dibacanya. Tebakan terbaik tanpa mengetahui token adalah frekuensi setiap token, dan loss tebakan itu adalah loss unigram (6,901). Model sudah belajar sesuatu (lebih baik dari 8,3), tetapi hanya hal yang bisa dipelajari tanpa membaca token.
2. Output attention adalah rata-rata berbobot dari v. Kalau v diputar sesuai posisi *n*, isi yang dibawa ke token *m* bergantung pada posisi absolut *n*. Eksperimen geser akan gagal: menggeser semua posisi sejauh 100 mengubah v, sehingga output berubah. Posisi cukup memengaruhi weight (skor); isi yang dibawa tetap murni isi.
3. Pasangan 0 berputar sekitar 40 kali selama 256 token (256 / 6,3 = 40,7), jadi semua sudutnya sudah dilihat berkali-kali saat training; di posisi 1.000 tidak ada sudut baru. Kalau diperlambat 4 kali, token yang berdekatan menjadi lebih sulit dibedakan: jarak 1 token terlihat seperti jarak 0,25 token. Model kehilangan ketelitian lokal.
4. YaRN hanya membuat sudut-sudutnya terlihat familiar. Model belum pernah belajar memakai informasi dari ratusan atau ribuan token sebelumnya, dan perlakuan pasangan tengah serta mscale hanyalah pendekatan. Fine-tune singkat (menurut paper YaRN, sekitar 0,1% dari data training awal; Literatur) membuat model menyesuaikan diri dengan sudut baru dan belajar mengambil informasi jauh.
5. Val loss di posisi jauh mengukur seberapa baik model menebak dari sekitar 100–250 token terakhir, karena hanya itu yang dipakai ALiBi. Di Wikipedia, konteks lokal sudah cukup untuk hampir semua tebakan. Kemampuan membaca jauh hanya dibutuhkan sebagian kecil token (nama, angka, istilah yang disebut di awal), jadi pengaruhnya tenggelam dalam rata-rata. Karena itu model berkonteks panjang di-test dengan benchmark khusus seperti needle in a haystack, RULER, atau LongBench.

</details>

## Bacaan lanjutan

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Bab 2, bagian tentang embedding token dan embedding posisi | menjelaskan learned positional embedding dengan kode PyTorch secara bertahap, sama dengan model learned di Modul 2A |
| Jay Alammar dan Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Bab 3, bagian tentang perkembangan arsitektur Transformer, termasuk positional embedding dan RoPE | banyak ilustrasi; menjelaskan kenapa model modern beralih ke RoPE |
| Simon J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023, gratis di [udlbook.github.io](https://udlbook.github.io/udlbook/) | Bab 12, Transformers, bagian tentang positional encoding | penjelasan matematis yang rapi dengan gambar |
| Jay Alammar, *The Illustrated Transformer*, [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/) | bagian tentang positional encoding | gambar sinusoidal yang mudah dipahami, cocok dibaca bersama Langkah 6 |
| EleutherAI, *Rotary Embeddings: A Relative Revolution*, [blog.eleuther.ai/rotary-embeddings](https://blog.eleuther.ai/rotary-embeddings/) | seluruh artikel | penjelasan RoPE yang paling mudah diikuti, termasuk intuisi rotasi |
| Vaswani dkk., *Attention Is All You Need*, 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | bagian tentang positional encoding | sumber rumus sinusoidal dan perbandingannya dengan learned |
| Su dkk., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, 2021, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) | bagian tentang formulasi RoPE | sumber primer RoPE |
| Press, Smith, dan Lewis, *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation*, 2021, [arXiv:2108.12409](https://arxiv.org/abs/2108.12409) | Gambar 1 dan bagian tentang slope | sumber primer ALiBi dan perbandingan extrapolation |
| Peng dkk., *YaRN: Efficient Context Window Extension of Large Language Models*, 2023, [arXiv:2309.00071](https://arxiv.org/abs/2309.00071) | bagian tentang pasangan cepat, tengah, lambat, dan mscale | sumber primer YaRN; batas `beta_fast`, `beta_slow`, dan mscale di Langkah 10 berasal dari sini |

## Unduh

- [Notebook Modul 2B (.ipynb)](../downloads/modul2b.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 2A](modul2a.md) dulu. Notebook ini memakai `data/*.bin`, `data/meta.json`, `tokenizer/bpe_idwiki_4000.json`, `ckpt/modul2_learned.pt`, dan `results/modul2.csv` dari sana.
- Paket: `torch` (dengan CUDA), `numpy`, `pandas`, `matplotlib`, `regex`.
- Waktu di RTX 4050 Laptop: tiga training penuh masing-masing 3–4 menit dan dua training pendek 600 step masing-masing sekitar 40 detik (Terukur); seluruh notebook sekitar 20 menit (Perkiraan). Peak memory paling tinggi 1.491 MB (Terukur).
- Jalankan di kernel baru, dari atas ke bawah. Kalau kernel di-restart sebelum Langkah 9, jalankan lagi sel persiapan, lalu sel yang mendefinisikan fungsi posisi di Langkah 6, 7, dan 8 (sel training tidak perlu diulang karena checkpoint sudah tersimpan).
- Notebook menyimpan `ckpt/modul2_sinusoidal.pt`, `ckpt/modul2_rope.pt`, dan `ckpt/modul2_alibi.pt`, menambah baris ke `results/modul2.csv`, dan menulis `results/modul2_panjang.csv` serta `results/modul2_copy.csv`. Checkpoint RoPE dipakai [Modul 3](modul3.md).

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
