# Modul 3 · Attention

Di [Modul 2B](modul2b.md), kita mengganti tabel posisi lama dengan RoPE (val loss turun ke 2,9034) dan menunjukkan cara memperpanjang konteks dengan YaRN. Namun memperpanjang konteks memunculkan hambatan baru: biaya memori dan waktu attention tumbuh kuadratik terhadap panjang teks. Modul 3 memecahkan hambatan tersebut dengan mengukur langsung biaya attention dan menguji teknik yang dipakai LLM modern untuk mengatasinya.

**Attention** adalah bagian model yang membuat setiap token bisa memakai informasi dari token-token sebelumnya. Untuk setiap pasangan token, attention menghitung satu angka **skor** relevansi, mengubah skor itu menjadi bobot positif berjumlah 1 lewat **softmax**, lalu menjumlahkan informasi token-token sebelumnya sesuai bobot tersebut.

Biayanya ditentukan oleh jumlah pasangan token. Dengan T token ada T × T skor. Contoh untuk T = 2.048 token (Rumus):

- satu tabel skor berisi 2.048 × 2.048 = 4.194.304 angka;
- model lab punya 6 head (attention dijalankan 6 kali secara paralel, masing-masing dengan tabel sendiri), dan pengukuran di modul ini memakai batch berisi 8 chunk teks, jadi ada 8 × 6 = 48 tabel;
- dalam format bf16 (2 byte per angka), totalnya 4.194.304 × 48 × 2 byte = 402.653.184 byte = 384 MB, untuk satu layer saja.

Jika context length (jumlah token yang diproses sekaligus) digandakan menjadi 4.096, tabel itu menjadi 4 kali lebih besar: 1.536 MB. Pertumbuhan yang sebanding dengan kuadrat T ini ditulis **O(T²)**. Di GPU laptop 6 GB, biaya ini cepat menjadi batas.

Teknik optimasi attention yang diuji di Modul 3 terbagi menjadi dua kelompok:

| Jenis | Pertanyaannya | Berpengaruh ke | Di modul ini |
|---|---|---|---|
| Implementasi | *bagaimana* attention dihitung | speed dan memori; hasil hitungannya tetap sama | FlashAttention, KV cache |
| Mekanisme | *apa* yang dihitung | kualitas model, dan juga memori | MHA, GQA, MQA, sliding window, QK-norm |

Semua eksperimen memakai model lab yang sama dengan Modul 2B: GPT kecil dengan 12.158.208 parameter (sekitar 12,2 juta), 6 layer, 6 head, posisi dengan RoPE, context length 256 token, di-train 3.000 step pada Wikipedia bahasa Indonesia. Hasil Modul 2B untuk model ini, val loss 2,9034, menjadi pembanding di seluruh modul. Semua angka Terukur berasal dari laptop dengan GPU NVIDIA RTX 4050 Laptop (6 GB).

## Tujuan modul

Setelah modul ini, kita bisa:

1. Menghitung ukuran tabel skor attention untuk T token, dan menjelaskan dari angka terukur kenapa attention manual kehabisan memori di context length panjang.
2. Menjelaskan tiga trik FlashAttention (tiling, online softmax, recompute) dan membuktikan dengan kode sendiri bahwa hasilnya sama dengan attention biasa.
3. Menjelaskan kenapa KV cache mempercepat generate, dan menghitung ukuran KV cache sebuah model dari config-nya.
4. Membandingkan MHA, GQA, dan MQA dari sisi ukuran KV cache, jumlah parameter, dan val loss.
5. Menjelaskan sliding window dan susunan hybrid (local layer dan global layer), beserta untung dan ruginya.
6. Menjelaskan QK-norm, dan menunjukkan dengan stress test bagaimana QK-norm menjaga training tetap berjalan di learning rate tinggi.

## Kenapa ini penting

| Hal | Masalahnya | Contoh nyata | Dibahas di |
|---|---|---|---|
| Memori dan waktu saat context length panjang | tabel skor tumbuh ∝ T²; attention manual kehabisan memori di T = 8.192 pada GPU 6 GB | PyTorch dan vLLM memakai FlashAttention secara otomatis | Langkah 1 dan 2 |
| Memori saat model dipakai (serving) | setiap token yang sudah diproses menyimpan key dan value | Qwen3-4B di 32.768 token butuh KV cache 4,5 GB per pengguna (Rumus dari config) | Langkah 3 |
| Ukuran KV cache | jumlah head kv dan jumlah token yang dilihat menentukan ukuran cache | GQA di Llama 3 dan Qwen3; sliding window di Mistral 7B; hybrid local dan global di Gemma 3 (Literatur) | Langkah 4 dan 5 |
| Stabilitas training | skor attention bisa membesar tanpa batas di learning rate tinggi, sehingga loss tertahan tinggi | QK-norm di OLMo 2, Qwen3, dan Gemma 3 (Literatur) | Langkah 6 |

## Prasyarat

- **Pengetahuan:** [Modul 0](modul0.md) (alat ukur `bench`, `peak_mb`, `set_seed`, `log_result`, dan format bf16), [Modul 2A](modul2a.md) (cara kerja attention dan training GPT kecil), dan [Modul 2B](modul2b.md) (RoPE). Teori pendukungnya ada di [Fondasi transformer](../teori/fondasi.md). Semua istilah dijelaskan di Glosarium.
- **File dari modul sebelumnya:** `tokenizer/bpe_idwiki_4000.json` (Modul 1), `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Modul 2A), dan `ckpt/modul2_rope.pt` (Modul 2B).
- **Hardware:** GPU NVIDIA yang mendukung bf16 dan kernel FlashAttention, yaitu generasi Ampere (RTX 30xx, A100) atau yang lebih baru.
- **Waktu:** 9 run training, sekitar 27 menit di laptop kami, ditambah sekitar satu menit benchmark. Rinciannya ada di bagian Unduh.

Langkah 0 di notebook memuat ulang kode Modul 0 sampai Modul 2B dan memeriksa bahwa checkpoint `ckpt/modul2_rope.pt` memberi val loss 2,9034 dan bpb 1,2636, sama persis dengan Modul 2B (Terukur). Karena itu semua perbedaan di langkah-langkah berikutnya berasal dari perubahan attention yang diuji.

??? example "Kode persiapan 1: alat ukur, tokenizer, dan data"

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


??? example "Kode persiapan 2: model GPT dengan RoPE"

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


??? example "Kode persiapan 3: training, evaluasi, generate, dan cek checkpoint Modul 2B"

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


## Peta langkah

| Langkah | Pertanyaan | Jawaban singkat (Terukur) |
|---|---|---|
| 1 | Seberapa mahal attention manual saat T naik, dan seberapa banyak FlashAttention membantu? | di T = 2.048, manual 112,44 ms dan 3.149 MB, flash 6,53 ms dan 169 MB; manual OOM di T = 8.192 |
| 2 | Bagaimana FlashAttention menghitung softmax tanpa menyimpan tabel T × T? | dengan blok dan online softmax; versi mini kita berbeda 6,7 × 10⁻¹⁶ dari manual dalam fp64, jadi exact |
| 3 | Kenapa KV cache mempercepat generate, dan berapa memori yang dipakainya? | generate 3,0 kali lebih cepat (96,3 menjadi 293,1 tok/s) dengan token yang sama persis; 9 KB per token untuk model lab |
| 4 | Kalau beberapa head berbagi key dan value (GQA, MQA), berapa memori yang hemat dan berapa kualitas yang hilang? | KV cache 3 dan 6 kali lebih kecil; val loss 2,8961 dan 2,8944, seri dengan MHA 2,9034 |
| 5 | Kalau setiap token hanya melihat W token terakhir (sliding window), berapa kualitas yang hilang? | window 64 di semua layer +0,056; hybrid 2,9016, setara full attention |
| 6 | Apakah QK-norm membuat training stabil di learning rate tinggi? | di lr 0,03 val loss 3,7923 dengan QK-norm dan 5,9127 tanpa; di lr normal 2,8557 |

!!! note "Label angka"
    Setiap angka diberi label **Terukur** (keluar dari notebook), **Rumus** (dihitung, hitungannya ditulis), **Perkiraan** (taksiran atau dugaan yang belum diukur), atau **Literatur** (dari paper atau technical report model lain). Penjelasannya ada di [halaman depan](../index.md). Semua training memakai satu seed (42); selisih val loss di bawah ±0,02 dianggap seri, karena perbedaan sebesar itu bisa muncul hanya dari pergantian seed (batas dari Modul 2B).

## Glosarium

| Istilah | Arti | Contoh di modul ini |
|---|---|---|
| Token | Potongan teks yang menjadi satuan input model. | "Pembangkit" menjadi `'Pemb'`, `'angk'`, `'it'` |
| T (context length) | Jumlah token yang diproses model sekaligus. | model lab 256 token; benchmark Langkah 1 sampai 8.192 |
| Chunk, batch, B | Chunk: potongan teks sepanjang T token. Batch: kumpulan chunk yang diproses bersamaan; B adalah jumlahnya. | B = 8 di Langkah 1; B = 32 saat training |
| q, k, v (query, key, value) | Tiga vektor yang dibuat dari setiap token. q: apa yang dicari. k: label yang dicocokkan dengan q token lain. v: isi yang diambil kalau cocok. | masing-masing 64 angka per head |
| Head, head_dim | Attention dijalankan beberapa kali secara paralel; setiap jalur disebut head. head_dim adalah panjang q, k, v per head. | 6 head × head_dim 64 = 384 (`n_embd`) |
| Skor attention | Kecocokan q token i dengan k token j: q · k / √head_dim. | dibagi √64 = 8 |
| Tabel skor (score matrix) | Semua skor untuk satu head dan satu chunk, berbentuk T × T. Satu batch: `[B, h, T, T]`. | T = 1.024: 1.048.576 angka per tabel |
| Softmax | Mengubah satu baris skor menjadi bobot positif yang jumlahnya 1: e^skor dibagi jumlah semua e^skor. | |
| One-hot | Keadaan softmax ketika hampir seluruh bobot jatuh ke satu token. | Langkah 6 |
| Causal mask | Token i hanya boleh melihat token j ≤ i. Skor yang dilarang diganti −∞ supaya bobotnya 0. | `is_causal=True` |
| O(T²), ∝ | O(T²): biaya tumbuh sebanding kuadrat T. Tanda ∝ berarti "sebanding dengan". | tabel skor ∝ T² |
| Forward pass, backward pass | Forward: menghitung output dan loss. Backward: menghitung gradient loss terhadap setiap weight. | benchmark Langkah 1 mengukur keduanya |
| Val loss, bpb | Val loss: loss pada data validasi. bpb (bits per byte): val loss / ln 2 / byte per token, bisa dibandingkan antar tokenizer. | 2,9034 dan 1,2636 untuk model RoPE |
| VRAM, HBM | Memori utama GPU: besar tetapi relatif lambat dibanding memori di dalam chip. GPU pusat data memakai HBM (High Bandwidth Memory), GPU laptop memakai GDDR6. | 6 GB di RTX 4050 |
| SRAM | Memori kecil dan sangat cepat di dalam chip GPU, ratusan KB per bagian chip. | tempat blok FlashAttention diproses |
| Memory-bound, compute-bound | Memory-bound: waktu habis untuk membaca dan menulis memori. Compute-bound: waktu habis untuk menghitung. | attention manual dan decode cenderung memory-bound |
| Kernel, fused kernel | Kernel: satu program kecil di GPU. Fused kernel: beberapa operasi digabung dalam satu kernel supaya hasil antara tidak ditulis ke VRAM. | FlashAttention |
| SDPA (scaled dot product attention) | Fungsi attention bawaan PyTorch, `F.scaled_dot_product_attention`, dengan beberapa backend: flash, memory-efficient, dan math (cara manual). | `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` memaksa backend flash |
| FlashAttention | Algoritma attention (Dao dkk., 2022) yang menghitung per blok di SRAM tanpa menyimpan tabel T × T di VRAM. | Langkah 1 dan 2 |
| Tiling | Memotong q, k, v menjadi blok kecil dan memproses satu blok setiap kali. | blok 64 token di `flash_mini` |
| Online softmax | Menghitung softmax sepotong demi sepotong dengan tiga nilai sementara: running max m, jumlah l, dan akumulator acc. | Langkah 2 |
| Faktor koreksi | e^(m_lama − m_baru): pengali untuk menyesuaikan l dan acc lama ketika running max naik. | Langkah 2 |
| Recompute | Menghitung ulang skor saat backward pass alih-alih menyimpannya. | trik ketiga FlashAttention |
| Causal skip | Melewati blok yang seluruhnya berada di masa depan. | 136 dari 256 blok dihitung |
| Exact, rounding, eps | Exact: hasilnya sama secara matematika; selisih hanya rounding (pembulatan karena jumlah digit terbatas). eps: ukuran ketelitian sebuah format angka. | eps fp32 1,2 × 10⁻⁷; eps fp64 2,2 × 10⁻¹⁶ |
| fp32, fp64, bf16 | Format angka 32 bit (sekitar 7 digit), 64 bit (sekitar 16 digit), dan bfloat16 (16 bit, sekitar 3 digit). | Modul 0 |
| Peak memory, OOM | Peak memory: pemakaian memori GPU tertinggi. OOM (out of memory): error saat memori yang diminta melebihi yang tersedia. | manual OOM di T = 8.192 |
| Sysmem fallback, WSL2, PCIe | Fitur driver NVIDIA di Windows yang menitipkan data ke RAM sistem kalau VRAM penuh. WSL2: lapisan Linux di dalam Windows. PCIe: jalur data antara GPU dan sisa komputer, jauh lebih lambat dari VRAM. | manual di T = 4.096 |
| Generate, greedy, logits | Generate: membuat teks token demi token. Logits: skor mentah model untuk setiap token di kamus. Greedy: selalu memilih logit tertinggi. | Langkah 3 |
| Prefill, decode | Prefill: memproses seluruh prompt sekaligus. Decode: membuat token baru satu per satu. | |
| KV cache | Tempat menyimpan k dan v semua token yang sudah diproses, di setiap layer. | 9 KB per token untuk model lab |
| Serving, vLLM, PagedAttention | Serving: menjalankan model untuk melayani pengguna. vLLM: software serving LLM. PagedAttention: teknik vLLM yang menyimpan KV cache dalam blok tetap. | |
| MHA, GQA, MQA | Multi-head attention: setiap head q punya k, v sendiri. Grouped-query attention: grup head q berbagi satu k, v. Multi-query attention: semua head q berbagi satu k, v. | 6, 2, dan 1 head kv |
| `n_kv_head`, `enable_gqa` | `n_kv_head`: jumlah head k, v. `enable_gqa=True`: SDPA memakai satu k, v untuk beberapa head q tanpa menyalinnya. | Langkah 4 |
| Checkpoint | File berisi config dan weight model yang sudah di-train. | `ckpt/modul2_rope.pt` |
| Sliding window, W | Setiap token hanya melihat W token terakhir, termasuk dirinya sendiri. | W = 64 |
| Local layer, global layer, hybrid | Local layer memakai sliding window; global layer melihat semua token sebelumnya; hybrid mencampur keduanya. | layer 0–4 local, layer 5 global |
| Attention mask | Tabel boleh atau tidak boleh melihat yang diberikan ke SDPA. Mask buatan sendiri membuat PyTorch tidak bisa memakai backend flash. | `window_mask` |
| Linear attention | Varian attention yang menyimpan ringkasan berukuran tetap, sehingga memorinya tidak tumbuh dengan T. | sebagian layer Qwen3.5-4B |
| QK-norm, RMSNorm, gamma | QK-norm: menormalkan q dan k setiap head sebelum skor dihitung. RMSNorm membagi vektor dengan akar rata-rata kuadrat elemennya lalu mengalikannya dengan gamma, weight yang ikut di-train (awalnya 1). | `nn.RMSNorm(64)` |
| Skor maks | Nilai mutlak skor attention terbesar di satu layer. | 44.160,6 tanpa QK-norm di lr 0,03 |
| Learning rate (lr), warmup, cosine | Learning rate: seberapa besar weight diubah setiap step. Warmup: lr dinaikkan pelan dari hampir 0. Cosine: setelah warmup, lr turun mengikuti kurva cosinus. | lr maks 1e-3 = 0,001; warmup 200 step |
| Loss spike, grad_norm, gradient clipping | Loss spike: loss yang tiba-tiba melonjak. grad_norm: panjang total vektor gradient. Gradient clipping memotong gradient supaya panjangnya paling besar 1,0. | |
| Stress test | Eksperimen yang sengaja dibuat berat untuk memancing masalah yang biasanya baru muncul di model besar. | lr 10 dan 30 kali normal |
| tok/s | Token per detik: speed training atau generate. | 293,1 tok/s generate dengan KV cache |

## Langkah 1: biaya attention O(T²), manual dan FlashAttention

Di setiap head, skor token i terhadap token j adalah q_i · k_j / √64. Causal mask mengganti skor untuk j > i dengan −∞, softmax mengubah setiap baris skor menjadi bobot, lalu output token i adalah jumlah bobot × v. Cara paling langsung, yang dipakai di Modul 2A, membuat seluruh tabel skor sekaligus. Untuk teks 6 token `'Pemb' 'angk' 'it' ' l' 'istr' 'ik'`, tabelnya 6 × 6 = 36 skor. Untuk satu batch bentuknya `[B, h, T, T]`, jadi dengan B = 8 dan h = 6 ada 48 tabel T × T.

Cara manual menulis tabel itu ke VRAM, membacanya lagi untuk softmax, menulis hasil softmax, lalu membacanya lagi untuk dikalikan dengan v. Waktunya habis untuk memindahkan data. **FlashAttention** menghitung hal yang sama tanpa pernah menulis tabel T × T ke VRAM; caranya dibahas di Langkah 2. Langkah 1 mengukur efeknya.

**Ukuran tabel dari rumus (Rumus).** Contoh untuk T = 1.024: 1.024 × 1.024 = 1.048.576 angka per tabel; × 48 tabel = 50.331.648 angka; × 2 byte = 100.663.296 byte = 96 MB. Itu satu tabel untuk satu layer; untuk backward pass cara manual menyimpan sedikitnya dua (skor dan hasil softmax).

??? example "Kode Langkah 1: ukuran tabel skor dari rumus"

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


| T | Ukuran satu tabel skor (bf16) | Dibanding T = 256 |
|---|---|---|
| 256 | 6 MB | 1× |
| 512 | 24 MB | 4× |
| 1.024 | 96 MB | 16× |
| 2.048 | 384 MB | 64× |
| 4.096 | 1.536 MB | 256× |
| 8.192 | 6.144 MB | 1.024× |

T yang 32 kali lebih panjang (256 menjadi 8.192) membuat tabel 1.024 kali lebih besar (32² = 1.024). Di T = 8.192, satu tabel untuk satu layer sudah 6 GB, sama dengan seluruh VRAM laptop ini.

**Eksperimen.** Dua fungsi dengan input dan output yang sama dibandingkan: `attn_manual` (cara Modul 2A, softmax dalam fp32) dan `attn_flash` (SDPA yang dipaksa memakai backend flash; kalau flash tidak bisa dipakai, PyTorch memberi error). q, k, v dibuat acak berbentuk `[8, 6, T, 64]` dalam bf16, supaya yang terukur hanya biaya attention. Waktu forward + backward diukur dengan `bench`, dan memori tambahan adalah peak memory dikurangi memori sebelum mulai.

??? example "Kode Langkah 1: benchmark manual dan FlashAttention"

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


**Hasil (Terukur):**

| T | Manual: waktu | Manual: memori tambahan | Flash: waktu | Flash: memori tambahan |
|---|---|---|---|---|
| 256 | 2,07 ms | 66 MB | 0,71 ms | 22 MB |
| 512 | 9,23 ms | 211 MB | 1,14 ms | 43 MB |
| 1.024 | 28,24 ms | 805 MB | 1,90 ms | 84 MB |
| 2.048 | 112,44 ms | 3.149 MB | 6,53 ms | 169 MB |
| 4.096 | 4.085,59 ms | 12.448 MB | 21,86 ms | 338 MB |
| 8.192 | OOM | OOM | 75,10 ms | 675 MB |

![Waktu attention: manual dan flash](../assets/charts/modul3_biaya_ms.svg)

![Memori tambahan attention: manual dan flash](../assets/charts/modul3_biaya_mb.svg)

Saat OOM di T = 8.192, PyTorch melaporkan gagal meminta 12.884.901.888 byte. Angka itu tepat satu tabel `[8, 6, 8192, 8192]` dalam fp32: 8 × 6 × 8.192 × 8.192 × 4 byte = 12 GB (Rumus), yaitu tabel softmax yang dihitung dalam fp32.

**Cara membaca hasil:**

- Memori manual naik 3,2×, 3,8×, 3,9×, dan 4,0× setiap T digandakan (211 / 66 sampai 12.448 / 3.149), mendekati 4×, jadi ∝ T². Memori flash naik sekitar 2× (22, 43, 84, 169, 338, 675 MB), jadi ∝ T. Yang tersisa di flash hanya q, k, v dan gradient-nya.
- Di T = 2.048, flash 18,6 kali lebih hemat memori (3.149 / 169) dan 17,2 kali lebih cepat (112,44 / 6,53).
- Memori manual di T = 2.048 sekitar 8 kali satu tabel bf16 (3.149 MB dan 384 MB), karena cara manual membuat beberapa tabel T × T sekaligus: skor bf16, mask, softmax fp32, hasil softmax bf16, dan gradient-nya (Perkiraan, dari kode `attn_manual`).
- Waktu flash tetap ∝ T²: di T besar naik sekitar 3,4× setiap T digandakan (75,10 / 21,86). FlashAttention tetap menghitung semua skor; yang dihindari hanya penyimpanannya.
- Di T = 4.096, manual butuh 4.085,59 ms, 36 kali lebih lambat dari T = 2.048, padahal seharusnya sekitar 4 kali. Memori yang dibutuhkan 12.448 MB, dua kali VRAM laptop ini. Penjelasannya ada di peringatan "Kehabisan VRAM tidak selalu error".

!!! warning "Kehabisan VRAM tidak selalu error"
    Bagaimana 12 GB bisa berjalan di GPU 6 GB? Dugaan kami (Perkiraan): lab ini berjalan di WSL2, yang memakai driver NVIDIA di Windows. Driver itu punya fitur *CUDA Sysmem Fallback*: kalau VRAM penuh, sebagian data dititipkan ke RAM sistem (di Task Manager disebut *shared GPU memory*). Program tidak error, tetapi data bolak-balik lewat PCIe sehingga waktunya melonjak. Di T = 8.192, permintaan 12 GB sekaligus melewati batas itu dan barulah muncul OOM.

    Saat training, gejala ini terlihat sebagai training yang diam-diam menjadi sangat lambat. Fitur ini bisa dimatikan di NVIDIA Control Panel, bagian Manage 3D Settings, dengan mengubah *CUDA - Sysmem Fallback Policy* menjadi *Prefer No Sysmem Fallback*, supaya program langsung OOM. Di server Linux tanpa Windows fitur ini tidak ada: melebihi VRAM berarti OOM.

??? example "Kode Langkah 1: cek hasil manual dan flash sama"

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


**Cek exact (Terukur).** Dengan q, k, v acak `[2, 6, 1024, 64]`, selisih terbesar terhadap manual fp32 adalah 1,2 × 10⁻² untuk manual bf16 dan 7,7 × 10⁻³ untuk flash bf16; selisih manual bf16 dengan flash bf16 1,6 × 10⁻².

**Cara membaca hasil:** bf16 hanya menyimpan sekitar 3 digit, jadi selisih sekitar 10⁻² adalah tingkat rounding bf16. Flash sedikit lebih dekat ke fp32; penjelasan yang umum adalah bahwa kernel FlashAttention menjumlahkan dalam fp32 (Literatur, paper FlashAttention).

## Langkah 2: FlashAttention versi mini

Softmax satu baris membutuhkan dua angka dari seluruh baris: skor terbesar (supaya e^skor tidak terlalu besar untuk disimpan) dan jumlah semua e^skor (sebagai pembagi). Karena itu cara manual menunggu seluruh tabel T × T selesai. FlashAttention (Dao dkk., 2022) memakai tiga trik supaya tabel itu tidak pernah disimpan utuh:

1. **Tiling.** k dan v dipotong menjadi blok kecil, misalnya 64 token. Blok sekecil ini muat di SRAM. Satu blok diproses, hasilnya digabungkan, lalu blok itu dibuang.
2. **Online softmax.** Softmax dihitung sepotong demi sepotong dengan tiga nilai sementara: running max m (skor terbesar sejauh ini), l (jumlah e^(skor − m) sejauh ini), dan acc (jumlah e^(skor − m) × v sejauh ini). Hasil akhirnya acc / l.
3. **Recompute saat backward.** Skor dihitung ulang dari q dan k saat backward pass, karena menghitung ulang lebih murah daripada menulis dan membaca tabel T × T di VRAM.

**Kenapa online softmax benar.** Kalau di tengah jalan m naik dari m_lama ke m_baru, setiap suku e^(s − m_lama) yang sudah dijumlahkan cukup dikalikan faktor koreksi e^(m_lama − m_baru), karena e^(s − m_lama) × e^(m_lama − m_baru) = e^(s − m_baru). Contoh dengan skor 1 dan 2 di blok pertama, lalu 3 di blok kedua (Rumus):

| Tahap | m | Faktor koreksi | l |
|---|---|---|---|
| blok 1: skor 1, 2 | 2 | (belum ada) | e^(1 − 2) + e^(2 − 2) = 0,368 + 1 = 1,368 |
| blok 2: skor 3 | 3 | e^(2 − 3) = 0,368 | 1,368 × 0,368 + e^(3 − 3) = 0,503 + 1 = 1,503 |
| langsung, tanpa blok | 3 | | e^(1 − 3) + e^(2 − 3) + e^(3 − 3) = 0,135 + 0,368 + 1 = 1,503 |

Kedua cara memberi l = 1,503.

<div class="viz" data-viz="flash"></div>

**Eksperimen 1: online softmax untuk satu baris.** Satu baris berisi 12 skor acak dan 12 vektor v berisi 3 angka dibaca per blok berisi 4 skor, lalu `acc / l` dibandingkan dengan `softmax(skor) @ nilai`.

??? example "Kode Langkah 2: online softmax untuk satu baris"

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


**Hasil (Terukur):**

| Blok | m (running max) | Faktor koreksi | l |
|---|---|---|---|
| 0 | 3,082 | 0,000 | 1,169 |
| 1 | 3,082 | 1,000 | 1,525 |
| 2 | 3,082 | 1,000 | 1,636 |

Cara biasa dan cara online sama-sama memberi `[0.6585 0.15128 0.81671]`, dan `torch.allclose` mencetak `True`. Di blok 0 faktor koreksinya 0 karena m awal −∞, sedangkan l dan acc awal memang 0. Di blok 1 dan 2 faktornya 1,000 karena skor terbesar sudah ditemukan di blok 0. Kasus faktor di bawah 1 tidak muncul di run ini (lihat Latihan).

**Eksperimen 2: `flash_mini`.** Fungsi `flash_mini(q, k, v, blok=64)` menerapkan online softmax ke 64 baris sekaligus untuk satu head: loop luar mengambil satu blok query, loop dalam mengambil blok key dan value yang berada di masa lalu atau di diagonal, blok diagonal diberi causal mask sebagian, dan blok yang seluruhnya di masa depan dilewati. Hasilnya dibandingkan dengan `attn_manual` dalam fp32.

??? example "Kode Langkah 2: flash_mini"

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


**Hasil (Terukur):**

| Pemeriksaan | Hasil |
|---|---|
| selisih terbesar dengan manual, T = 256 | 4,2 × 10⁻⁷ |
| selisih terbesar dengan manual, T = 1.024 | 8,3 × 10⁻⁷ |
| tabel skor terbesar yang dibuat, manual | `[1024, 1024]` = 1.048.576 angka |
| tabel skor terbesar yang dibuat, `flash_mini` | `[64, 64]` = 4.096 angka, 256 kali lebih kecil |
| blok yang dihitung | 136 dari 256 (53%) |
| waktu, `flash_mini` dalam Python | 24,94 ms |
| waktu, FlashAttention asli (kernel CUDA) | 0,080 ms |

**Cara membaca hasil:**

- Tabel terbesar selalu 64 × 64, berapa pun T-nya, jadi memori kerja tidak bergantung pada T.
- Untuk T = 1.024 ada 16 blok per sisi, jadi 16 × 16 = 256 blok. Yang dihitung hanya segitiga bawah termasuk diagonal: 16 × 17 / 2 = 136 blok (Rumus). Cara manual menghitung semua 256 blok lalu membuang separuhnya dengan mask. Causal skip ini kemungkinan salah satu alasan flash lebih cepat di Langkah 1 (Perkiraan).
- `flash_mini` sekitar 312 kali lebih lambat dari kernel asli (24,94 / 0,080). Setiap operasi di loop Python menjadi kernel GPU kecil, sedangkan FlashAttention asli mengerjakan semuanya dalam satu fused kernel. `flash_mini` dibuat untuk memahami algoritmanya.

**Eksperimen 3: kenapa masih ada selisih?** fp32 hanya menyimpan sekitar 7 digit, sehingga urutan penjumlahan ikut menentukan hasil. Contoh dalam fp32: (10⁸ + 1) − 10⁸ = 0, sedangkan (10⁸ − 10⁸) + 1 = 1. `flash_mini` menjumlahkan per blok lalu mengalikan dengan faktor koreksi, jadi urutannya berbeda dari manual. Kalau selisihnya hanya rounding, mengulang dalam fp64 harus menurunkannya ke sekitar 10⁻¹⁶.

??? example "Kode Langkah 2: cek dengan fp64"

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


**Hasil (Terukur):**

| Format | eps | Selisih terbesar | Selisih / eps |
|---|---|---|---|
| fp32 | 1,19 × 10⁻⁷ | 5,4 × 10⁻⁷ | sekitar 4,5 |
| fp64 | 2,22 × 10⁻¹⁶ | 6,7 × 10⁻¹⁶ | sekitar 3 |

**Cara membaca hasil:** di fp64 selisihnya turun sekitar 8,1 × 10⁸ kali. Di kedua format selisihnya hanya beberapa kali eps, jadi algoritma `flash_mini` exact. Selisih fp32 di sini (5,4 × 10⁻⁷) berbeda dari 8,3 × 10⁻⁷ di eksperimen 2 karena datanya dibuat ulang dengan seed yang diatur ulang.

**FlashAttention 1, 2, dan 3 (Literatur, dari paper masing-masing versi).** Ide dasarnya sama; yang berubah adalah pembagian kerja di GPU.

| | FlashAttention 1 (2022) | FlashAttention 2 (2023) | FlashAttention 3 (2024) |
|---|---|---|---|
| Loop luar | blok key dan value | blok query, seperti `flash_mini` | blok query |
| Paralel | per batch dan head | juga per blok query, sehingga GPU tetap penuh walaupun batch kecil | ditambah pemindahan data yang berjalan bersamaan dengan perhitungan |
| Speed menurut paper | 2–4 kali attention standar | sekitar 2 kali FlashAttention 1 | 1,5–2 kali FlashAttention 2, dan mendukung FP8 |
| GPU | umum | umum, termasuk Ampere dan Ada (RTX 4050) | khusus Hopper (H100, H200) |

Kita jarang perlu memilih versi sendiri: backend flash di PyTorch SDPA dan vLLM memakai versi terbaik yang didukung GPU.

## Langkah 3: KV cache

Saat generate, model membuat satu token, menambahkannya ke input, lalu menebak token berikutnya. Fungsi `generate` dari Modul 2A menjalankan forward pass untuk seluruh teks setiap kali satu token baru dibuat. Untuk teks 200 token, k dan v dihitung ulang untuk 200 token, padahal 199 di antaranya sama persis dengan saat token sebelumnya dibuat. Hasilnya sama karena causal mask: token lama tidak pernah melihat token baru.

**KV cache** menyimpan k dan v semua token yang sudah diproses, di setiap layer. Token baru cukup menghitung q, k, v miliknya sendiri, lalu melakukan attention ke semua k dan v di cache:

```text
tanpa cache:  [t0 t1 ... t199] -> forward 200 token -> t200
              [t0 t1 ... t200] -> forward 201 token -> t201     (pekerjaan makin besar)
pakai cache:  [t199] + cache(k, v token 0..198) -> forward 1 token -> t200
              [t200] + cache(k, v token 0..199) -> forward 1 token -> t201   (pekerjaan hampir tetap)
```

q tidak disimpan karena hanya dipakai oleh token itu sendiri. Generate dengan KV cache punya dua fase: **prefill** memproses seluruh prompt sekaligus dan mengisi cache, lalu **decode** membuat token baru satu per satu sambil membaca seluruh cache.

Decode cenderung memory-bound. Contoh dengan GPU lab ini: matmul bf16 terukur 21,2 TFLOPS di [Modul 0](modul0.md), dan bandwidth VRAM RTX 4050 Laptop menurut spesifikasi 192 GB/s (Literatur). Supaya Tensor Core tidak menganggur, setiap byte yang dibaca harus dipakai untuk sekitar 110 operasi (Perkiraan, 21,2 TFLOPS / 192 GB/s). Saat decode 1 token dengan batch 1, setiap weight bf16 (2 byte) hanya dipakai untuk 2 operasi (kali dan tambah), yaitu 1 operasi per byte (Rumus). GPU lebih banyak menunggu data. Teori lengkapnya ada di halaman [Attention saat inference](../teori/sistem.md).

<div class="viz" data-viz="kvcache"></div>

**Eksperimen 1: hasil untuk token lama tidak berubah.** Prompt "Pembangkit listrik tenaga uap adalah pembangkit yang" (16 token) dijalankan dua kali dalam fp32: sekali sendiri, sekali ditambah satu token. Selisih terbesar logits di posisi 0–15 adalah 1,0 × 10⁻⁵ (Terukur). Logits bernilai puluhan, jadi selisih itu hanya rounding, dan k, v token lama aman disimpan.

??? example "Kode Langkah 3: logits token lama tidak berubah"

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


**Eksperimen 2: generate tanpa dan dengan cache.** `generate_no_cache` mengulang forward seluruh teks; `generate_with_cache` melakukan prefill sekali lalu forward satu token untuk setiap token baru. Keduanya greedy, supaya hasilnya bisa dibandingkan token per token, dan membuat 240 token baru sehingga total teks 256 token. Di `forward_cache`, k disimpan setelah diputar RoPE, karena sudutnya hanya bergantung pada posisi token itu sendiri.

??? example "Kode Langkah 3: forward_cache dan generate tanpa dan dengan KV cache"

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


??? example "Kode Langkah 3: waktu per token"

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


**Hasil (Terukur):**

| Cara | Waktu untuk 240 token | Speed | Waktu token pertama | Waktu token terakhir |
|---|---|---|---|---|
| tanpa KV cache | 2,49 s | 96,3 tok/s | 2,43 ms | 16,02 ms |
| dengan KV cache | 0,82 s | 293,1 tok/s (3,0 kali) | 3,05 ms | 9,28 ms |

Token hasil kedua cara sama persis (`True`). Teks yang dihasilkan:

```text
Pembangkit listrik tenaga uap adalah pembangkit yang dilengkapi dengan pembangkit listrik tenaga uap.

Referensi

Tenaga kerja
<|eot|>
Microcladius corricus adalah spesies
```

**Cara membaca hasil:**

- KV cache membuat generate 3 kali lebih cepat dengan hasil yang identik; yang dihilangkan hanya pekerjaan berulang.
- Percepatannya hanya 3 kali karena model kecil dan teksnya pendek. Dugaan kami, sebagian besar waktu habis untuk biaya peluncuran kernel di setiap layer, yang tetap ada dengan atau tanpa cache (Perkiraan).
- Tanpa cache, waktu per token naik 6,6 kali (16,02 / 2,43). Dengan cache, waktu per token juga naik (3,05 ke 9,28 ms), karena cache makin panjang dan `torch.cat` menyalin ulang seluruh cache setiap token. PagedAttention di vLLM menghindari salinan ini dengan menyimpan cache dalam blok tetap.
- Setelah `<|eot|>`, model memulai artikel baru berpola "X adalah spesies", pola yang sangat banyak di Wikipedia bahasa Indonesia ([Modul 1](modul1.md)).

**Ukuran KV cache (Rumus).** Untuk setiap token, KV cache menyimpan k dan v (2) di setiap layer, untuk setiap head kv, masing-masing sepanjang head_dim:

$$\text{byte per token} = 2 \times \text{layer} \times \text{head kv} \times \text{head\_dim} \times \text{byte per angka}$$

Untuk model lab dalam bf16: 2 × 6 × 6 × 64 × 2 byte = 9.216 byte = 9 KB per token. Untuk Qwen3-4B (36 layer, 8 head kv, head_dim 128): 2 × 36 × 8 × 128 × 2 byte = 147.456 byte = 144 KB per token, dan untuk 32.768 token 4,5 GB (1 GB = 2³⁰ byte). Notebook membaca angka ini dari `config.json` di cache Hugging Face lokal, atau memakai angka cadangan yang sama kalau file tidak ada. Untuk model hybrid, hanya layer `full_attention` yang dihitung.

??? example "Kode Langkah 3: ukuran KV cache dari config"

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


| Model | Layer dengan KV cache | Head q | Head kv | head_dim | Per token | 4.096 token | 32.768 token |
|---|---|---|---|---|---|---|---|
| model lab | 6 | 6 | 6 | 64 | 9 KB | 0,04 GB | 0,28 GB |
| Qwen3-4B | 36 | 32 | 8 | 128 | 144 KB | 0,56 GB | 4,50 GB |
| Qwen3-4B seandainya MHA | 36 | 32 | 32 | 128 | 576 KB | 2,25 GB | 18,00 GB |
| Qwen3.5-4B (hybrid) | 8 | 16 | 4 | 256 | 32 KB | 0,12 GB | 1,00 GB |

**Cara membaca hasil:**

- Qwen3-4B di 32.768 token butuh 4,5 GB KV cache untuk satu pengguna. Delapan pengguna sekaligus butuh 36 GB, padahal weight model itu sekitar 8 GB (4 miliar parameter × 2 byte, Rumus). Di serving, ukuran KV cache yang menentukan berapa pengguna bisa dilayani bersamaan.
- Seandainya Qwen3-4B memakai MHA, KV cache-nya 18 GB per pengguna, 4 kali lebih besar. Qwen3-4B memakai GQA: 32 head q, 8 head kv. Ini topik Langkah 4.
- Qwen3.5-4B hanya punya 8 layer full attention menurut config-nya; layer lain memakai linear attention yang tidak menyimpan k dan v setiap token. Linear attention di luar cakupan modul ini.

## Langkah 4: MHA, GQA, dan MQA

Ukuran KV cache sebanding dengan jumlah head kv. Ide **GQA** (grouped-query attention): beberapa head q berbagi satu k dan v, sehingga KV cache mengecil tanpa mengurangi jumlah head q. Model lab punya 6 head q; yang diubah hanya `n_kv_head`, yang harus membagi habis 6 (pilihannya 6, 3, 2, atau 1):

```text
MHA   (n_kv_head = 6): q0 q1 q2 q3 q4 q5 -> k0 k1 k2 k3 k4 k5   (setiap head q punya k, v sendiri)
GQA-2 (n_kv_head = 2): q0 q1 q2 | q3 q4 q5 -> k0 | k1          (3 head q per head kv)
MQA   (n_kv_head = 1): q0 q1 q2 q3 q4 q5 -> k0                 (semua head q berbagi 1 head kv)
```

Sebagai perbandingan, Qwen3-4B punya 32 head q dan 8 head kv, jadi setiap 4 head q berbagi satu k dan v.

<div class="viz" data-viz="gqa"></div>

**Eksperimen.** Layer `c_attn` sekarang menghasilkan q (384 angka) ditambah k dan v (masing-masing `n_kv_head` × 64 angka): 1.152 angka untuk MHA, 640 untuk GQA-2, dan 512 untuk MQA. `attention_core` memanggil SDPA dengan `enable_gqa=True` kalau jumlah head kv berbeda dari head q. Dua cek dijalankan lebih dulu (Terukur): hasil `enable_gqa=True` identik dengan menyalin k, v ke setiap head dengan `repeat_interleave` (selisih 0,0), dan kelas baru dengan `n_kv_head=None` memberi val loss 2,9034 untuk checkpoint Modul 2B. Karena itu MHA tidak perlu di-train ulang. GQA-2 dan MQA lalu di-train 3.000 step dengan seed 42 dan setting yang sama persis dengan Modul 2B.

??? example "Kode Langkah 4: model dengan n_kv_head, cek A dan B"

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


??? example "Kode Langkah 4: parameter, ukuran KV cache, dan speed generate"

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


**Parameter dan ukuran KV cache (Rumus dan Terukur):**

| Varian | `n_kv_head` | Head q per head kv | Parameter | `c_attn` per layer | KV cache per token (bf16) | 32.768 token |
|---|---|---|---|---|---|---|
| MHA | 6 | 1 | 12.158.208 | 442.368 | 9,0 KB | 288 MB |
| GQA-3 | 3 | 2 | 11.273.472 | 294.912 | 4,5 KB | 144 MB |
| GQA-2 | 2 | 3 | 10.978.560 | 245.760 | 3,0 KB | 96 MB |
| MQA | 1 | 6 | 10.683.648 | 196.608 | 1,5 KB | 48 MB |

Saat generate dengan batch 16 dan model yang belum di-train, KV cache yang benar-benar terpakai (fp32, 16 sequence × 256 token) adalah 72,0 MB untuk MHA, 24,0 MB untuk GQA-2, dan 12,0 MB untuk MQA (Terukur). Angka MHA tepat sama dengan rumus: 16 × 256 × 6 layer × 2 × 6 head × 64 × 4 byte = 75.497.472 byte = 72 MB.

Speed generate di sel yang sama tidak bisa dipercaya untuk MHA. Output tersimpan memberi MHA 1.617 tok/s, GQA-2 5.190 tok/s, dan MQA 4.376 tok/s. Run sebelumnya (4 Desember) memberi 4.515, 5.284, dan 5.195 tok/s. MHA berbeda hampir 3 kali antar run; MHA diukur paling awal dengan warmup hanya 10 token, jadi kemungkinan angkanya terganggu biaya persiapan (Perkiraan). Yang bisa disimpulkan hanya bahwa GQA-2 tidak lebih lambat dari MHA.

??? example "Kode Langkah 4: training GQA-2 dan MQA"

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


??? example "Kode Langkah 4: tabel perbandingan"

    ```python
    # ── Tabel: MHA (Modul 2B) vs GQA-2 vs MQA ──
    mha = {"val_loss": 2.9034, "bpb": 1.2636, "tok_per_s": 105562, "peak_mb": 1491}    # results/modul2.csv baris rope
    print("varian | n_kv | parameter   | val_loss | bpb    | selisih vs MHA | training tok/s | KV cache/token")
    for nama, nkv, h in [("MHA", 6, mha), ("GQA-2", 2, hasil_attn["gqa2"]), ("MQA", 1, hasil_attn["mqa"])]:
        p = count_params(GPT(GPTConfig(n_kv_head=nkv)))
        print(f"{nama:6} | {nkv:4} | {p:11,} | {h['val_loss']:8.4f} | {h['bpb']:.4f} | {h['val_loss'] - mha['val_loss']:+14.4f} |"
              f" {h['tok_per_s']:14,} | {kv_per_token(6, nkv, 64) / 1024:7.1f} KB")
    ```


**Hasil training (Terukur):**

| Varian | `n_kv_head` | Parameter | val loss | bpb | Selisih dengan MHA | Speed training | Peak memory | KV cache per token |
|---|---|---|---|---|---|---|---|---|
| MHA (Modul 2B) | 6 | 12.158.208 | 2,9034 | 1,2636 | 0 | 105.562 tok/s | 1.491 MB | 9,0 KB |
| GQA-2 | 2 | 10.978.560 | 2,8961 | 1,2604 | −0,0073 | 116.795 tok/s | 1.315 MB | 3,0 KB |
| MQA | 1 | 10.683.648 | 2,8944 | 1,2597 | −0,0090 | 119.912 tok/s | 1.297 MB | 1,5 KB |

![Val loss varian attention: MHA, GQA, MQA, sliding window, hybrid, dan MHA dengan QK-norm](../assets/charts/modul3_kv.svg)

Grafik ini memuat val loss semua varian yang di-train di modul ini. Garis putus-putus adalah patokan MHA, dan titik di dalam pita abu-abu (±0,02) dianggap seri dengannya. QK-norm adalah tambahan di dalam attention, di sini diuji di atas MHA. Varian sliding window dibahas di Langkah 5 dan QK-norm di Langkah 6.

**Cara membaca hasil:**

- Selisih −0,0073 dan −0,0090 lebih kecil dari batas seri ±0,02, jadi dengan satu seed ketiganya seri. Hasil ini tidak berarti GQA atau MQA lebih baik.
- KV cache 3 kali (GQA-2) dan 6 kali (MQA) lebih kecil, dan parameter sekitar 10% lebih sedikit, tanpa kehilangan kualitas yang terukur.
- Dugaan kami, model ini terlalu kecil (6 head, `n_embd` 384) dan training-nya terlalu pendek untuk dibatasi oleh jumlah head kv (Perkiraan).
- Di model besar hasilnya bisa berbeda. Paper GQA (Ainslie dkk., 2023) melaporkan bahwa MQA mulai menurunkan kualitas dan kadang membuat training kurang stabil, sedangkan GQA hampir menyamai MHA (Literatur). Karena itu standar saat ini GQA: Llama 2 70B, Llama 3, Qwen3, dan Mistral 7B memakainya, sedangkan PaLM dan Falcon 7B memakai MQA (Literatur).
- Angka speed training MHA diukur di sesi Modul 2B, sedangkan GQA dan MQA di sesi Modul 3. Arahnya masuk akal (`c_attn` lebih kecil), tetapi besar selisihnya bisa dipengaruhi kondisi GPU.

## Langkah 5: sliding window

GQA memperkecil KV cache per token. Cara lain adalah membatasi berapa banyak token yang dilihat. Dengan **sliding window** berukuran W, setiap token hanya melihat W token terakhir, termasuk dirinya sendiri. Contoh kalimat 8 token dengan W = 3:

```text
token :  Pada  musim  2015  ,  Leganés  memperoleh  untuk  pertama
posisi:   0     1      2    3     4         5         6       7
```

| Token yang sedang diproses | Full attention melihat | Sliding window (W = 3) melihat |
|---|---|---|
| posisi 2 (`2015`) | posisi 0, 1, 2 | posisi 0, 1, 2 |
| posisi 5 (`memperoleh`) | posisi 0 sampai 5 (6 token) | posisi 3, 4, 5 |
| posisi 7 (`pertama`) | posisi 0 sampai 7 (8 token) | posisi 5, 6, 7; `Pada musim 2015` tidak terlihat |

Window-nya bergeser mengikuti token yang sedang diproses. Keuntungannya: KV cache berhenti tumbuh di W token, dan pekerjaan attention ∝ T × W, bukan T × T. Mistral 7B memakai W = 4.096 (Literatur); untuk teks 32.768 token, KV cache-nya cukup untuk 4.096 token, 8 kali lebih kecil (Rumus).

Kerugiannya: token di posisi 7 tidak bisa langsung melihat `Pada musim 2015`. Ada dua cara mengatasinya:

1. **Layer bertumpuk.** Di layer 1, token 5 melihat token 3–5 dan membawa informasinya; di layer 2, token 7 melihat token 5. Informasi bisa diteruskan mundur sejauh W token per layer. Dengan 6 layer dan W = 64, jangkauan maksimalnya 6 × 64 = 384 token (Rumus), tetapi seperti pesan berantai, makin jauh makin banyak informasi yang hilang.
2. **Hybrid.** Sebagian besar layer memakai sliding window (local layer), dan beberapa layer melihat semua token (global layer). Gemma 3 memakai 5 local layer untuk setiap 1 global layer (Literatur). Di lab ini versi kecilnya: layer 0–4 window 64, layer 5 full attention.

<div class="viz" data-viz="mask" data-mode="window"></div>

**Mask.** `window_mask(T, W)` membuat tabel T × T: token i boleh melihat token j kalau j ≤ i dan i − j < W. Untuk T = 8 dan W = 3 hasilnya pita diagonal selebar 3, dan baris 7 hanya berisi 1 di kolom 5, 6, dan 7 (Terukur). Mask buatan sendiri membuat PyTorch tidak bisa memakai backend flash, sama seperti ALiBi di Modul 2B, jadi di lab ini sliding window tidak mempercepat apa pun; yang diukur hanya kualitas. Kernel FlashAttention asli punya opsi `window_size` yang langsung melewati blok di luar window.

??? example "Kode Langkah 5: mask sliding window"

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


**Eksperimen 1: window pada model yang di-train tanpa window.** Model RoPE Modul 2B di-train dengan full attention. Kalau saat evaluasi model itu dipaksa hanya melihat W token terakhir, kenaikan val loss menunjukkan seberapa banyak model memakai token yang lebih jauh dari W.

??? example "Kode Langkah 5: window pada model yang di-train tanpa window"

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


**Hasil (Terukur):**

| W | val loss | Selisih dengan tanpa window |
|---|---|---|
| 8 | 3,4648 | +0,5614 |
| 16 | 3,2530 | +0,3496 |
| 32 | 3,0921 | +0,1887 |
| 64 | 2,9770 | +0,0736 |
| 128 | 2,9182 | +0,0148 |
| tanpa window (256) | 2,9034 | 0 |

**Cara membaca hasil:** setiap kali W digandakan, kenaikan loss turun sekitar setengahnya atau lebih. Dengan W = 128 (setengah context length), loss hanya naik 0,015: hampir semua informasi yang dipakai model ada di 128 token terakhir. Ini sejalan dengan Modul 2B: loss di posisi 100 adalah 2,947 dan di posisi 255 adalah 2,901 (Terukur di Modul 2B), jadi konteks tambahan dari token ke-100 sampai 255 hanya menurunkan loss 0,05.

**Eksperimen 2: training dengan window dari awal.** Dua model di-train 3.000 step dengan seed 42 dan setting Modul 2B: `window64` (semua layer memakai window 64) dan `hybrid64` (layer 0–4 window 64, layer 5 global).

??? example "Kode Langkah 5: training window64 dan hybrid64"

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


??? example "Kode Langkah 5: tabel perbandingan"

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


**Hasil (Terukur):**

| Varian | val loss | bpb | Selisih dengan full | Speed training | Peak memory |
|---|---|---|---|---|---|
| full attention (RoPE MHA, Modul 2B) | 2,9034 | 1,2636 | 0 | 105.562 tok/s | 1.491 MB |
| window 64, semua layer | 2,9594 | 1,288 | +0,0560 | 97.794 tok/s | 1.367 MB |
| hybrid (5 layer window 64 + 1 layer full) | 2,9016 | 1,263 | −0,0018 | 96.297 tok/s | 1.371 MB |

Window 64 tanpa training (eksperimen 1) memberi 2,9770; dengan training dari awal 2,9594, membaik 0,0176.

**Cara membaca hasil:**

- Window 64 di semua layer menaikkan loss 0,056, di atas batas seri ±0,02. Training dari awal dengan window hanya mengurangi kerugian ini sedikit.
- Hybrid memberi 2,9016, praktis sama dengan full attention. Satu global layer dari enam sudah cukup untuk menghilangkan kerugian window. Ini sejalan dengan Gemma 3 dan gpt-oss yang mencampur local layer dan global layer (Literatur).
- Speed training 7–9% lebih rendah dari full attention (97.794 / 105.562 = 0,93; 96.297 / 105.562 = 0,91) karena mask buatan sendiri memakai kernel selain flash. Angka full attention berasal dari sesi Modul 2B.

**KV cache per sequence (Rumus).** Satu token di satu layer model lab memakai 2 × 6 head × 64 × 2 byte = 1.536 byte = 1,5 KB dalam bf16.

| Context length | Full | Window 64 | Hybrid |
|---|---|---|---|
| 256 token (training di lab ini) | 256 × 6 × 1,5 KB = 2,25 MB | 64 × 6 × 1,5 KB = 0,56 MB (−75%) | (64 × 5 + 256) × 1,5 KB = 0,84 MB (−62%) |
| 32.768 token (model lab, seandainya) | 288 MB | 0,56 MB (tetap) | (64 × 5 + 32.768) × 1,5 KB = 48,5 MB (−83%) |
| Qwen3-4B, 32.768 token, W = 4.096, hybrid 5:1 (30 local + 6 global layer) | 4,5 GB | 0,56 GB (−88%) | 1,22 GB (−73%) |

Dengan window murni, memori berhenti tumbuh setelah W token. Dengan hybrid, memori tetap tumbuh, tetapi hanya di global layer.

**Pekerjaan attention (Rumus).** Untuk T = 256 dan W = 64: full attention menghitung 256 × 257 / 2 = 32.896 pasangan token; window menghitung 64 × 65 / 2 + (256 − 64) × 64 = 14.368 pasangan, 44% dari full. Untuk T = 32.768 dan W = 4.096: window 125.831.168 pasangan dan full 536.887.296 pasangan, jadi window hanya 23% dari full. Penghematan ini baru terasa dengan kernel yang melewati blok di luar window (FlashAttention dengan `window_size`, atau vLLM).

## Langkah 6: QK-norm

Skor attention adalah q · k / √64. Selama training, panjang vektor q dan k bisa terus membesar, terutama kalau learning rate besar. Skor ikut membesar, dan softmax menjadi hampir one-hot: hampir seluruh bobot jatuh ke satu token. Dalam keadaan ini gradient attention menjadi hampir 0 atau sangat besar, dan training bisa mengalami loss spike atau loss tertahan tinggi.

**QK-norm** menormalkan q dan k setiap head dengan **RMSNorm** sebelum skor dihitung. RMSNorm membagi vektor x dengan √(rata-rata x²), lalu mengalikannya dengan gamma (64 angka yang ikut di-train, awalnya 1). Setelah dibagi, rata-rata kuadrat elemennya 1, jadi panjang vektor 64 angka menjadi √64 = 8. Dengan panjang q dan k masing-masing 8, nilai mutlak skor paling besar 8 × 8 / √64 = 8 (Rumus).

```text
tanpa QK-norm:  q, k dari c_attn(x)            -> RoPE -> skor
dengan QK-norm: q, k dari c_attn(x) -> RMSNorm -> RoPE -> skor
```

QK-norm dipakai OLMo 2, Qwen3, dan Gemma 3 (Literatur). Biayanya 6 layer × 2 (q dan k) × 64 gamma = 768 parameter tambahan (Rumus). Rumus normalisasi sendiri dibahas lengkap di [Modul 4](modul4.md).

<div class="viz" data-viz="qknorm"></div>

??? example "Kode Langkah 6: attention dengan opsi QK-norm"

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


**Cek (Terukur).** Parameter model naik dari 12.158.208 menjadi 12.158.976 (+768). Checkpoint Modul 2B yang dimuat dengan kelas baru tetap memberi val loss 2,9034. Empat vektor q acak dengan panjang 0,7; 7,9; 72,3; dan 918,5 semuanya menjadi panjang 8 setelah RMSNorm.

**Eksperimen 1: stress test learning rate tinggi.** Di model kecil dengan learning rate normal (1e-3 = 0,001), training sudah stabil, jadi masalahnya harus dipancing. Empat training pendek dijalankan: tanpa dan dengan QK-norm, masing-masing di lr maksimal 0,01 dan 0,03 (10 dan 30 kali normal), 1.000 step dengan warmup 100 step lalu cosine turun ke lr / 10, seed 42. Di akhir setiap run, fungsi `measure_max_logit` mencatat skor maks di setiap layer pada 8 chunk pertama data validasi.

Sebelum menjalankan, kami memperkirakan skor maks tanpa QK-norm akan "puluhan" dan dengan QK-norm di bawah 10–20, sedangkan model normal sekitar 5–20 per layer (Perkiraan).

??? example "Kode Langkah 6: measure_max_logit dan stress test"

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


??? example "Kode Langkah 6: tabel, grafik, dan skor maks model patokan"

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


**Hasil (Terukur, seed 42, 1.000 step):**

| lr | QK-norm | val loss akhir | Skor maks | grad_norm di step 250–999 | Speed training | Peak memory |
|---|---|---|---|---|---|---|
| 0,01 | tidak | 4,9864 | 5.907,9 | 0,73–1,46 | 88.078 tok/s | 1.393 MB |
| 0,01 | ya | 3,7534 | 16,8 | 0,15–0,17 | 78.025 tok/s | 1.541 MB |
| 0,03 | tidak | 5,9127 | 44.160,6 | 0,93–2,39 | 87.652 tok/s | 1.394 MB |
| 0,03 | ya | 3,7923 | 19,5 | 0,11–0,33 | 79.034 tok/s | 1.541 MB |

Patokan, model RoPE Modul 2B (lr 1e-3, tanpa QK-norm), skor maks per layer: 12,3; 36,1; 37,6; 20,7; 39,6; 22,2.

![Stress test learning rate tinggi](../assets/charts/modul3_qknorm.svg)

**Cara membaca hasil:**

- Tidak ada `nan` di keempat run. Tanpa QK-norm, loss tidak meledak, tetapi tertahan tinggi: 4,99 di lr 0,01 dan 5,91 di lr 0,03. Dengan QK-norm, kedua learning rate berakhir di 3,75–3,79. Angka ini setelah 1.000 step, jadi wajar masih di atas hasil 3.000 step di learning rate normal (2,90).
- Arah perkiraan benar, tetapi skalanya jauh meleset. Tanpa QK-norm, skor maks mencapai ribuan sampai puluhan ribu. Dengan skor sebesar itu softmax praktis one-hot: setiap token hanya melihat satu token lain, sehingga loss tertahan tinggi.
- Perkiraan untuk model normal juga terlalu kecil: skor maksnya sampai 39,6.
- Dengan QK-norm, skor maks 16,8–19,5. Angka ini di atas batas 8 karena gamma di `q_norm` dan `k_norm` ikut di-train dan membesar. grad_norm dengan QK-norm sekitar 10 kali lebih kecil dan jauh lebih rata.

**Eksperimen 2: training penuh di learning rate normal.** QK-norm baru layak dipakai kalau tidak menurunkan kualitas di kondisi normal. Model dengan QK-norm di-train 3.000 step, lr 1e-3, seed 42, setting yang sama dengan Modul 2B. Perkiraan kami sebelum menjalankan: seri dengan 2,9034 (Perkiraan).

??? example "Kode Langkah 6: training penuh dengan QK-norm"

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


**Hasil (Terukur):**

| | Tanpa QK-norm | Dengan QK-norm |
|---|---|---|
| val loss, lr 1e-3, 3.000 step | 2,9034 (Modul 2B) | 2,8557 (−0,0477) |
| bpb | 1,2636 | 1,2428 |
| skor maks per layer, lr 1e-3 | 12,3 sampai 39,6 | 10,0 sampai 12,4 |
| speed training (sesi yang sama, run lr tinggi) | sekitar 88.000 tok/s | sekitar 79.000 tok/s (−10%) |
| peak memory (sesi yang sama, run lr tinggi) | 1.393 MB | 1.541 MB (+148 MB) |
| parameter tambahan | | +768 |

**Cara membaca hasil:**

- Perkiraan "seri" ternyata salah: QK-norm lebih baik 0,048, di atas batas ±0,02. Karena baru satu seed, kesimpulan yang aman adalah "tidak lebih buruk, kemungkinan sedikit lebih baik". Untuk menyatakannya lebih baik perlu 2–3 seed tambahan.
- Run penuh ini berjalan 79.790 tok/s dengan peak memory 1.540 MB. Angka MHA 105.562 tok/s berasal dari sesi Modul 2B, jadi tidak adil dibandingkan langsung. Pembanding yang adil adalah run lr tinggi di eksperimen 1, yang berjalan di sesi yang sama: speed turun sekitar 10%. Penyebabnya, `nn.RMSNorm` dijalankan sebagai kernel terpisah untuk q dan k di setiap layer; di training skala besar operasi ini biasanya digabung dalam fused kernel (Perkiraan).
- Peak memory naik 148 MB karena RMSNorm menyimpan activation tambahan untuk backward pass.

## Ringkasan

Semua hasil dari model lab 12,2 juta parameter, RoPE, context length 256, 3.000 step, satu seed.

1. **FlashAttention mengubah memori attention dari ∝ T² menjadi ∝ T.** Di T = 2.048, manual 112,44 ms dan 3.149 MB, flash 6,53 ms dan 169 MB (17,2 kali lebih cepat, 18,6 kali lebih hemat). Manual di T = 4.096 berjalan 36 kali lebih lambat (dugaan: sysmem fallback) dan OOM di T = 8.192.
2. **FlashAttention exact.** Versi mini kita berbeda dari manual 5,4 × 10⁻⁷ dalam fp32 dan 6,7 × 10⁻¹⁶ dalam fp64, dan hanya menghitung 136 dari 256 blok di T = 1.024.
3. **KV cache membuat generate 3,0 kali lebih cepat** (96,3 menjadi 293,1 tok/s) dengan token yang sama persis. Biayanya memori: Qwen3-4B butuh 4,5 GB per pengguna di 32.768 token (Rumus).
4. **GQA dan MQA memperkecil KV cache 3 dan 6 kali tanpa kerugian kualitas yang terukur:** val loss 2,8961 dan 2,8944, seri dengan MHA 2,9034.
5. **Sliding window di semua layer merugikan, hybrid tidak:** window 64 memberi 2,9594 (+0,056), hybrid 2,9016.
6. **QK-norm mengunci skala skor attention.** Di lr 0,03, val loss 3,7923 dengan QK-norm dan 5,9127 tanpa, dengan skor maks 19,5 dan 44.160,6. Di lr normal 2,8557, tidak lebih buruk dari 2,9034, dengan biaya 768 parameter dan sekitar 10% speed tanpa fused kernel.

**Rekomendasi untuk membangun model sendiri:**

| Komponen | Rekomendasi | Alasan |
|---|---|---|
| Kernel attention | FlashAttention lewat PyTorch SDPA saat training, vLLM saat serving | exact, dan wajib untuk context length panjang (Langkah 1 dan 2) |
| Head kv | GQA dengan 4–8 head q per head kv | KV cache 4–8 kali lebih kecil tanpa kerugian kualitas yang terukur (Langkah 4); dipakai Llama 3 dan Qwen3 (Literatur) |
| Context length panjang | mulai dengan full attention; pakai hybrid local dan global kalau KV cache menjadi masalah | hybrid setara full di lab ini, dengan KV cache jauh lebih kecil (Langkah 5) |
| Stabilitas training | QK-norm | murah, dan training tetap berjalan di lr 30 kali normal (Langkah 6); dipakai OLMo 2, Qwen3, Gemma 3 (Literatur) |
| Serving | vLLM (PagedAttention dan KV cache) | ukuran KV cache menentukan jumlah pengguna per GPU (Langkah 3) |

!!! note "Batasan"
    Model kecil dan satu seed, jadi efek GQA, MQA, dan QK-norm di model besar bisa berbeda. Sliding window memakai mask buatan sendiri, sehingga speed-nya di lab ini lebih lambat daripada di produksi. Speed training MHA diukur di sesi Modul 2B, jadi biaya QK-norm dibandingkan dalam satu sesi. Speed generate MHA di Langkah 4 (1.617 tok/s) kemungkinan anomali warmup dan tidak dipakai untuk kesimpulan.

## Latihan

1. Hitung ukuran satu tabel skor bf16 berbentuk `[B, h, T, T]` untuk B = 4, h = 8, dan T = 4.096.
2. Di Langkah 1, memori FlashAttention ∝ T, tetapi waktunya tetap ∝ T². Kenapa?
3. Di Langkah 2, faktor koreksi bernilai 1,000 di blok 1 dan blok 2. Apa artinya tentang letak skor terbesar, dan bagaimana cara melihat faktor koreksi di bawah 1?
4. Hitung KV cache per token (bf16) untuk model dengan 32 layer, 32 head q, 8 head kv, dan head_dim 128. Berapa KV cache untuk 8.192 token?
5. GQA-2 memberi val loss 2,8961 dan MHA 2,9034. Bolehkah kita menyimpulkan GQA-2 lebih baik? Apa yang perlu dilakukan untuk memastikannya?

<details>
<summary>Jawaban</summary>

1. 4 × 8 × 4.096 × 4.096 = 536.870.912 angka; × 2 byte = 1.073.741.824 byte = 1.024 MB = 1 GB.
2. FlashAttention tetap menghitung setiap skor q · k; jumlah skor tetap T × T, jadi pekerjaannya ∝ T². Yang dihindari hanya penyimpanan tabel T × T di VRAM. Memori yang tersisa adalah q, k, v, output, dan gradient-nya, yang semuanya ∝ T.
3. Skor terbesar (3,082) sudah berada di blok 0, sehingga running max tidak pernah naik lagi dan faktor koreksi e^(m_lama − m_baru) = e⁰ = 1. Untuk melihat faktor di bawah 1, ganti seed di `set_seed(0)` pada sel online softmax sampai skor terbesar berada di blok 1 atau 2, atau urutkan `skor` dari kecil ke besar sebelum loop.
4. 2 × 32 × 8 × 128 × 2 byte = 131.072 byte = 128 KB per token. Untuk 8.192 token: 131.072 × 8.192 = 1.073.741.824 byte = 1 GB.
5. Belum boleh. Selisihnya 0,0073, lebih kecil dari batas ±0,02, dan setiap varian baru dijalankan dengan satu seed. Jalankan MHA dan GQA-2 dengan 2–3 seed, lalu bandingkan selisih rata-ratanya dengan variasi antar seed.

</details>

## Bacaan lanjutan

| Bacaan | Bagian yang relevan | Kenapa direkomendasikan |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Bab 3, *Coding attention mechanisms*: self-attention, causal mask, multi-head attention | membangun attention secara bertahap dengan PyTorch; dasar sebelum Langkah 1 |
| Jay Alammar dan Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Bab 3, *Looking Inside Large Language Models*: KV cache dan perbaikan attention, termasuk grouped-query attention dan FlashAttention | penjelasan visual yang jelas tentang attention dan KV cache |
| Chip Huyen, *AI Engineering*, O'Reilly, 2025 | bab tentang inference optimization: KV cache dan optimasi mekanisme attention | menjelaskan kenapa KV cache menentukan biaya serving, dari sudut pandang pemakai model |
| Stas Bekman, *Machine Learning Engineering Open Book*, gratis di [github.com/stas00/ml-engineering](https://github.com/stas00/ml-engineering) | bagian tentang inference dan training stability | catatan praktis dari pengalaman men-train dan menjalankan LLM besar |
| Dokumentasi PyTorch, [`torch.nn.functional.scaled_dot_product_attention`](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | argumen `is_causal`, `attn_mask`, `enable_gqa`, dan pemilihan backend | sumber resmi untuk fungsi SDPA yang dipakai di seluruh modul |
| Halaman teori [Attention saat inference](../teori/sistem.md) | roofline, prefill dan decode, KV cache, GQA dan MLA, FlashAttention, PagedAttention | lanjutan langsung dari Langkah 3 dan 4 |
| Tri Dao dkk., *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*, 2022, [arXiv:2205.14135](https://arxiv.org/abs/2205.14135) | algoritma (tiling, recompute) dan penjelasan HBM dan SRAM | sumber asli FlashAttention; gambar hierarki memorinya membantu memahami Langkah 2 |
| Tri Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, 2023, [arXiv:2307.08691](https://arxiv.org/abs/2307.08691) | urutan loop dan pembagian kerja | perbedaan versi 1 dan 2 |
| Jay Shah dkk., *FlashAttention-3*, 2024, [arXiv:2407.08608](https://arxiv.org/abs/2407.08608) | fitur khusus GPU Hopper dan FP8 | untuk yang memakai GPU H100 |
| Maxim Milakov dan Natalia Gimelshein, *Online normalizer calculation for softmax*, 2018, [arXiv:1805.02867](https://arxiv.org/abs/1805.02867) | rumus online softmax | sumber asli trik faktor koreksi; pendek |
| Noam Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*, 2019, [arXiv:1911.02150](https://arxiv.org/abs/1911.02150) | multi-query attention dan analisis biaya decode | sumber asli MQA |
| Joshua Ainslie dkk., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, 2023, [arXiv:2305.13245](https://arxiv.org/abs/2305.13245) | perbandingan kualitas dan speed MHA, GQA, MQA | sumber asli GQA dan klaim kualitas di Langkah 4 |
| Woosuk Kwon dkk., *Efficient Memory Management for Large Language Model Serving with PagedAttention*, 2023, [arXiv:2309.06180](https://arxiv.org/abs/2309.06180) | pemborosan memori KV cache dan solusi blok | sumber asli PagedAttention dan vLLM |
| Albert Jiang dkk., *Mistral 7B*, 2023, [arXiv:2310.06825](https://arxiv.org/abs/2310.06825) | sliding window attention | contoh nyata sliding window di Langkah 5 |
| Team OLMo, *2 OLMo 2 Furious*, 2025, [arXiv:2501.00656](https://arxiv.org/abs/2501.00656) | stabilitas training, termasuk QK-norm | pengaruh QK-norm pada stabilitas training model terbuka |
| Mostafa Dehghani dkk., *Scaling Vision Transformers to 22 Billion Parameters*, 2023, [arXiv:2302.05442](https://arxiv.org/abs/2302.05442) | skor attention yang membesar tanpa batas dan normalisasi q, k | salah satu sumber awal QK-norm untuk model besar |

## Unduh

- [Notebook Modul 3 (.ipynb)](../downloads/modul3.ipynb), tanpa output.
- Prasyarat: jalankan [Modul 1](modul1.md), [Modul 2A](modul2a.md), dan [Modul 2B](modul2b.md) lebih dulu. Notebook ini memakai `tokenizer/bpe_idwiki_4000.json`, `data/*.bin`, `data/meta.json`, dan `ckpt/modul2_rope.pt`. Hasil dicatat ke `results/modul3.csv`, `results/modul3_biaya.csv`, dan `results/modul3_qknorm.csv`; checkpoint baru disimpan sebagai `ckpt/modul3_*.pt`.
- Paket: `torch` versi CUDA yang sudah punya argumen `enable_gqa` di `F.scaled_dot_product_attention` (lab ini memakai 2.14.0+cu130), `numpy`, `pandas`, `matplotlib`, `regex`.
- Waktu di RTX 4050 Laptop: 9 run training, 3,5 + 3,4 + 4,2 + 4,3 + 1,6 + 1,7 + 1,6 + 1,7 + 5,1 = 27,1 menit (Terukur), ditambah sekitar satu menit benchmark di Langkah 1.
- Tabel ukuran KV cache membaca `config.json` Qwen3-4B dan Qwen3.5-4B dari cache Hugging Face kalau ada; kalau tidak ada, notebook memakai angka resmi yang ditulis di kodenya.
- Langkah 1 sengaja mendorong GPU sampai kehabisan memori. Di Windows dengan WSL2, langkah ini bisa membuat sistem lambat sementara.
- Jalankan sel dari atas ke bawah. Beberapa langkah mendefinisikan ulang `attention_core` dan kelas model; kalau kernel di-restart, mulai lagi dari Langkah 0.

Penulis: M Farhan Tandia · Lisensi CC BY 4.0
