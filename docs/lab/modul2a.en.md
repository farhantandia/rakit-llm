---
icon: lucide/cpu
---

# Module 2A · A first mini GPT

A **language model** is a program that takes a piece of text and gives a probability to every possible next token. A token is a unit of text produced by the tokenizer: a word, part of a word, or a punctuation mark. For example, given the Indonesian text "Pembangkit listrik tenaga" ("power plant driven by"), a good model gives a high probability to the token `" uap"` ("steam") and a very low probability to the token `" kucing"` ("cat"). This task is called **next-token prediction**. If we repeat the guess (guess one token, append it to the text, guess again), the model can write long text.

**GPT** (Generative Pre-trained Transformer) is a family of language models from OpenAI. Generative because the model produces text, pre-trained because the model is first trained on a large amount of text, and Transformer is the name of the architecture (Vaswani et al., 2017). Public models such as Llama and Qwen use the same basic layout with small variations.

In [Module 1](modul1.md) we built a BPE tokenizer vocabulary of 4,000 tokens from Indonesian Wikipedia. In this module we use that tokenizer to build a small GPT from scratch and train it until it can write sentences of its own. Our model has 12.3 million parameters, about a tenth of GPT-2 small (124 million parameters, Literature). Every later module starts from this model: [Module 2B](modul2b.md) changes how the model knows the order of tokens and compares the result with the model in this module.

```mermaid
flowchart LR
  T[text] --> K[tokenizer<br/>Module 1] --> E[embedding<br/>token + position]
  E --> B["6 × Block<br/>(attention + MLP)"] --> L[final LayerNorm] --> H[lm_head] --> P[next-token probabilities]
  style B fill:#3f51b5,color:#fff
```

## Goals

After this module we can:

1. Turn the Indonesian Wikipedia corpus into a sequence of token ids, including an end-of-article token, and save it to a file.
2. Build a batch of inputs and targets, and explain why one chunk of 256 tokens is 256 next-token questions at once.
3. Write token embeddings, position embeddings, and causal self-attention ourselves, then extend them to multi-head attention.
4. Assemble MLP, LayerNorm, and residual connections into one Block, stack 6 Blocks into a `GPT` class, and count its parameters.
5. Explain cross-entropy loss and check that the loss of an untrained model is close to ln(4,001) = 8.29.
6. Train the model for 3,000 steps with AdamW, a warmup then cosine learning rate, gradient clipping, and bf16.
7. Measure the result with validation loss and bits per byte, and compare it with a unigram model, gzip, and xz.
8. Make the model write text, and check whether the embeddings of similar words move close together after training.

## Why it matters

Almost every LLM in use today is built from the same components as this small model: embeddings, attention, MLP, LayerNorm, residual connections, and training with AdamW. The differences are mainly size and a few replacement components. Llama and Qwen, for example, use RoPE for position, RMSNorm for normalization, and SwiGLU in the MLP (Literature). Once we have built a small version ourselves, terms from papers and model documentation such as "head", "residual stream", or "weight tying" become concrete, because we have seen the numbers and the tensor shapes.

Module 2B and [Module 3](modul3.md) reuse the `GPT` class, the `train_model` function, and the `evaluate` function from this module. Each experiment there changes one component only, so the val loss of 2.993 from this module is the baseline for comparison.

## Prerequisites

- **Knowledge:** basic Python and PyTorch: tensors, the `@` operator for matrix multiplication, `nn.Module`, and `nn.Linear`. From mathematics, matrix multiplication and the dot product are enough (multiply the numbers at the same position in two vectors, then add them up). Background theory is on the [Transformer foundations](../teori/fondasi.md) page.
- **From [Module 0](modul0.md):** the measuring tools `bench`, `mem_mb`, `peak_mb`, `set_seed`, and `log_result`, and an understanding of the bf16 format. The code is copied at the start of the notebook, so Module 0 does not need to be run again.
- **From [Module 1](modul1.md):** the tokenizer file `tokenizer/bpe_idwiki_4000.json`, containing the text-splitting rule (regex) and the list of 3,744 BPE merges.
- **To run the notebook:** an NVIDIA GPU with CUDA and bf16 support, Wikipedia data from `prepare_data.py`, and the Python packages listed in the Download section. GPU peak memory during training is 1,313 MB (Measured).

## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 1 | How does Wikipedia text become training data? | 84,984,943 train tokens and 872,246 validation tokens, 2 bytes per token, train file 162 MB |
| 2 | How do we build practice questions for the model? | one batch of 32 × 256 holds 8,192 next-token questions; `get_batch` takes 3.58 ms |
| 3 | How does a token take information from earlier tokens? | causal self-attention with 6 heads, 589,824 parameters; the flash path takes 4.70 ms versus 8.14 ms manual |
| 4 | How are all components assembled into a full GPT? | 12,256,512 parameters; initial loss 8.334, close to ln(4,001) = 8.294; bf16 is 3.0 times faster than fp32 |
| 5 | How do we train, measure, and use the model? | 3,000 steps in 3.6 minutes; val loss 2.993 and bpb 1.303, better than xz (2.031) |

!!! note "Number labels"
    Every number carries a label for where it comes from: **Measured** (from running the notebook), **Formula** (computed from a formula), **Estimate** (a rough guess), and **Literature** (from a named paper, book, or documentation). The full explanation is on the [home page](../index.md).

## Glossary

Technical terms are written in English because that is how they appear in papers, code, and error messages. The table follows the order in which terms appear on this page.

| Term | Meaning | Example in this module |
|---|---|---|
| Language model | A model that gives a probability to every possible next token, given the preceding text. | mini GPT with 12.3 million parameters |
| Token | A unit of text from the tokenizer: a word, part of a word, a byte, or a punctuation mark. | `'Pemb'`, `' l'`, `'enaga'` |
| Tokenizer, BPE | A tokenizer splits text into tokens and turns them into ids. BPE (Byte Pair Encoding) builds the vocabulary by repeatedly merging the pair that most often appears side by side. | 3,744 merges from Module 1 |
| Vocabulary | The list of all tokens the tokenizer knows, each with a number. | 4,000 tokens plus 1 special token |
| Token id | The index of a token in the vocabulary. The number carries no meaning. | `' Pada'` is id 1025 |
| `encode`, `decode` | `encode` turns text into a list of ids; `decode` turns a list of ids back into text. | Step 1 |
| Lossless | `decode(encode(text))` gives back exactly the same text. | `lossless: True` |
| EOT (end of text) | A special token marking the end of an article, added outside the BPE vocabulary. | `<|eot|>`, id 4000 |
| Corpus, dataset | A corpus is a collection of raw text; a dataset is data prepared for training or evaluation. | 221,874 articles; `data/idwiki_train.bin` |
| Train data, validation data | Train data is used to change the weights. Validation data is held out and used only for measuring. | 99% and 1% of articles |
| memmap | Reading a file as if it were an array in RAM, while the content stays on disk and only the accessed part is read. | `np.memmap` |
| Chunk | A contiguous piece of the token sequence, T tokens long; one row of a batch. | 256 tokens |
| Context length | The maximum number of tokens the model can see at once. | `BLOCK_SIZE = 256` |
| Batch | A set of chunks processed together in one forward pass. | 32 chunks |
| Input and target | Input `x` is a chunk of tokens; target `y` is the same chunk shifted by one token, the answer for every position. | `xb`, `yb` |
| Epoch | One full pass over the train data. | 10,374 batches |
| Parameter, weight | A number inside the model that training changes. Weight is the common name for the matrix entries in `nn.Linear` and `nn.Embedding`. | 12,256,512 parameters |
| Embedding | A table with one vector for every token id (or every position). Taking a vector from the table is called a lookup. | `nn.Embedding(4001, 384)` |
| Cosine similarity | How closely two vectors point the same way: 1 means the same direction, 0 unrelated, −1 opposite. | Januari and Februari 0.854 after training |
| Learned positional embedding | A table with a vector for every position number, added to the token vector. Its content is trained. | `nn.Embedding(256, 384)` |
| Attention, self-attention | A mechanism that lets every token take a mix of information from other tokens in the same text, weighted by relevance. | Step 3 |
| Query, key, value (q, k, v) | Three vectors made from every token. Query: what information this token looks for. Key: what information it offers. Value: the content it gives if chosen. | `Wq`, `Wk`, `Wv` |
| Attention score | The dot product of the query of token *i* and the key of token *j*, divided by √`head_size`. | `skor[i, j]` |
| Causal mask | A lower-triangular matrix that stops a token from seeing later tokens; forbidden scores are replaced with −∞. | `torch.tril` |
| Softmax, attention weight | Softmax turns a row of scores into numbers ≥ 0 that sum to 1. The result is called the attention weight. | rows of `att` |
| One-hot | A row of numbers with one element equal to 1 and the rest 0. | softmax without the √64 divisor |
| Head, multi-head attention | One head is one small set of q, k, v. Multi-head attention runs several heads in parallel and concatenates the results. | 6 heads × 64 |
| Flash attention | Computing attention block by block so the T × T score matrix is never stored whole. Same result, faster and more memory-efficient. | `F.scaled_dot_product_attention` |
| MLP | Two `nn.Linear` layers with a non-linear function between them, applied to every token separately. | 384 → 1,536 → 384 |
| GELU, ReLU | Non-linear functions. ReLU turns negative numbers into 0; GELU curves smoothly around 0. | GELU(−0.5) = −0.154 |
| Activation | The intermediate result of each layer during the forward pass; stored to compute gradients. | `e`, 12 MB |
| LayerNorm | Per-token normalization: subtract the mean, divide by the standard deviation (std), then multiply by a trained `gamma`. | `nn.LayerNorm(384)` |
| Residual connection | The output of a sub-layer is added to its input (`x = x + f(x)`). The path `x` that keeps being added to is called the residual stream. | Step 4 |
| Pre-LN | A Block layout with LayerNorm before attention and MLP, inside the residual branch. | `x + attn(ln_1(x))` |
| Block, layer | One Transformer layer: LayerNorm, attention, LayerNorm, MLP, with two residual connections. | 6 Blocks |
| Logits, `lm_head` | Logits are raw scores for every vocabulary token before softmax. `lm_head` is the final `nn.Linear` that produces them. | `[32, 256, 4001]` |
| Weight tying | Using the same matrix for the token embedding and `lm_head`. | saves 1,536,384 parameters |
| Loss, cross-entropy | Loss measures how wrong the guesses are; cross-entropy is −ln(probability given to the correct answer), averaged over all questions. | 8.334 before training |
| nat, bit | Units of information. Loss with the natural logarithm is in nats; dividing by ln 2 gives bits. | 2.993 nats = 4.32 bits per token |
| Forward pass, backward pass, gradient | The forward pass computes guesses and loss. The backward pass computes the gradient, the direction and size of change for every parameter that makes the loss go up. | `loss.backward()` |
| Mixed precision, autocast | Matrix multiplications run in bf16, while weights stay stored in fp32. | `torch.autocast` |
| FLOP, TFLOPS, MFU | A FLOP is one floating-point operation; TFLOPS is 10¹² FLOP per second. MFU (model FLOPs utilization) is the share of the GPU's maximum compute speed that is achieved. | 7.4 TFLOPS |
| Optimizer, AdamW | An optimizer changes weights based on gradients. AdamW keeps a running mean of gradients (momentum) and of their squares for every parameter, with weight decay kept separate. | `betas=(0.9, 0.95)` |
| Learning rate, step | The learning rate is the size of the weight change per step. One step is one update: take a batch, forward, backward, update. | 1e-3; 3,000 steps |
| Warmup, cosine decay | Warmup raises the learning rate slowly from almost 0; cosine decay lowers it along half a cosine wave. | 200 steps; 1e-3 to 1e-4 |
| Weight decay | Pulls every weight slightly towards 0 at every step. | 0.1 |
| Gradient clipping, `grad_norm` | `grad_norm` is the total length of the gradient vector. If it exceeds the limit, the gradient is scaled down to that limit. | limit 1.0 |
| Val loss, overfitting | Val loss is the mean loss on validation data. Overfitting happens when the model memorizes the train data so that train loss is far below val loss. | 2.993 |
| Bits per byte (bpb) | Loss converted to mean bits per byte of the original text, so it can be compared across tokenizers. | 1.303 |
| Unigram | A model that gives each token a probability equal to its frequency in the train data, without context. | bpb 3.003 |
| Checkpoint | A file with the model weights and their config. | `ckpt/modul2_learned.pt` |
| Generate, prompt, sampling | Generating builds text token by token from a starting text (the prompt). Sampling picks a token at random according to its probability. | `"Jakarta adalah"` |
| Temperature, top-k | Temperature divides the logits before softmax; top-k only allows the k tokens with the highest logits. | 0.8; k = 50 |
| Pretraining | The first training stage of a language model: predicting the next token on a large amount of text. | all of Step 5 |

### Tensor shape notation

Tensor shapes are written in square brackets. `[32, 256, 384]` means 32 chunks, each with 256 tokens, each token represented by 384 numbers.

| Letter | Meaning | Value in this module |
|---|---|---|
| B | batch size: number of chunks processed together | 32 |
| T | context length: tokens per chunk | 256 |
| C or d | embedding dimension: numbers per token | 384 |
| `n_head` | number of attention heads | 6 |
| `head_size` | dimension per head, C / `n_head` | 64 |
| V | vocabulary size | 4,001 |

## Step 1: preparing the data

**Setup code.** The first notebook cell copies the measuring tools from Module 0 (`bench`, `mem_mb`, `peak_mb`, `set_seed`, `log_result`) and prints the PyTorch version and GPU name.

??? example "Setup code: measuring tools from Module 0"

    ```python
    import sys, os, time, json, math, random, csv, datetime
    import numpy as np
    import torch

    # ── bench(fn): ukur waktu fn() yang akurat di GPU (Modul 0, langkah 2) ──
    #   warmup  : jalankan dulu 3x tanpa diukur (CUDA perlu "panas" dulu)
    #   synchronize : tunggu GPU benar-benar selesai, karena GPU jalan asinkron
    #   hasil   : median dari 10 kali ukur, dalam DETIK (float), misal 0.0065
    def bench(fn, warmup=3, iters=10):
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(iters):
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if torch.cuda.is_available(): torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        times.sort()
        return times[len(times) // 2]

    # ── memori GPU (Modul 0, langkah 4) ──
    #   mem_mb()  → MB yang sedang terpakai tensor SAAT INI
    #   peak_mb() → MB tertinggi sejak awal / sejak reset_peak_memory_stats()
    def mem_mb():  return torch.cuda.memory_allocated() / 2**20
    def peak_mb(): return torch.cuda.max_memory_allocated() / 2**20

    # ── set_seed: angka acak sama setiap run → hasil bisa diulang (Modul 0, langkah 5) ──
    def set_seed(seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    # ── log_result(row): tambahkan 1 baris hasil eksperimen ke CSV ──
    #   row  : dict, misal {"pos": "rope", "val_loss": 3.21}
    #   kolom "waktu" ditambahkan otomatis; header ditulis hanya saat file baru
    #   mode "a" (append) → hasil lama tidak tertimpa
    LOG = "results/modul2.csv"
    def log_result(row, path=LOG):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru: w.writeheader()
            w.writerow(row)

    set_seed(42)
    # Output: lokasi python (harus vllm-env), versi torch, nama GPU
    print(sys.executable, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
    ```

**Concept.** The model does not read letters. Its input is a sequence of token ids. The whole corpus, 221,874 Indonesian Wikipedia articles from the file `idwiki_part1.parquet`, is encoded once and saved to a file, so training only needs to read that file.

The Module 1 tokenizer holds 256 single bytes (ids 0–255) and 3,744 merges (ids 256–3,999), so 256 + 3,744 = 4,000 tokens (Formula). We add one special token, `<|eot|>` with id 4000, at the end of every article. Without this marker, the end of an article about an asteroid runs straight into the start of an article about a spacecraft, and the model takes them for one text. GPT-2 does the same with the token `<|endoftext|>` (Literature). The model's vocabulary size becomes 4,000 + 1 = 4,001.

1% of the articles are held out as validation data. The split is by article, not by token. If the token sequence were cut in the middle, half an article could land in train and the other half in validation, so the model would "already have read" the start of a validation article and the val loss would look better than it is.

**Experiment.** The article order is shuffled with seed 42, the last 2,218 articles become validation, every article is encoded and closed with `<|eot|>`, and the result is stored as `uint16` (2 bytes per number, enough because the largest id is 4,000). As a check, the sentence "Pembangkit listrik tenaga uap" ("steam power plant") is encoded and decoded back.

??? example "Code for step 1: load the tokenizer and add the EOT token"

    ```python
    import regex as re

    # ── 1. Baca file tokenizer hasil Modul 1 (langkah 8d) ──
    #   tok["pattern"] : regex pemecah teks per kata (langkah 5c)
    #   tok["merges"]  : list 3.744 pasangan, urut sesuai urutan dibuat
    #                    contoh 3 pertama: [[97,110], [101,114], [32,100]] = 'a'+'n', 'e'+'r', ' '+'d'
    with open("tokenizer/bpe_idwiki_4000.json") as f:
        tok = json.load(f)

    # PAT : regex yang sudah dikompilasi
    #   PAT.findall("Pembangkit listrik tenaga uap")
    #   → ['Pembangkit', ' listrik', ' tenaga', ' uap']
    PAT = re.compile(tok["pattern"])

    # merges : dict {(a, b): id_baru}. Merge ke-k mendapat id 256+k
    #   contoh: {(97,110): 256, (101,114): 257, (32,100): 258, ...}
    #   id kecil = dibuat lebih dulu = prioritas lebih tinggi saat encode
    merges = {(a, b): 256 + k for k, (a, b) in enumerate(tok["merges"])}

    # vocab : dict {id: bytes}, kebalikan dari merges, dipakai untuk decode
    #   id 0–255   → 1 byte asli, misal vocab[97] = b'a'
    #   id 256–3999 → gabungan dua token, misal vocab[256] = b'an', vocab[258] = b' d'
    #   total 256 + 3.744 = 4.000 entri
    vocab = {i: bytes([i]) for i in range(256)}
    for (a, b), idx in merges.items():
        vocab[idx] = vocab[a] + vocab[b]

    # ── 2. Token khusus akhir artikel ──
    EOT = len(vocab)              # = 4000. id ini tidak ada di vocab, jadi tidak bentrok
    VOCAB_SIZE = len(vocab) + 1   # = 4001. Nanti jadi jumlah baris tabel embedding model

    # ── 3. Alat BPE (sama dengan Modul 1 langkah 3–4) ──
    # get_stats([1,2,1,2]) → {(1,2): 2, (2,1): 1}   hitung tiap pasangan bertetangga
    def get_stats(ids):
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    # merge([1,2,3,1,2], (1,2), 99) → [99, 3, 99]   ganti setiap pasangan dengan id baru
    def merge(ids, pair, idx):
        new, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new.append(idx); i += 2
            else:
                new.append(ids[i]); i += 1
        return new

    # ── 4. encode(teks) → list id token (versi cepat dengan cache, Modul 1 langkah 8c) ──
    #   cache : dict {potongan_kata: list_id}. Kata yang sudah pernah di-encode tidak dihitung ulang
    #   alur untuk satu potongan, misal ' uap':
    #     bytes [32, 117, 97, 112] → terus gabungkan pasangan yang merge-nya paling awal
    #     → berhenti kalau tidak ada pasangan yang ada di merges → [id(' '), id('u'), id('ap')]
    cache = {}
    def encode(text):
        ids = []
        for chunk in PAT.findall(text):              # pecah per kata dulu
            hasil = cache.get(chunk)
            if hasil is None:                        # belum pernah → hitung BPE
                c = list(chunk.encode("utf-8"))
                while len(c) >= 2:
                    stats = get_stats(c)
                    pair = min(stats, key=lambda p: merges.get(p, float("inf")))
                    if pair not in merges:
                        break
                    c = merge(c, pair, merges[pair])
                cache[chunk] = hasil = c
            ids.extend(hasil)
        return ids

    # ── 5. decode(ids) → teks ──
    #   sambung bytes setiap id, lalu ubah ke string UTF-8
    #   EOT tidak ada di vocab, jadi ditampilkan sebagai "\n<|eot|>\n" supaya terlihat batas artikelnya
    def decode(ids):
        data = b"".join(vocab[i] if i != EOT else b"\n<|eot|>\n" for i in ids)
        return data.decode("utf-8", errors="replace")

    # ── 6. Cek ──
    contoh = "Pembangkit listrik tenaga uap"
    ids = encode(contoh)                             # list 11 angka (id token)
    print(len(ids), "token:", [decode([i]) for i in ids])
    print("lossless:", decode(ids) == contoh, "| VOCAB_SIZE =", VOCAB_SIZE, "| EOT =", EOT)
    ```

??? example "Code for step 1: encode the corpus and split train and validation"

    ```python
    import pandas as pd

    # ── 1. Baca korpus dan acak urutan artikel ──
    #   df      : DataFrame 221.874 baris, kolom ['id', 'url', 'title', 'text']
    #   artikel : list 221.874 string (isi kolom "text"), sudah diacak dengan seed 42
    #   n_val   : 2.218 = 1% artikel untuk validasi
    df = pd.read_parquet("Dataset/idwiki_part1.parquet")
    artikel = df["text"].sample(frac=1, random_state=42).tolist()
    n_val = len(artikel) // 100

    # ── 2. Encode setiap artikel + tempel EOT di akhirnya ──
    #   potongan : list 221.874 array numpy. Satu array = satu artikel
    #              contoh: array([1234, 567, ..., 4000], dtype=uint16), dengan 4000 = EOT
    #   uint16   : 2 byte per angka, cukup karena id maksimum 4000 < 65.535
    t0 = time.perf_counter()
    potongan = [np.array(encode(teks) + [EOT], dtype=np.uint16) for teks in artikel]
    print(f"encode {len(artikel):,} artikel: {time.perf_counter() - t0:.0f} detik")

    # ── 3. Sambung jadi satu deret panjang, dibagi per artikel ──
    #   train_ids : array 1D ±85 juta token dari 219.656 artikel pertama
    #   val_ids   : array 1D ±872 ribu token dari 2.218 artikel terakhir
    train_ids = np.concatenate(potongan[:-n_val])
    val_ids = np.concatenate(potongan[-n_val:])

    # ── 4. Hitung jumlah byte teks asli (UTF-8) untuk bits-per-byte nanti ──
    #   n_byte_train : int, ±282 juta byte
    #   n_byte_val   : int, ±2,9 juta byte
    n_byte_train = sum(len(t.encode("utf-8")) for t in artikel[:-n_val])
    n_byte_val = sum(len(t.encode("utf-8")) for t in artikel[-n_val:])

    # Output: jumlah artikel, jumlah token, rata-rata byte per token (±3,3)
    print(f"train: {len(artikel) - n_val:,} artikel → {len(train_ids):,} token ({n_byte_train / len(train_ids):.2f} byte/token)")
    print(f"val  : {n_val:,} artikel → {len(val_ids):,} token ({n_byte_val / len(val_ids):.2f} byte/token)")

    # ── 5. Bebaskan RAM: yang dibutuhkan selanjutnya hanya train_ids dan val_ids ──
    del potongan, df; cache.clear()
    ```

??? example "Code for step 1: save to binary files and check the content"

    ```python
    # ── 1. Simpan deret token ke file biner ──
    #   .tofile() menulis angka mentah tanpa header: 2 byte per token (uint16)
    #   data/idwiki_train.bin : ±85 juta × 2 byte ≈ 162 MB
    #   data/idwiki_val.bin   : ±872 ribu × 2 byte ≈ 1,7 MB
    os.makedirs("data", exist_ok=True)
    train_ids.tofile("data/idwiki_train.bin")
    val_ids.tofile("data/idwiki_val.bin")

    # ── 2. Simpan info pendukung ke meta.json ──
    #   meta : dict berisi semua angka yang dibutuhkan saat training,
    #          supaya notebook berikutnya tidak perlu encode ulang
    #          (vocab_size → ukuran embedding, eot → tanda berhenti, n_byte → hitung bpb)
    meta = {"vocab_size": VOCAB_SIZE, "eot": EOT,
            "n_token_train": int(len(train_ids)), "n_token_val": int(len(val_ids)),
            "n_byte_train": n_byte_train, "n_byte_val": n_byte_val,
            "tokenizer": "tokenizer/bpe_idwiki_4000.json"}
    with open("data/meta.json", "w") as f:
        json.dump(meta, f, indent=1)

    # ── 3. Baca ulang dengan memmap ──
    #   train_data, val_data : np.memmap. Bentuknya seperti array biasa,
    #   tetapi isinya tetap di disk dan hanya bagian yang diakses yang dibaca ke RAM.
    #   Contoh: train_data[:120] hanya membaca 240 byte
    #   dtype harus sama dengan saat menyimpan (uint16), karena file tidak punya header
    train_data = np.memmap("data/idwiki_train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap("data/idwiki_val.bin", dtype=np.uint16, mode="r")

    # ── 4. Cek: ukuran file, isi sama, dan teksnya terbaca ──
    print("ukuran file train:", os.path.getsize("data/idwiki_train.bin") // 2**20, "MB")
    print("sama dengan sebelum disimpan:", np.array_equal(train_data[:1000], train_ids[:1000]))
    print("\n--- 120 token pertama ---")
    print(decode(train_data[:120].tolist()))
    ```

**Result (Measured).** The example sentence becomes 11 tokens: `'Pemb' 'angk' 'it' ' l' 'istr' 'ik' ' t' 'enaga' ' ' 'u' 'ap'`, and decoding gives back exactly the same text (`lossless: True`). Encoding the whole corpus takes 68 seconds.

| Part | Articles | Tokens | Bytes per token |
|---|---|---|---|
| train | 219,656 | 84,984,943 | 3.32 |
| validation | 2,218 | 872,246 | 3.31 |

The file `data/idwiki_train.bin` is 162 MB, and its first 120 tokens decode to the start of the article "Magellan (pesawat ruang angkasa), juga disebut sebagai Venus Radar Mapper, ..." (Magellan, the spacecraft also called Venus Radar Mapper).

**How to read the result:**

- One token stands for 3.3 bytes of original text on average, roughly 3 letters. The train and validation numbers are almost equal, so both parts hold similar kinds of text.
- The word `" listrik"` ("electric") splits into three tokens because our vocabulary is small, so not every common word has its own token.
- The file size matches the arithmetic: 84,984,943 tokens × 2 bytes = 169,969,886 bytes = 162 MB, with 1 MB = 2²⁰ bytes (Formula). With `int64`, PyTorch's default type for indices, the file would be 4 times larger.
- The Chinchilla rule (Hoffmann et al., 2022; Literature) suggests about 20 tokens of data per parameter. For 12,256,512 parameters that is about 245 million tokens (Formula). Our train data has 85 million tokens, and training for 3,000 steps in Step 5 uses only 24.6 million tokens. The model in this module is not trained to its limit. For understanding the components and comparing methods on the same budget in Module 2B, this amount is enough.

## Step 2: batches, pairs of input and target

**Concept.** The model learns from short **chunks** of T = 256 tokens. Every chunk is paired with a **target**, the same chunk shifted one token to the right. An example with 5 tokens `A B C D E`:

| Position | Input it may see | Target (answer) |
|---|---|---|
| 1 | A | B |
| 2 | A B | C |
| 3 | A B C | D |
| 4 | A B C D | E |

Input `x = A B C D` and target `y = B C D E`. From 5 tokens we get 4 questions, and the model solves all four in one forward pass. This is what makes GPT training efficient. When guessing position *t*, the model may only see tokens 1 to *t*; the causal mask in Step 3 enforces this rule. Our batch holds B = 32 chunks, so its shape is `[32, 256]`.

<div class="viz" data-viz="nexttoken"></div>

**Experiment.** From the first 9 tokens of the train data we build `x` (tokens 1–8) and `y` (tokens 2–9). Then the function `get_batch(split)` is written: it picks 32 random start positions, takes 256 tokens from each as `x` and 256 tokens starting one position later as `y`, converts them to `int64`, and sends them to the GPU. The shift is checked for the whole batch, because a wrongly shifted `y` makes the model learn the wrong task without any error.

??? example "Code for step 2: one chunk holds many questions"

    ```python
    # ── 1. Buka data dari disk (tidak perlu Cell 3–4 lagi) ──
    #   meta       : dict dari langkah 1d, misal meta["n_token_train"] = 84984943
    #   train_data : np.memmap uint16, panjang 84.984.943. Isinya tetap di disk
    #   val_data   : np.memmap uint16, panjang 872.246
    with open("data/meta.json") as f:
        meta = json.load(f)
    train_data = np.memmap("data/idwiki_train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap("data/idwiki_val.bin", dtype=np.uint16, mode="r")
    print("train:", len(train_data), "token | val:", len(val_data), "token")

    # ── 2. Ambil 9 token pertama, bentuk x dan y ──
    #   potongan : array 9 angka → [77, 336, 604, 256, 309, 112, 285, 1666, 396]
    #   x        : 8 angka pertama → [77, 336, ..., 1666]   (input)
    #   y        : 8 angka terakhir → [336, 604, ..., 396]  (jawaban, digeser 1)
    potongan = train_data[:9].astype(np.int64)
    x, y = potongan[:-1], potongan[1:]
    print("x:", x.tolist())
    print("y:", y.tolist())

    # ── 3. Cetak 8 soal yang ada di dalam satu potongan ──
    #   soal ke-t: model melihat x[0..t], harus menebak y[t]
    print()
    for t in range(len(x)):
        konteks = decode(x[:t + 1].tolist())
        jawaban = decode([int(y[t])])
        print(f"soal {t + 1}: {konteks!r:22} → {jawaban!r}")
    ```

??? example "Code for step 2: the get_batch function"

    ```python
    BLOCK_SIZE = 256   # T: panjang konteks (token per potongan)
    BATCH_SIZE = 32    # B: jumlah potongan per batch
    device = "cuda"

    # ── get_batch(split) → (x, y), masing-masing tensor [B, T] int64 di GPU ──
    #   data : train_data atau val_data (memmap)
    #   ix   : tensor [32] berisi posisi awal acak, misal tensor([5310729, 70283120, ...])
    #   x[b] : data[ix[b]     : ix[b] + 256]   → input potongan ke-b
    #   y[b] : data[ix[b] + 1 : ix[b] + 257]   → jawaban (digeser 1 token)
    def get_batch(split, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)

    # ── Coba satu batch ──
    set_seed(42)                     # supaya posisi acak sama dengan contoh di bawah
    xb, yb = get_batch("train")      # xb, yb : tensor [32, 256], int64, cuda:0
    print("xb:", tuple(xb.shape), xb.dtype, xb.device)
    print("yb:", tuple(yb.shape), yb.dtype, yb.device)

    # ── Lihat isi baris pertama ──
    #   xb[0, :8] dan yb[0, :8]: 8 id token pertama. yb sama dengan xb tetapi mulai satu langkah lebih jauh
    print("\nxb[0, :8] =", xb[0, :8].tolist())
    print("yb[0, :8] =", yb[0, :8].tolist())
    print("\nx teks:", repr(decode(xb[0, :20].tolist())))
    print("y teks:", repr(decode(yb[0, :20].tolist())))
    ```

??? example "Code for step 2: check and measure the batch"

    ```python
    # ── 1. Cek pergeseran untuk semua 32 baris ──
    #   xb[:, 1:]  : token ke-2..256 dari setiap baris  → [32, 255]
    #   yb[:, :-1] : token ke-1..255 dari setiap baris  → [32, 255]
    #   harus identik → True
    print("pergeseran benar:", torch.equal(xb[:, 1:], yb[:, :-1]))

    # ── 2. Kecepatan get_batch ──
    #   t_batch : detik (float), median dari 10 kali panggil
    t_batch = bench(lambda: get_batch("train"))
    print(f"get_batch: {t_batch * 1000:.2f} ms")

    # ── 3. Skala ──
    #   token_per_batch : 32 × 256 = 8.192
    #   batch_per_epoch : 84.984.943 / 8.192 ≈ 10.374
    #   mb_batch        : xb + yb, masing-masing 8.192 × 8 byte (int64)
    token_per_batch = BATCH_SIZE * BLOCK_SIZE
    batch_per_epoch = len(train_data) // token_per_batch
    mb_batch = (xb.numel() + yb.numel()) * xb.element_size() / 2**20
    print(f"token per batch : {token_per_batch:,}")
    print(f"batch per epoch : {batch_per_epoch:,}")
    print(f"memori GPU xb+yb: {mb_batch:.3f} MB")

    # ── 4. Potongan yang melewati batas artikel ──
    #   (xb == EOT)            : tensor bool [32, 256], True di posisi <|eot|>
    #   .any(dim=1)            : [32], True jika baris itu berisi minimal satu <|eot|>
    n_eot = (xb == EOT).sum().item()
    n_baris = (xb == EOT).any(dim=1).sum().item()
    print(f"\n<|eot|> di batch: {n_eot} buah, di {n_baris} dari {BATCH_SIZE} baris")

    # Tampilkan satu baris yang melewati batas artikel
    b = int((xb == EOT).any(dim=1).nonzero()[0])
    p = int((xb[b] == EOT).nonzero()[0])
    print(f"\ncontoh baris {b}, sekitar posisi {p}:")
    print(decode(xb[b, max(0, p - 15):p + 15].tolist()))
    ```

**Result (Measured).** Eight questions from the first 9 tokens:

| Question | Context it sees | Answer |
|---|---|---|
| 1 | `M` | `ag` |
| 2 | `Mag` | `ell` |
| 3 | `Magell` | `an` |
| 4 | `Magellan` | `' ('` |
| 5 | `Magellan (` | `p` |
| 6 | `Magellan (p` | `es` |
| 7 | `Magellan (pes` | `awat` |
| 8 | `Magellan (pesawat` | `' r'` |

| `get_batch` check | Result |
|---|---|
| shape of `xb` and `yb` | `(32, 256)`, `int64`, on the GPU |
| shift correct for the whole batch | `True` |
| time per call | 3.58 ms |
| tokens per batch | 8,192 |
| batches per epoch | 10,374 |
| GPU memory of `xb` + `yb` | 0.125 MB |
| `<|eot|>` in the batch | 20 of them, in 13 of 32 rows |

**How to read the result:**

- Question 1 is hard, because from the letter `M` alone there are thousands of possible continuations. Question 8 is easier: after "pesawat" ("aircraft"), continuations such as " ruang" ("space") or " terbang" ("flying") are far more likely. More context makes the guess easier, which is why context length is an important setting.
- One bf16 training step takes 81.1 ms (Step 4), so fetching data is only about 4% of a step (3.58 / 81.1; Formula). Data loading is not the bottleneck.
- 0.125 MB = 2 tensors × 8,192 numbers × 8 bytes = 131,072 bytes (Formula). What later fills GPU memory is the activations inside the model, not the input batch.
- One epoch = 84,984,943 / 8,192 = 10,374 batches (Formula). Training for 3,000 steps sees only about 0.29 epoch.
- In 13 of the 32 rows, the model guesses the start of the next article while still seeing the previous one. The `<|eot|>` token signals that the earlier context no longer applies.

The `get_batch` function in the `train.py` file of Andrej Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) repository works the same way.

## Step 3: embeddings and causal self-attention

This step builds the first two components inside the GPT. The sizes match the small `config/train_shakespeare_char.py` configuration in nanoGPT: embedding dimension 384, 6 heads, 64 dimensions per head (6 × 64 = 384), context length 256.

### Token embedding and position embedding

**Concept.** A token id is only an index into the vocabulary. Id 1025 (`' Pada'`) is no closer to 1026 than to 3. So every id is replaced with a vector of 384 numbers from the table `tok_emb` of shape `[4001, 384]`. Taking a row from the table is called a lookup; no multiplication happens. The table starts random and training changes it.

Attention only compares vector contents. Without position information, the sentences "anjing menggigit orang" ("dog bites man") and "orang menggigit anjing" ("man bites dog") look the same to the model. The simplest fix is a second table, `pos_emb` of shape `[256, 384]`, with one vector for each position 0 to 255. The position vector is added to the token vector: `x = tok_emb(xb) + pos_emb(pos)`. This table is trained too, so the method is called learned positional embedding. GPT-2 and nanoGPT use it (Literature).

**Experiment.** The batch `xb` is turned into vectors, and three word pairs are measured with cosine similarity while the table is still random. For position, two consecutive `'\n'` tokens (positions 3 and 4 in row 0) are compared without and with `pos_emb`.

??? example "Code for step 3: token embedding and cosine similarity"

    ```python
    import torch.nn as nn
    import torch.nn.functional as F

    N_EMBD = 384   # d: panjang vektor untuk setiap token

    # ── 1. Tabel embedding token ──
    #   tok_emb.weight : tensor [4001, 384], satu baris vektor untuk setiap id token
    #                    diisi angka acak kecil saat awal; nilainya diubah oleh training
    set_seed(42)
    tok_emb = nn.Embedding(VOCAB_SIZE, N_EMBD).to(device)
    print("tabel tok_emb:", tuple(tok_emb.weight.shape), f"= {tok_emb.weight.numel():,} parameter")

    # ── 2. Ubah batch id → batch vektor ──
    #   xb : [32, 256]        id token
    #   e  : [32, 256, 384]   setiap id diganti barisnya di tabel
    e = tok_emb(xb)
    print("xb", tuple(xb.shape), "→ e", tuple(e.shape))
    print(f"memori e: {e.numel() * e.element_size() / 2**20:.0f} MB (fp32)")

    # ── 3. Embedding = mengambil baris tabel (lookup), bukan perhitungan ──
    #   xb[0, 5] = 1025 ('Pada') → e[0, 5] harus sama persis dengan baris ke-1025
    print("\nxb[0, 5] =", xb[0, 5].item(), repr(decode([xb[0, 5].item()])))
    print("e[0, 5] == tok_emb.weight[1025]:", torch.equal(e[0, 5], tok_emb.weight[1025]))
    print("8 angka pertama vektor 'Pada':", e[0, 5, :8].detach().cpu().numpy().round(2))

    # ── 4. Kemiripan antar token, SEBELUM training ──
    #   cosine similarity: 1 = arah vektor sama, 0 = tidak berhubungan, -1 = berlawanan
    #   kata yang dipilih masing-masing tepat 1 token di kamus kita
    #   (' listrik' tidak bisa dipakai, karena terpecah jadi ' l' 'istr' 'ik')
    #   vektor masih acak → semua pasangan ≈ 0, termasuk pasangan yang maknanya mirip
    def similarity(a, b):
        ia, ib = encode(a), encode(b)
        assert len(ia) == 1 and len(ib) == 1, "kata harus tepat 1 token"
        return F.cosine_similarity(tok_emb.weight[ia[0]], tok_emb.weight[ib[0]], dim=0).item()

    print()
    for a, b in [(" Januari", " Februari"), (" kota", " desa"), (" film", " kumbang")]:
        print(f"similarity({a!r}, {b!r}) = {similarity(a, b):+.3f}")
    ```

??? example "Code for step 3: position embedding (learned)"

    ```python
    # ── 1. Tabel embedding posisi (learned) ──
    #   pos_emb.weight : tensor [256, 384], satu vektor untuk setiap posisi 0..255
    #   sama seperti tok_emb, isinya dipelajari saat training (cara GPT-2)
    set_seed(42)
    pos_emb = nn.Embedding(BLOCK_SIZE, N_EMBD).to(device)
    print("tabel pos_emb:", tuple(pos_emb.weight.shape), f"= {pos_emb.weight.numel():,} parameter")

    # ── 2. Gabungkan: vektor token + vektor posisi ──
    #   pos : tensor [256] = [0, 1, 2, ..., 255]
    #   pos_emb(pos) : [256, 384], ditambahkan ke SETIAP baris batch (broadcasting)
    #   x : [32, 256, 384], input untuk attention
    T = xb.shape[1]
    pos = torch.arange(T, device=device)
    x = tok_emb(xb) + pos_emb(pos)
    print("x = tok_emb(xb) + pos_emb(pos):", tuple(x.shape))

    # ── 3. Bukti: token yang sama di posisi berbeda ──
    #   baris 0 posisi 3 dan 4 sama-sama '\n' (id 10), dari teks '97.\n\nPada'
    print("\nxb[0, 3] =", xb[0, 3].item(), "| xb[0, 4] =", xb[0, 4].item())
    print("tanpa posisi, vektor sama?  ", torch.equal(e[0, 3], e[0, 4]))
    print("dengan posisi, vektor sama? ", torch.equal(x[0, 3], x[0, 4]))
    ```

**Result (Measured).**

| Measure | Value |
|---|---|
| `tok_emb` parameters | 1,536,384 (4,001 × 384; Formula) |
| `pos_emb` parameters | 98,304 (256 × 384; Formula) |
| shape and memory of `e = tok_emb(xb)` | `(32, 256, 384)`, 12 MB (fp32) |
| two `'\n'` vectors equal without position? | `True` |
| two `'\n'` vectors equal with position? | `False` |

| Pair | Cosine similarity before training |
|---|---|
| `' Januari'`, `' Februari'` | +0.036 |
| `' kota'`, `' desa'` | −0.064 |
| `' film'`, `' kumbang'` | −0.028 |

**How to read the result:**

- 12 MB = 32 × 256 × 384 numbers × 4 bytes = 12,582,912 bytes (Formula). The id batch `xb` is only 32 × 256 × 8 bytes = 0.0625 MB, so after the embedding the memory is 192 times larger. Activations, not input data, are what fill GPU memory.
- All cosine similarities are close to 0 because the table is still random (the pairs are "January/February", "city/village", and "film/beetle"). The same pairs are checked again after training in Step 5.
- With `pos_emb`, two consecutive `'\n'` tokens have different vectors, so the model can tell the first newline from the second.

!!! warning "Common trap"
    The learned position table has only 256 rows. If the model receives a chunk of 300 tokens without truncation, it fails: on the CPU with `IndexError`, on the GPU with `CUDA error: device-side assert triggered`, and the kernel has to be restarted. A model with learned position cannot take input longer than in training. Module 2B tests other methods (sinusoidal, RoPE, ALiBi) that have no table limit.

### Attention with 1 head on 6 tokens

**Concept.** Attention lets every token take a mix of information from the tokens it is allowed to see. Every token makes three vectors from its `x` vector, each through an `nn.Linear` of 384 → 64:

| Vector | Role | Library analogy |
|---|---|---|
| query (q) | what information this token is looking for | the question a visitor writes down |
| key (k) | what information this token offers | the title on a book's spine |
| value (v) | the content given if this token is chosen | the book's content |

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + \text{mask}\right) V$$

1. **Score:** `skor[i, j] = q[i] · k[j] / √64` measures how well the query of token *i* matches the key of token *j*.
2. **Causal mask:** scores for *j* > *i* (later tokens) are replaced with −∞. Rows are the asking tokens, columns the tokens being looked at; only columns ≤ row are allowed.
3. **Softmax per row:** scores become attention weights that are ≥ 0 and sum to 1. The formula is $att_j = e^{score_j} / \sum_k e^{score_k}$, and $e^{-\infty} = 0$, so masked columns drop out.
4. **Output:** token *i* receives a weighted average of the values of the tokens it sees.

**Experiment.** The first six tokens of the sentence "Pembangkit listrik tenaga uap" (`'Pemb' 'angk' 'it' ' l' 'istr' 'ik'`) are run through one head with random weights. The pattern has no meaning yet; the point is to see the mechanism.

??? example "Code for step 3: attention with 1 head on 6 tokens"

    ```python
    # ── 1. Contoh kecil: 6 token pertama kalimat PLTU ──
    #   ids6   : 6 id token
    #   label  : teks setiap token, untuk judul baris/kolom tabel
    #   x6     : [6, 384] vektor (token + posisi 0..5)
    ids6 = encode("Pembangkit listrik tenaga uap")[:6]
    print("6 token pertama:", ids6)
    label = [decode([i]) for i in ids6]
    print("label:", label)
    x6 = tok_emb(torch.tensor(ids6, device=device)) + pos_emb(torch.arange(6, device=device))
    print("x6:", tuple(x6.shape), "memori:", x6.numel() * x6.element_size() / 2**20, "MB")
    # ── 2. Tiga proyeksi: query, key, value ──
    #   q (query) : "aku sedang mencari informasi apa?"
    #   k (key)   : "aku punya informasi apa?"
    #   v (value) : "ini informasi yang aku berikan kalau dipilih"
    #   masing-masing [6, 64] (HEAD_SIZE = 64)
    HEAD_SIZE = 64
    set_seed(42)
    Wq = nn.Linear(N_EMBD, HEAD_SIZE, bias=False).to(device)
    Wk = nn.Linear(N_EMBD, HEAD_SIZE, bias=False).to(device)
    Wv = nn.Linear(N_EMBD, HEAD_SIZE, bias=False).to(device)
    q, k, v = Wq(x6), Wk(x6), Wv(x6)

    # ── 3. Skor: seberapa cocok query token i dengan key token j ──
    #   skor : [6, 6]; skor[i, j] = q[i] · k[j] / √64
    skor = q @ k.T / math.sqrt(HEAD_SIZE)
    print(skor)
    # ── 4. Causal mask: token i hanya boleh melihat token 0..i ──
    #   mask : [6, 6] segitiga bawah berisi 1; di atas diagonal 0
    #   skor di atas diagonal diganti -inf → setelah softmax menjadi 0
    mask = torch.tril(torch.ones(6, 6, device=device))
    skor = skor.masked_fill(mask == 0, float("-inf"))

    # ── 5. Softmax per baris → bobot perhatian ──
    #   att : [6, 6], setiap baris berjumlah 1
    att = F.softmax(skor, dim=-1)

    # ── 6. Output: rata-rata berbobot dari value ──
    #   out : [6, 64]; out[i] = Σ_j att[i, j] · v[j]
    out = att @ v

    import pandas as pd
    print("mask:")
    print(pd.DataFrame(mask.int().cpu().numpy(), index=label, columns=label))
    print("\natt (bobot perhatian, dibulatkan):")
    print(pd.DataFrame(att.detach().cpu().numpy().round(2), index=label, columns=label))
    print("\njumlah tiap baris:", att.sum(-1).detach().cpu().numpy().round(3))
    print("out:", tuple(out.shape))
    ```

??? example "Code for step 3: softmax computed by hand"

    ```python
    # ── 1. Skor SEBELUM mask (Cell 10 sudah menimpa `skor` dengan versi yang dimask) ──
    #   skor_asli : [6, 6] = q @ k.T / √64, belum ada -inf
    skor_asli = (q @ k.T / math.sqrt(HEAD_SIZE)).detach()
    print("skor sebelum mask:")
    print(pd.DataFrame(skor_asli.cpu().numpy().round(3), index=label, columns=label))

    # ── 2. Softmax dihitung manual untuk 4 baris pertama ──
    #   untuk baris i, hanya kolom 0..i yang dipakai (sisanya dimask → e^-inf = 0)
    #   e_skor : e^skor untuk kolom yang boleh dilihat
    #   total  : jumlah e_skor → pembagi
    #   bobot  : e_skor / total → jumlahnya pasti 1
    for i in range(4):
        s = skor_asli[i, :i + 1]
        e_skor = torch.exp(s)
        total = e_skor.sum()
        bobot = e_skor / total
        print(f"\nbaris {label[i]!r}")
        print("  skor   :", s.cpu().numpy().round(3))
        print("  e^skor :", e_skor.cpu().numpy().round(3), f"→ jumlah {total.item():.3f}")
        print("  bobot  :", bobot.cpu().numpy().round(2))

    # ── 3. Cocokkan dengan hasil F.softmax di Cell 10 ──
    manual = torch.zeros(6, 6, device=device)
    for i in range(6):
        manual[i, :i + 1] = F.softmax(skor_asli[i, :i + 1], dim=0)
    print("\nmanual == att Cell 10:", torch.allclose(manual, att.detach(), atol=1e-6))
    ```

**Result (Measured).** Attention weights after mask and softmax (row = asking token, column = token being looked at):

| | Pemb | angk | it | ' l' | istr | ik |
|---|---|---|---|---|---|---|
| Pemb | 1.00 | | | | | |
| angk | 0.80 | 0.20 | | | | |
| it | 0.12 | 0.43 | 0.45 | | | |
| ' l' | 0.20 | 0.35 | 0.23 | 0.22 | | |
| istr | 0.12 | 0.10 | 0.39 | 0.10 | 0.28 | |
| ik | 0.16 | 0.21 | 0.21 | 0.07 | 0.20 | 0.15 |

<div class="viz" data-viz="mask"></div>

**How to read the result:**

- The upper-right triangle is empty because of the mask: no token looks at a later token. Row `Pemb` is always 1.00 because the first token can only see itself, whatever its scores. The largest score in that row is actually 1.214 towards `istr`, yet its weight stays 0.
- Worked example for row `angk` (Formula): the visible scores are 0.030 and −1.338. e^0.030 = 1.031 and e^−1.338 = 0.262, which sum to 1.293. The weights are 1.031 / 1.293 = 0.80 and 0.262 / 1.293 = 0.20, the same as `torch.softmax`.
- Weights are not proportional to scores. The score gap in row `angk` is only 1.368, yet the weights differ by a factor of 4, because e^1.368 ≈ 3.9 (Formula). The exponential magnifies differences.

### Why the score is divided by √64

**Concept.** The dot product `q · k` is a sum of 64 products. If every number in `q` and `k` is random with mean 0 and std 1, the std of the sum is about √64 = 8 (Formula). Scores that wide make softmax almost one-hot: one token gets nearly all the weight by chance, and the gradient for the other tokens is close to 0. Dividing by √64 brings the score std back to about 1. Because of this divisor, the Transformer paper calls it scaled dot-product attention (Literature).

**Experiment.** Two random tensors of shape `[256, 64]` with mean 0 and std 1, softmax per row, without and with the divisor.

??? example "Code for step 3: the √64 divisor experiment"

    ```python
    # ── Eksperimen: kenapa skor dibagi √HEAD_SIZE ──
    #   qa, ka : [256, 64] vektor acak dengan nilai rata-rata 0 dan std 1
    #   tanpa pembagi, q·k menjumlahkan 64 perkalian → std skor ≈ √64 = 8
    #   dengan pembagi √64, std skor ≈ 1
    set_seed(0)
    qa = torch.randn(256, HEAD_SIZE)
    ka = torch.randn(256, HEAD_SIZE)
    for nama, s in [("tanpa / √d", qa @ ka.T), ("dengan / √d", qa @ ka.T / math.sqrt(HEAD_SIZE))]:
        a = F.softmax(s, dim=-1)                  # [256, 256]
        puncak = a.max(dim=-1).values.mean()      # rata-rata bobot terbesar per baris
        print(f"{nama:12}: std skor = {s.std():5.2f} | bobot terbesar rata-rata = {puncak:.2f}")
    ```

**Result (Measured).**

| Score | Score std | Mean largest weight per row |
|---|---|---|
| without divisor | 8.04 | 0.75 |
| divided by √64 | 1.01 | 0.04 |

**How to read the result:** without the divisor, on average 75% of the weight falls on one token out of 256, although q and k are random and no token truly matches. With the divisor, the largest weight is only 4% on average, while a perfectly even weight is 1/256 ≈ 0.4% (Formula). Attention stays spread out, so the model can learn from many tokens before deciding which ones matter.

### Multi-head attention and the `CausalSelfAttention` class

**Concept.** One head can split its attention in only one way. Yet after the Indonesian text "Pada musim 2015-16, Leganés memperoleh, untuk pertama" ("in the season, Leganés obtained, for the first"), the model needs to look at the immediately preceding token to guess `' kal'` (from "kalinya", "time"), at "musim" ("season") to know the topic is sport, and at "Leganés" to know the subject. Multi-head attention runs 6 heads in parallel, each with q, k, v of dimension 64. The outputs of the six heads are concatenated back into 384 numbers and then mixed by an `nn.Linear` of 384 → 384 called `c_proj`.

In code, q, k, v for all heads come from one `nn.Linear` of 384 → 1,152 (`c_attn`) and are split with `view` and `transpose` into `[32, 6, 256, 64]`. The scores for 32 chunks × 6 heads = 192 matrices of 256 × 256 are computed in one operation. The `CausalSelfAttention` class has two paths: manual (builds the full score matrix) and flash (`F.scaled_dot_product_attention` with `is_causal=True`, which never stores the full score matrix).

**Experiment.** Both paths are run on a batch of `[32, 256, 384]`, their outputs compared, and their forward time and extra peak memory measured. Then a causal test: the vector at position 100 is replaced with random numbers, and we see which output positions change.

??? example "Code for step 3: split the vectors into 6 heads"

    ```python
    # ── 1. Contoh mainan: 2 token, vektor 12 angka, dipecah menjadi 3 head × 4 ──
    #   mainan   : [1, 2, 12]   (B=1, T=2, C=12). Token 0 = 0..11, token 1 = 12..23
    #   dipecah  : [1, 2, 3, 4] (B, T, head, dim). 12 angka setiap token → 3 kelompok × 4
    #   dibalik  : [1, 3, 2, 4] (B, head, T, dim). Sumbu head dipindah ke depan
    mainan = torch.arange(24.).view(1, 2, 12)
    dipecah = mainan.view(1, 2, 3, 4)
    dibalik = dipecah.transpose(1, 2)
    print("mainan [B, T, C], satu baris per token:")
    print(mainan[0])
    print("\nsetelah view + transpose [B, head, T, dim]:")
    for h in range(3):
        print(f"head {h}:", dibalik[0, h].tolist())

    # ── 2. Yang sama untuk data asli: 384 → 6 head × 64 ──
    #   Qh, Kh, Vh : [32, 6, 256, 64]
    #   Qh[b, h]   : [256, 64] = query semua token di potongan b, hanya untuk head h
    B, T, C = x.shape
    HS = C // N_HEAD                                    # 64
    Qh = Q.view(B, T, N_HEAD, HS).transpose(1, 2)
    Kh = K.view(B, T, N_HEAD, HS).transpose(1, 2)
    Vh = V.view(B, T, N_HEAD, HS).transpose(1, 2)
    print("\nQ  :", tuple(Q.shape), "→ Qh:", tuple(Qh.shape))

    # ── 3. Bukti: head 2 = angka ke-128..191 dari vektor setiap token ──
    print("Qh[0, 2, 5] == Q[0, 5, 128:192]:", torch.equal(Qh[0, 2, 5], Q[0, 5, 128:192]))
    ```

??? example "Code for step 3: the CausalSelfAttention class, manual versus flash"

    ```python
    N_HEAD = 6     # 6 head × 64 = 384 = N_EMBD

    # ── CausalSelfAttention: 6 head attention sekaligus ──
    #   c_attn : satu Linear 384 → 3×384, menghasilkan q, k, v untuk semua head sekaligus
    #            (lihat Cell 12a)
    #   c_proj : Linear 384 → 384, mencampur hasil 6 head kembali menjadi satu vektor
    #   flash  : True  → F.scaled_dot_product_attention (kernel cepat PyTorch)
    #            False → cara manual seperti Cell 10 / 12c
    class CausalSelfAttention(nn.Module):
        def __init__(self, n_embd, n_head, block_size, flash=True):
            super().__init__()
            self.n_head, self.flash = n_head, flash
            self.c_attn = nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.c_proj = nn.Linear(n_embd, n_embd, bias=False)
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))

        def forward(self, x):
            B, T, C = x.shape                                  # [32, 256, 384]
            q, k, v = self.c_attn(x).split(C, dim=2)           # masing-masing [32, 256, 384]
            # pecah 384 menjadi 6 head × 64, lalu pindahkan head ke depan
            q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)   # [32, 6, 256, 64]
            k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
            if self.flash:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                skor = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))       # [32, 6, 256, 256]
                skor = skor.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
                y = F.softmax(skor, dim=-1) @ v                              # [32, 6, 256, 64]
            y = y.transpose(1, 2).contiguous().view(B, T, C)   # gabung 6 head → [32, 256, 384]
            return self.c_proj(y)

    # ── Satu modul, dua cara hitung: hasil harus sama ──
    set_seed(42)
    attn = CausalSelfAttention(N_EMBD, N_HEAD, BLOCK_SIZE).to(device)
    n_param = sum(p.numel() for p in attn.parameters())
    print(f"parameter attention: {n_param:,}  (= 4 × 384²)")

    with torch.no_grad():
        attn.flash = False; y_manual = attn(x)
        attn.flash = True;  y_flash = attn(x)
    print("y:", tuple(y_flash.shape))
    print("manual ≈ flash:", torch.allclose(y_manual, y_flash, atol=1e-5),
          f"| selisih maks {(y_manual - y_flash).abs().max().item():.1e}")

    # ── Kecepatan dan memori puncak (forward saja, fp32) ──
    for flash in [False, True]:
        attn.flash = flash
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        awal = mem_mb()
        with torch.no_grad():
            t = bench(lambda: attn(x))
        print(f"{'flash ' if flash else 'manual'}: {t * 1000:5.2f} ms | memori tambahan puncak {peak_mb() - awal:5.0f} MB")
    ```

??? example "Code for step 3: causal test"

    ```python
    # ── Uji causal: ubah token di posisi 100, lihat output mana yang berubah ──
    #   x_ubah : salinan x, tetapi vektor di posisi 100 diganti angka acak
    #   kalau mask benar: output posisi 0..99 TIDAK berubah, posisi 100..255 berubah
    attn.flash = True
    x_ubah = x.clone()
    x_ubah[:, 100] = torch.randn_like(x_ubah[:, 100])
    with torch.no_grad():
        selisih = (attn(x_ubah) - attn(x)).abs().amax(dim=(0, 2))   # [256], selisih terbesar per posisi
    print(f"posisi   0– 99: selisih maks = {selisih[:100].max().item():.1e}")
    print(f"posisi 100–255: selisih maks = {selisih[100:].max().item():.1e}")
    print("masa depan tidak bocor ke masa lalu:", selisih[:100].max().item() == 0)
    ```

**Result (Measured).**

| Path | Forward time | Extra peak memory |
|---|---|---|
| manual | 8.14 ms | 156 MB |
| flash | 4.70 ms | 60 MB |

| Measure | Value |
|---|---|
| attention parameters per Block | 589,824 |
| score matrix `[32, 6, 256, 256]` in fp32 | 48 MB |
| largest difference between manual and flash | 7.2 × 10⁻⁷ |
| causal test: largest difference at positions 0–99 | 0 |
| causal test: largest difference at positions 100–255 | 0.22 |

**How to read the result:**

- 589,824 = 4 × 384² (Formula): `c_attn` holds 3 × 384² for q, k, v and `c_proj` holds 384². The number of heads does not change the parameter count.
- The flash path is 1.7 times faster (8.14 / 4.70; Formula) and saves 96 MB. That gap equals 2 × 48 MB, the score matrix and the softmax output that the manual path stores. The size of this matrix grows with T², so the saving grows quickly as context length increases. The model uses the flash path from here on.
- The difference of 7.2 × 10⁻⁷ comes from fp32 rounding: the two paths add numbers in a different order.
- The causal test passes: outputs at positions 0–99 do not change at all, not just a little. With a wrong mask, the model could see the answer during training, the loss would drop very fast, and the model would fail at generation. This mistake raises no error, so it has to be tested directly.

This cell uses fp32 input, so PyTorch probably picks the memory-efficient attention kernel rather than the FlashAttention kernel, which only accepts fp16 or bf16 (Estimate; the kernel in use is not printed). The idea is similar: the score matrix is never stored whole. How these kernels work is covered on the [Attention at inference](../teori/sistem.md) page.

## Step 4: MLP, Block, and the full GPT

Attention only moves information between tokens. This step adds the missing components and assembles everything into a model that takes `xb` and returns a loss.

```mermaid
flowchart TB
  X0["x (residual stream)"] --> N1[LayerNorm] --> A[attention] --> P1(("+"))
  X0 --> P1
  P1 --> N2[LayerNorm] --> M["MLP 384 → 1536 → 384"] --> P2(("+"))
  P1 --> P2
  P2 --> X1[x to the next Block]
```

### MLP and LayerNorm

**Concept.** The MLP is an `nn.Linear` of 384 → 1,536, the non-linear function GELU, then an `nn.Linear` of 1,536 → 384. It is applied to every token separately: attention mixes information between tokens, the MLP processes information inside each token. The 4 times width (1,536) comes from the Transformer paper and GPT-2 (Literature). Without GELU, two consecutive `nn.Linear` layers equal a single `nn.Linear`, because the product of two matrices is again one matrix. Much of a model's factual knowledge is stored in the MLP weights (Literature: Geva et al., 2021).

LayerNorm normalizes each token: subtract the mean of its 384 numbers, divide by their std, then multiply by `gamma` (384 trained numbers, initial value 1):

$$\text{LN}(x) = \gamma \cdot \frac{x - \text{mean}(x)}{\sqrt{\text{variance}(x) + \epsilon}}$$

The small number ε = 10⁻⁵ prevents division by 0. LayerNorm is needed because every Block adds its output to `x`, so the scale of the numbers in `x` can grow or differ widely between tokens. Our model uses `bias=False`, so there is no shift parameter. Llama and Qwen use RMSNorm, a version without mean subtraction (Literature).

**Experiment.** ReLU and GELU are compared on seven numbers. For the MLP, the token at position 100 is changed and we see which output positions change. For LayerNorm, token 0 is shrunk 10 times and token 1 enlarged 10 times before normalizing.

??? example "Code for step 4: MLP, ReLU versus GELU, MLP per token"

    ```python
    # ── 1. MLP: dua Linear dengan GELU di tengah ──
    #   c_fc   : Linear 384 → 1536 (4× lebih lebar)
    #   gelu   : fungsi non-linear, diterapkan ke setiap angka satu per satu
    #   c_proj : Linear 1536 → 384, kembali ke ukuran semula
    class MLP(nn.Module):
        def __init__(self, n_embd):
            super().__init__()
            self.c_fc = nn.Linear(n_embd, 4 * n_embd, bias=False)
            self.gelu = nn.GELU()
            self.c_proj = nn.Linear(4 * n_embd, n_embd, bias=False)

        def forward(self, x):                  # x : [B, T, 384]
            h = self.gelu(self.c_fc(x))        # h : [B, T, 1536]
            return self.c_proj(h)              # → [B, T, 384]

    set_seed(42)
    mlp = MLP(N_EMBD).to(device)
    print(f"parameter MLP: {sum(p.numel() for p in mlp.parameters()):,}  (= 8 × 384²)")
    with torch.no_grad():
        print("x", tuple(x.shape), "→ mlp(x)", tuple(mlp(x).shape))

    # ── 2. GELU vs ReLU: apa yang dilakukan fungsi non-linear ──
    #   ReLU: angka negatif → 0, positif tetap
    #   GELU: mirip ReLU tetapi halus; negatif kecil masih sedikit "lolos"
    z = torch.tensor([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    print("\nz    :", z.numpy())
    print("ReLU :", F.relu(z).numpy().round(3))
    print("GELU :", F.gelu(z).numpy().round(3))

    # ── 3. Bukti: MLP memproses setiap token SENDIRI-SENDIRI ──
    #   Latar belakang: nn.Linear pada tensor [B, T, 384] hanya mengalikan SUMBU TERAKHIR (384).
    #   Artinya, untuk setiap (b, t), vektor x[b, t] (384 angka) dikalikan dengan weight yang SAMA,
    #   tanpa melihat x[b, t-1] atau token lain. GELU juga bekerja per angka.
    #   Jadi MLP ≈ menjalankan fungsi yang sama 32 × 256 = 8.192 kali, sekali untuk setiap token.
    #   (Attention berbeda: skor q·k menghubungkan token i dengan token j.)

    # 3a. MLP pada seluruh batch vs MLP pada SATU vektor token saja → harus sama
    #     x[0, 5]      : [384], vektor token 'Pada' saja, tanpa token lain
    #     satu_token   : mlp dari vektor itu sendirian
    #     dari_batch   : baris yang sama dari mlp(x) seluruh batch
    with torch.no_grad():
        satu_token = mlp(x[0, 5])
        dari_batch = mlp(x)[0, 5]
    print("\nmlp(1 token sendirian) == mlp(batch)[0, 5]:", torch.allclose(satu_token, dari_batch, atol=1e-5))

    # 3b. Ubah token di posisi 100 → output MLP hanya berubah di posisi 100
    #     (bandingkan dengan attention di 3f: posisi 100..255 ikut berubah)
    x_ubah = x.clone()
    x_ubah[:, 100] = torch.randn_like(x_ubah[:, 100])
    with torch.no_grad():
        beda = (mlp(x_ubah) - mlp(x)).abs().amax(dim=(0, 2))     # [256]
    berubah = (beda > 0).nonzero().flatten().tolist()
    print("posisi yang outputnya berubah:", berubah)
    ```

??? example "Code for step 4: LayerNorm"

    ```python
    # ── 1. LayerNorm: normalisasi vektor SETIAP token ──
    #   untuk setiap token: kurangi rata-rata 384 angkanya, bagi dengan std-nya
    #   → setiap token rata-rata 0, std 1
    #   lalu dikalikan gamma dan ditambah beta (dipelajari; awalnya 1 dan 0)
    ln = nn.LayerNorm(N_EMBD, bias=False).to(device)
    print("parameter LayerNorm:", sum(p.numel() for p in ln.parameters()), "(gamma saja, 384 angka)")

    # ── 2. Buat input yang skalanya tidak rata antar token ──
    #   x_skala : x dengan token 0 dikecilkan 10×, token 1 dibesarkan 10×
    x_skala = x.detach().clone()
    x_skala[:, 0] *= 0.1
    x_skala[:, 1] *= 10
    with torch.no_grad():
        x_norm = ln(x_skala)

    print("\n               rata-rata    std")
    for t in range(3):
        print(f"token {t} sebelum: {x_skala[0, t].mean():+8.3f} {x_skala[0, t].std():8.3f}"
              f"   | sesudah: {x_norm[0, t].mean():+7.3f} {x_norm[0, t].std():6.3f}")

    # ── 3. Sama dengan rumus manual ──
    #   (x - rata-rata) / √(variance + eps), dihitung di sumbu terakhir (384 angka)
    mu = x_skala.mean(-1, keepdim=True)
    var = x_skala.var(-1, keepdim=True, unbiased=False)
    manual = (x_skala - mu) / torch.sqrt(var + 1e-5)
    print("\nmanual == nn.LayerNorm:", torch.allclose(manual, x_norm, atol=1e-5))
    ```

**Result (Measured).** MLP parameters 1,179,648; LayerNorm parameters 384. Changing the token at position 100 changes only the output at position 100.

| z | −3 | −1 | −0.5 | 0 | 0.5 | 1 | 3 |
|---|---|---|---|---|---|---|---|
| ReLU | 0 | 0 | 0 | 0 | 0.5 | 1 | 3 |
| GELU | −0.004 | −0.159 | −0.154 | 0 | 0.346 | 0.841 | 2.996 |

| Token | Mean before | Std before | Mean after | Std after |
|---|---|---|---|---|
| 0 | −0.002 | 0.146 | 0.000 | 1.001 |
| 1 | +0.826 | 14.055 | 0.000 | 1.001 |
| 2 | −0.018 | 1.471 | 0.000 | 1.001 |

**How to read the result:**

- 1,179,648 = 384 × 1,536 + 1,536 × 384 = 8 × 384² (Formula). The MLP is twice the size of attention, so most of each Block's parameters are in the MLP.
- For −0.5, ReLU gives 0 while GELU gives −0.154, so the gradient for small negative numbers is not cut to 0. For large numbers such as 3, the two are almost the same.
- In the attention causal test, changing position 100 changed outputs at positions 100–255. In the MLP only position 100 itself changes, so the MLP does not look at other tokens.
- The std of token 1 is about 96 times that of token 0 (14.055 / 0.146; Formula). After LayerNorm both have std 1. The vector's direction stays; only its scale is made uniform.

### Block and residual connection

**Concept.** One Block has two lines:

```python
x = x + attn(ln_1(x))     # token mengambil informasi dari token sebelumnya
x = x + mlp(ln_2(x))      # setiap token mengolah informasinya sendiri
```

The `x + ...` part is the residual connection. The outputs of attention and MLP are added to `x`, not put in its place, so the original vector is always available on the main path (the residual stream). In the backward pass this addition gives the gradient a direct path from the loss to the first layer, so models with tens to hundreds of layers can still be trained. This layout is called pre-LN: LayerNorm sits inside the branch, so the main path is never normalized. The original Transformer paper used post-LN; GPT-2 and later models use pre-LN because training is more stable (Literature: Xiong et al., 2020).

**Experiment.** 24 Blocks with random weights are stacked and run on one chunk, once without residual and once with residual. After Blocks 1, 6, 12, and 24 we measure two things: the mean cosine similarity between different tokens (close to 1 means all tokens have become the same vector), and the mean cosine similarity of each token with its own input (close to 0 means the output no longer relates to the original token).

??? example "Code for step 4: the Block class and the no-residual experiment"

    ```python
    # ── 1. Block: pre-LayerNorm + residual connection ──
    #   x = x + attn(ln_1(x))   → token mengumpulkan informasi dari token sebelumnya
    #   x = x + mlp(ln_2(x))    → setiap token mengolah informasinya sendiri
    #   "x + ..." = residual: hasil sub-layer DITAMBAHKAN ke x, bukan mengganti x
    class Block(nn.Module):
        def __init__(self, n_embd, n_head, block_size):
            super().__init__()
            self.ln_1 = nn.LayerNorm(n_embd, bias=False)
            self.attn = CausalSelfAttention(n_embd, n_head, block_size)
            self.ln_2 = nn.LayerNorm(n_embd, bias=False)
            self.mlp = MLP(n_embd)

        def forward(self, x, residual=True):
            if residual:
                x = x + self.attn(self.ln_1(x))
                x = x + self.mlp(self.ln_2(x))
            else:                                   # hanya untuk eksperimen di bawah
                x = self.attn(self.ln_1(x))
                x = self.mlp(self.ln_2(x))
            return x

    set_seed(42)
    blk = Block(N_EMBD, N_HEAD, BLOCK_SIZE).to(device)
    print(f"parameter 1 block: {sum(p.numel() for p in blk.parameters()):,}  (≈ 12 × 384²)")

    # ── 2. Eksperimen: kenapa residual perlu? ──
    #   tumpuk 24 block (bobot acak), jalankan 1 potongan, lalu ukur setelah block 1, 6, 12, 24:
    #   antar_token : rata-rata kemiripan (cosine) antara vektor token-token BERBEDA
    #                 1.0 = semua token jadi vektor yang sama → informasi token hilang
    #   ke_input    : kemiripan output setiap token dengan vektor input token itu sendiri
    #                 ≈ 0 = output tidak lagi berhubungan dengan token aslinya
    def test_residual(residual, n_block=24):
        set_seed(42)
        blocks = nn.ModuleList([Block(N_EMBD, N_HEAD, BLOCK_SIZE) for _ in range(n_block)]).to(device)
        h0 = x.detach()[:1]                         # 1 potongan: [1, 256, 384]
        h = h0
        with torch.no_grad():
            for i, b in enumerate(blocks, start=1):
                h = b(h, residual=residual)
                if i in (1, 6, 12, 24):
                    v = F.normalize(h[0], dim=-1)                       # [256, 384], panjang 1
                    cs = v @ v.T                                        # [256, 256] kemiripan semua pasangan
                    antar_token = (cs.sum() - cs.diag().sum()) / (T * (T - 1))
                    ke_input = F.cosine_similarity(h[0], h0[0], dim=-1).mean()
                    print(f"  setelah block {i:2}: antar_token = {antar_token:.3f} | ke_input = {ke_input:+.3f}")

    for r in [False, True]:
        print(f"residual = {r}")
        test_residual(r)
    ```

**Result (Measured).** Parameters of one Block: 1,770,240.

| After Block | No residual: between tokens | No residual: to input | With residual: between tokens | With residual: to input |
|---|---|---|---|---|
| 1 | 0.672 | +0.010 | 0.010 | +0.990 |
| 6 | 0.958 | 0.000 | 0.028 | +0.940 |
| 12 | 0.998 | +0.004 | 0.053 | +0.887 |
| 24 | 1.000 | −0.006 | 0.115 | +0.795 |

**How to read the result:**

- Without residual, after a single Block the output already has no relation to the input (+0.010). After 24 Blocks, all 256 tokens have become the same vector (1.000), and the model cannot possibly guess the next token. Attention computes weighted averages, and averages of averages taken over and over become more and more uniform.
- With residual, after 24 Blocks every token is still different (0.115) and still carries its original information (0.795).
- 1,770,240 = 589,824 (attention) + 1,179,648 (MLP) + 768 (2 LayerNorms × 384) (Formula). The quick rule of 12 × d² per Block holds for GPTs in general and is useful for estimating model size.

### The `GPT` class and the loss before training

**Concept.** All components are assembled in the `GPT` class, with sizes stored in `GPTConfig` (`vocab_size=4001`, `block_size=256`, `n_layer=6`, `n_head=6`, `n_embd=384`, `pos="learned"`). Module 2B uses the `pos` field to swap the position method. New parts:

- `ln_f`, a LayerNorm after the last Block, and `lm_head`, an `nn.Linear` of 384 → 4,001 that produces the logits.
- **Weight tying:** `lm_head` uses the same matrix as the token embedding (Literature: Press and Wolf, 2017).
- **Initialization:** all weights start random with std 0.02, as in GPT-2. The last `nn.Linear` in attention and MLP is scaled down further by 1/√(2 × 6), because 12 branches add their outputs to the residual stream.

**Cross-entropy loss** for one question is −ln(probability the model gives to the correct answer):

| Probability of the correct answer | Loss (Formula) |
|---|---|
| 1.0 (confident and right) | 0 |
| 0.5 | 0.69 |
| 1/4,001 (uniform guess) | 8.29 |
| 0.0001 (confident and wrong) | 9.21 |

With small initial weights, the logits are close to 0 and the first guesses are nearly uniform. The initial loss should be close to ln(4,001). If it is much larger, say 15, the initialization is too large and the model is "confident and wrong".

??? example "Code for step 4: GPTConfig, the GPT class, and the parameter count"

    ```python
    from dataclasses import dataclass

    # ── 1. Konfigurasi model: semua ukuran di satu tempat ──
    #   pos : cara memberi informasi posisi. Sekarang hanya "learned";
    #         di Bagian B kita tambahkan "sinusoidal", "rope", "alibi" tanpa mengubah bagian lain
    @dataclass
    class GPTConfig:
        vocab_size: int = VOCAB_SIZE    # 4001
        block_size: int = BLOCK_SIZE    # 256
        n_layer: int = 6
        n_head: int = 6
        n_embd: int = 384
        pos: str = "learned"

    # ── 2. GPT: embedding → 6 block → LayerNorm akhir → lm_head ──
    #   wte     : embedding token [4001, 384]          (Cell 8)
    #   wpe     : embedding posisi [256, 384]          (Cell 9)
    #   h       : 6 Block                              (Cell 16)
    #   ln_f    : LayerNorm terakhir
    #   lm_head : Linear 384 → 4001, skor untuk setiap kandidat token berikutnya
    #             weight-nya DIBAGI dengan wte (weight tying), lihat penjelasan
    class GPT(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.cfg = cfg
            self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
            if cfg.pos == "learned":
                self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
            self.h = nn.ModuleList([Block(cfg.n_embd, cfg.n_head, cfg.block_size) for _ in range(cfg.n_layer)])
            self.ln_f = nn.LayerNorm(cfg.n_embd, bias=False)
            self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
            self.lm_head.weight = self.wte.weight          # weight tying

            # inisialisasi: semua weight ~ N(0, 0.02); c_proj diperkecil 1/√(2 × n_layer)
            self.apply(self._init_weights)
            for nama, p in self.named_parameters():
                if nama.endswith("c_proj.weight"):
                    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

        def _init_weights(self, m):
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        def forward(self, idx, targets=None):
            B, T = idx.shape                                        # [32, 256]
            x = self.wte(idx)                                       # [32, 256, 384]
            if self.cfg.pos == "learned":
                x = x + self.wpe(torch.arange(T, device=idx.device))
            for block in self.h:
                x = block(x)                                        # [32, 256, 384]
            x = self.ln_f(x)
            logits = self.lm_head(x)                                # [32, 256, 4001]
            loss = None
            if targets is not None:
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            return logits, loss

    # ── 3. Buat model, hitung parameter per bagian ──
    set_seed(42)
    cfg = GPTConfig()
    model = GPT(cfg).to(device)
    count_params = lambda m: sum(p.numel() for p in m.parameters())
    print(cfg)
    print(f"\nwte (= lm_head) : {count_params(model.wte):>11,}")
    print(f"wpe             : {count_params(model.wpe):>11,}")
    print(f"6 block         : {count_params(model.h):>11,}   ({count_params(model.h[0]):,} per block)")
    print(f"ln_f            : {count_params(model.ln_f):>11,}")
    print(f"TOTAL           : {count_params(model):>11,}")
    print("\nlm_head.weight adalah wte.weight yang sama?", model.lm_head.weight is model.wte.weight)
    ```

??? example "Code for step 4: first forward pass and the loss before training"

    ```python
    # ── 1. Forward pertama: model belum dilatih ──
    #   logits : [32, 256, 4001], skor mentah untuk 4.001 kandidat di setiap posisi
    #   loss   : cross-entropy rata-rata dari 8.192 soal tebak-token
    with torch.no_grad():
        logits, loss = model(xb, yb)
    print("logits:", tuple(logits.shape), f"= {logits.numel() * 4 / 2**20:.0f} MB (fp32)")
    print(f"loss awal       : {loss.item():.3f}")
    print(f"ln(VOCAB_SIZE)  : {math.log(VOCAB_SIZE):.3f}   ← loss kalau menebak rata (1/4001 per token)")

    # ── 2. Cross-entropy = −ln(peluang yang diberikan ke jawaban benar) ──
    #   ambil soal pertama: potongan 0, posisi 0. Jawaban benar = yb[0, 0]
    #   probs   : [4001], softmax dari logits → peluang setiap token, jumlahnya 1
    #   p_benar : peluang yang diberikan model ke token jawaban
    probs = F.softmax(logits[0, 0], dim=-1)
    jawaban = yb[0, 0].item()
    p_benar = probs[jawaban].item()
    print(f"\nsoal 1: konteks {decode([xb[0, 0].item()])!r} → jawaban {decode([jawaban])!r}")
    print(f"  peluang ke jawaban : {p_benar:.6f}  (1/4001 = {1 / VOCAB_SIZE:.6f})")
    print(f"  −ln(peluang)       : {-math.log(p_benar):.3f}")

    # ── 3. Tebakan model sekarang: 5 token dengan peluang terbesar ──
    top = probs.topk(5)
    print("  5 tebakan teratas  :", [(decode([i]), round(p, 5)) for i, p in zip(top.indices.tolist(), top.values.tolist())])
    ```

**Result (Measured).**

| Part | Parameters |
|---|---|
| `wte`, token embedding (also used as `lm_head`) | 1,536,384 |
| `wpe`, position embedding | 98,304 |
| 6 Blocks × 1,770,240 | 10,621,440 |
| `ln_f` | 384 |
| Total | 12,256,512 |

The initial loss on one batch is 8.334, while ln(4,001) = 8.294. The `logits` tensor has shape `(32, 256, 4001)` and takes 125 MB (fp32).

**How to read the result:**

- Without weight tying, the model would have 1,536,384 more parameters. 87% of the parameters are in the Blocks (10,621,440 / 12,256,512; Formula). With a vocabulary the size of Qwen's (about 151 thousand tokens; Literature), the embedding alone would be 151,000 × 384 ≈ 58 million parameters (Formula).
- A loss of 8.334 close to 8.294 means the initialization is right: the model knows nothing yet and guesses almost uniformly.
- 125 MB = 32 × 256 × 4,001 numbers × 4 bytes = 131,104,768 bytes (Formula), larger than the activations of any single layer. The logits grow with B × T × V, so a large vocabulary also costs memory at every step.

### One training step: fp32 versus bf16

**Concept.** One training step is a forward pass, a backward pass, then a weight update. With bf16 autocast (mixed precision), weights stay in fp32, but matrix multiplications run in bf16, which can use Tensor Cores ([Module 0](modul0.md)). Rounding-sensitive operations such as softmax, LayerNorm, and cross-entropy stay in fp32. The FLOP count of one step is estimated with the formula 6 × N × D, where N is the number of parameters and D the number of tokens (Literature: Kaplan et al., 2020). The formula does not count the multiplications inside attention.

**Experiment.** Forward and backward for one batch of 8,192 tokens are timed with `bench`, once in fp32 and once with bf16 autocast.

??? example "Code for step 4: one training step, fp32 versus bf16"

    ```python
    # ── Satu langkah training (forward + backward): waktu dan memori ──
    #   fp32 vs bf16 autocast (Modul 0 langkah 3): bf16 dipakai untuk perkalian matriks,
    #   weight tetap disimpan fp32
    #   tok/s : token yang diproses per detik = 8.192 / waktu
    def make_train_step(dtype):
        def f():
            with torch.autocast("cuda", dtype=dtype, enabled=(dtype != torch.float32)):
                _, l = model(xb, yb)
            l.backward()
            model.zero_grad(set_to_none=True)
        return f

    hasil = {}
    for nama, dt in [("fp32", torch.float32), ("bf16", torch.bfloat16)]:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        awal = mem_mb()
        t = bench(make_train_step(dt))
        hasil[nama] = t
        print(f"{nama}: {t * 1000:6.1f} ms/langkah | {BATCH_SIZE * BLOCK_SIZE / t:9,.0f} tok/s"
              f" | memori tambahan puncak {peak_mb() - awal:5.0f} MB")
    print(f"\nbf16 {hasil['fp32'] / hasil['bf16']:.1f}× lebih cepat")

    # perkiraan: 6 × parameter × token (Modul 0) → TFLOPS yang benar-benar tercapai
    n_param = sum(p.numel() for p in model.parameters())
    flop = 6 * n_param * BATCH_SIZE * BLOCK_SIZE
    print(f"≈ {flop / hasil['bf16'] / 1e12:.1f} TFLOPS tercapai (bf16), tanpa menghitung attention")
    ```

**Result (Measured).**

| Format | Time per step | Tokens per second | Extra peak memory |
|---|---|---|---|
| fp32 | 244.1 ms | 33,565 | 1,690 MB |
| bf16 | 81.1 ms | 101,019 | 1,077 MB |

**How to read the result:**

- bf16 is 3.0 times faster (244.1 / 81.1; Formula) and uses 613 MB less, because the activations stored for the backward pass take 2 bytes per number instead of 4. From Step 5 on, training always uses bf16.
- Achieved TFLOPS: 6 × 12,256,512 × 8,192 = 6.02 × 10¹¹ FLOP per step, divided by 0.0811 seconds = 7.4 TFLOPS (Formula). That is about 35% of the measured bf16 matmul speed in Module 0 (21.2 TFLOPS). The rest goes to operations that are not large matrix multiplications: softmax, LayerNorm, GELU, cross-entropy, and many small kernel launches. Official MFU is computed against the GPU's theoretical peak, so the 35% here is a rough version. The PaLM report (2022) gives an MFU of 46% for training a large model on data-centre GPUs (Literature).
- Extra peak memory is about 1.1 GB of the 6 GB of GPU memory, so the batch could still be made larger if needed.

## Step 5: training, evaluation, and generation

**Concept.** The model is complete but still guesses uniformly. Training repeats the same step thousands of times: take a batch, compute the loss, compute the gradient, then move every weight a little in the direction that lowers the loss. These settings are used unchanged for every position method in Module 2B:

| Setting | Value | Note |
|---|---|---|
| batch | 32 × 256 = 8,192 tokens | Step 2 |
| number of steps | 3,000 | 3,000 × 8,192 = 24,576,000 tokens, about 0.29 epoch (Formula) |
| learning rate | 1e-3 down to 1e-4, warmup 200 steps | warmup then cosine decay |
| optimizer | AdamW, `betas = (0.9, 0.95)`, weight decay 0.1 | weight decay on matrices only |
| gradient clipping | 1.0 | |
| precision | bf16 autocast | Step 4 |
| seed | 42 | |

### Learning rate schedule and AdamW

**Concept.** The learning rate sets how far the weights move per step. Too large and the loss jumps up and down or becomes `nan`; too small and 3,000 steps are not enough.

| Phase | Steps | Learning rate | Reason |
|---|---|---|---|
| warmup | 0–199 | rises linearly from 5e-6 to 1e-3 | weights are still random and gradients large (`grad_norm` 4.79 at step 0), and AdamW has no good estimate of the gradient scale yet |
| cosine decay | 200–2,999 | falls along a cosine curve to 1e-4 | large updates early to get close to good weights quickly; small updates late so as not to jump past the best point |

The maximum learning rate of 1e-3 matches the Shakespeare config in nanoGPT; large models use smaller values, for example 3e-4 for LLaMA 7B (Literature: Touvron et al., 2023).

AdamW keeps two records for every parameter: `m`, the running mean of recent gradients (momentum), and `v`, the running mean of squared gradients, so each parameter moves according to its own gradient scale. `betas = (0.9, 0.95)` means `m` roughly remembers the last 10 steps and `v` roughly 20 steps (Formula, rough estimate). The value 0.95 is used in GPT-3, LLaMA, and nanoGPT (Literature). Weight decay of 0.1 is applied to matrices only. LayerNorm's `gamma` is not decayed, because a value of 1 means "change nothing" and pulling it towards 0 would switch off the LayerNorm output.

??? example "Code for step 5: free memory and the learning rate schedule"

    ```python
    # ── 1. Bersihkan tensor demo dari langkah 3–4 supaya VRAM lega untuk training ──
    #   globals().pop(nama, None): hapus variabel kalau ada, abaikan kalau tidak ada
    for nama in ["e", "x", "x6", "x_ubah", "x_skala", "x_norm", "qkv", "Q", "K", "V", "Qh", "Kh", "Vh",
                 "skor_h", "att_h", "y_h", "y_t", "y_gabung", "out_attn", "y_manual", "y_flash",
                 "logits", "probs", "attn", "mlp", "blk", "c_attn", "c_proj", "model"]:
        globals().pop(nama, None)
    import gc; gc.collect(); torch.cuda.empty_cache()
    print(f"VRAM terpakai tensor sekarang: {mem_mb():.0f} MB")

    # ── 2. Learning rate schedule: warmup linear lalu cosine turun ──
    #   LR_MAX     : learning rate tertinggi
    #   LR_MIN     : learning rate di akhir = LR_MAX / 10
    #   WARMUP     : jumlah langkah awal untuk naik dari ±0 ke LR_MAX
    #   MAX_STEPS  : total langkah training
    LR_MAX, LR_MIN = 1e-3, 1e-4
    WARMUP, MAX_STEPS = 200, 3000

    def get_lr(step):
        if step < WARMUP:                                      # 1) naik linear
            return LR_MAX * (step + 1) / WARMUP
        rasio = (step - WARMUP) / (MAX_STEPS - WARMUP)         # 0 → 1
        coeff = 0.5 * (1 + math.cos(math.pi * rasio))          # 1 → 0 mengikuti kurva cosine
        return LR_MIN + coeff * (LR_MAX - LR_MIN)              # 2) turun halus ke LR_MIN

    for s in [0, 100, 199, 200, 1000, 1600, 2500, 2999]:
        print(f"step {s:5}: lr = {get_lr(s):.2e}")

    import matplotlib.pyplot as plt
    plt.figure(figsize=(6, 2.5))
    plt.plot([get_lr(s) for s in range(MAX_STEPS)])
    plt.xlabel("step"); plt.ylabel("learning rate"); plt.title("warmup + cosine"); plt.grid(alpha=0.3)
    plt.show()
    ```

??? example "Code for step 5: the AdamW optimizer with two parameter groups"

    ```python
    # ── Optimizer AdamW dengan 2 kelompok parameter ──
    #   decay    : weight berdimensi ≥ 2 (matriks Linear, embedding) → dikenai weight decay
    #   no_decay : parameter 1 dimensi (gamma LayerNorm) → tanpa weight decay
    #   betas    : (0.9, 0.95) → seberapa panjang "ingatan" Adam untuk gradien dan kuadratnya
    #   fused    : kernel CUDA gabungan, lebih cepat
    def make_optimizer(model, lr=LR_MAX, weight_decay=0.1):
        params = [p for p in model.parameters() if p.requires_grad]
        decay = [p for p in params if p.dim() >= 2]
        no_decay = [p for p in params if p.dim() < 2]
        grup = [{"params": decay, "weight_decay": weight_decay},
                {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(grup, lr=lr, betas=(0.9, 0.95), fused=True), decay, no_decay

    set_seed(42)
    model = GPT(GPTConfig()).to(device)
    opt, decay, no_decay = make_optimizer(model)
    print(f"decay   : {len(decay):2} tensor, {sum(p.numel() for p in decay):>11,} parameter")
    print(f"no_decay: {len(no_decay):2} tensor, {sum(p.numel() for p in no_decay):>11,} parameter")

    # ── Memori untuk training (Modul 0): weight + gradien + 2 state Adam, semuanya fp32 ──
    #   4 byte × 4 salinan = 16 byte per parameter
    n_param = sum(p.numel() for p in model.parameters())
    print(f"\nweight+grad+Adam: {n_param:,} × 16 byte = {n_param * 16 / 2**20:.0f} MB")
    ```

**Result (Measured).** The learning rate at step 1,000 is 8.31e-4. The `decay` group holds 26 tensors with 12,251,520 parameters, the `no_decay` group 13 tensors with 4,992 parameters, and the memory for weights, gradients, and the two AdamW records is 187 MB.

**How to read the result:**

- Worked example for step 1,000 (Formula): ratio = (1,000 − 200) / (3,000 − 200) = 0.286; cos(π × 0.286) = 0.623; coefficient = 0.5 × (1 + 0.623) = 0.812; learning rate = 1e-4 + 0.812 × 9e-4 = 8.31e-4. This matches the measured value.
- 26 decay tensors = 6 Blocks × 4 `nn.Linear` + `wte` + `wpe`. 13 no_decay tensors = 6 Blocks × 2 LayerNorms + `ln_f`, and 13 × 384 = 4,992 (Formula).
- 187 MB = 12,256,512 × 16 bytes (weight, gradient, `m`, `v`, 4 bytes of fp32 each; Formula). For a 1 billion parameter model, this part alone becomes about 15 GB (Formula), more than this laptop GPU's memory.

### Evaluation: val loss, bits per byte, and three baselines

**Concept.** The function `evaluate(model)` computes the mean loss on the validation data. The validation chunks are always the same and in order, not random, so numbers can be compared directly between models. The validation data is split into 3,407 chunks of 256 tokens; in batches of 32 that is 106 full batches, so 3,392 chunks are scored (Formula).

Loss per token depends on the tokenizer. A tokenizer with longer tokens makes each guess harder, but there are fewer guesses. **Bits per byte** divides by the number of bytes of the original text, so models with different tokenizers, and even file compressors, are scored in the same unit:

$$\text{bpb} = \frac{\text{loss} / \ln 2}{\text{bytes per token}}$$

The validation data has 2,891,446 bytes / 872,246 tokens = 3.315 bytes per token (Formula). The baselines are the untrained model, a unigram model (token frequencies in the train data, without context), and gzip and xz, two ordinary file compressors. A good language model is also a good compressor: tokens that are easy to guess can be stored in few bits.

**Experiment.** `train_model(GPTConfig(pos="learned"), "learned")` runs 3,000 steps, prints the train loss every 100 steps and the val loss on 20 batches every 250 steps, then computes the val loss on all validation data at the end. The weights are saved to `ckpt/modul2_learned.pt` and the result is logged to `results/modul2.csv`.

??? example "Code for step 5: evaluate, unigram, gzip, and xz"

    ```python
    # ── Evaluasi: val loss dan bits-per-byte (bpb) ──
    #   Selalu memakai potongan val yang SAMA dan berurutan (tidak acak), supaya angka antar
    #   checkpoint dan antar model bisa dibandingkan langsung.
    #   n_batch=None → seluruh data val (106 batch × 8.192 token)
    #   bpb = (loss / ln 2) / byte_per_token
    #     loss / ln 2     : loss dalam bit per token (ln → log2)
    #     byte_per_token  : 2.891.446 byte / 872.246 token = 3,31 (dari meta.json)
    BYTE_PER_TOKEN_VAL = meta["n_byte_val"] / meta["n_token_val"]

    @torch.no_grad()
    def evaluate(model, n_batch=None, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
        model.eval()
        n_potong = (len(val_data) - 1) // block_size           # 3.407 potongan tanpa tumpang tindih
        total_batch = n_potong // batch_size
        if n_batch is not None:
            total_batch = min(n_batch, total_batch)
        jumlah_loss = 0.0
        for b in range(total_batch):
            mulai = torch.arange(b * batch_size, (b + 1) * batch_size) * block_size
            xv = torch.stack([torch.from_numpy(val_data[i:i + block_size].astype(np.int64)) for i in mulai]).to(device)
            yv = torch.stack([torch.from_numpy(val_data[i + 1:i + 1 + block_size].astype(np.int64)) for i in mulai]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(xv, yv)
            jumlah_loss += loss.item()
        model.train()
        val_loss = jumlah_loss / total_batch
        bpb = val_loss / math.log(2) / BYTE_PER_TOKEN_VAL
        return val_loss, bpb

    t0 = time.perf_counter()
    vl, bpb = evaluate(model)
    print(f"model belum dilatih : val_loss = {vl:.3f} | bpb = {bpb:.3f} | {time.perf_counter() - t0:.1f} detik (seluruh val)")

    # ── Pembanding: model "frekuensi saja" (unigram) ──
    #   tebak setiap token hanya dari seberapa sering ia muncul di train, tanpa melihat konteks
    #   p[i] = jumlah token i di train / total. loss = rata-rata −ln p[token val]
    hitung_tok = np.bincount(train_data, minlength=VOCAB_SIZE).astype(np.float64) + 1   # +1 supaya tidak ada p = 0
    p_unigram = hitung_tok / hitung_tok.sum()
    loss_unigram = -np.log(p_unigram[val_data[1:]]).mean()
    print(f"unigram (frekuensi) : val_loss = {loss_unigram:.3f} | bpb = {loss_unigram / math.log(2) / BYTE_PER_TOKEN_VAL:.3f}")

    # ── Pembanding: kompresor file biasa pada teks val yang sama ──
    #   bpb kompresor = ukuran file terkompresi (bit) / ukuran teks asli (byte)
    #   teks_val : teks val asli (bytes), dibangun ulang dari token, tanpa <|eot|>
    import gzip, lzma
    teks_val = b"".join(vocab[i] for i in val_data.tolist() if i != EOT)
    print(f"\nteks val: {len(teks_val):,} byte (sama dengan meta n_byte_val = {meta['n_byte_val']:,})")
    for nama_k, kompres in [("gzip -9", lambda d: gzip.compress(d, 9)), ("xz -9", lambda d: lzma.compress(d, preset=9))]:
        print(f"{nama_k:7}: bpb = {len(kompres(teks_val)) * 8 / len(teks_val):.3f}")
    ```

??? example "Code for step 5: the train_model function"

    ```python
    # ── Training loop, ditulis sebagai fungsi supaya bisa dipakai ulang di Bagian B ──
    #   cfg        : GPTConfig, misal GPTConfig(pos="rope") nanti
    #   nama       : label untuk log CSV dan file checkpoint
    #   eval_every : setiap berapa langkah val loss diukur (pakai 20 batch val supaya cepat)
    #   riwayat    : dict berisi list step, train_loss, val_loss → untuk grafik
    def train_model(cfg, nama, max_steps=MAX_STEPS, eval_every=250, log_every=100, seed=42):
        set_seed(seed)
        model = GPT(cfg).to(device)
        opt, _, _ = make_optimizer(model)
        riwayat = {"step": [], "train_loss": [], "val_step": [], "val_loss": []}
        torch.cuda.reset_peak_memory_stats()
        t_mulai = time.perf_counter()

        for step in range(max_steps):
            # 1) atur learning rate untuk langkah ini
            lr = get_lr(step)
            for g in opt.param_groups:
                g["lr"] = lr

            # 2) ambil batch, forward dalam bf16
            xb, yb = get_batch("train")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(xb, yb)

            # 3) backward → gradien; clip supaya satu batch aneh tidak merusak model
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            # 4) update weight
            opt.step()

            # 5) catat
            if step % log_every == 0 or step == max_steps - 1:
                riwayat["step"].append(step); riwayat["train_loss"].append(loss.item())
                dt = time.perf_counter() - t_mulai
                print(f"step {step:5} | loss {loss.item():.3f} | lr {lr:.1e} | grad_norm {norm:.2f} | {dt:5.0f} s")
            if (step > 0 and step % eval_every == 0) or step == max_steps - 1:
                vl, _ = evaluate(model, n_batch=20)
                riwayat["val_step"].append(step); riwayat["val_loss"].append(vl)
                print(f"           val_loss {vl:.3f}")

        durasi = time.perf_counter() - t_mulai
        tok_per_s = max_steps * BATCH_SIZE * BLOCK_SIZE / durasi
        vl, bpb = evaluate(model)                                  # eval akhir: seluruh val
        hasil = {"nama": nama, "pos": cfg.pos, "steps": max_steps, "val_loss": round(vl, 4),
                 "bpb": round(bpb, 4), "tok_per_s": round(tok_per_s), "peak_mb": round(peak_mb()),
                 "menit": round(durasi / 60, 1), "seed": seed}
        print(f"\nSELESAI {nama}: val_loss {vl:.3f} | bpb {bpb:.3f} | {tok_per_s:,.0f} tok/s"
              f" | puncak {peak_mb():.0f} MB | {durasi / 60:.1f} menit")
        return model, riwayat, hasil
    ```

??? example "Code for step 5: run training, save the checkpoint, and plot the loss"

    ```python
    # ── Jalankan training: model learned-position, 3.000 langkah (±4–5 menit) ──
    #   del model lama dulu supaya tidak ada 2 model di VRAM
    globals().pop("model", None); globals().pop("opt", None); torch.cuda.empty_cache()
    model, riwayat, hasil = train_model(GPTConfig(pos="learned"), nama="learned")
    log_result(hasil)

    # ── Simpan checkpoint untuk langkah 9 (uji konteks panjang) ──
    os.makedirs("ckpt", exist_ok=True)
    torch.save({"cfg": model.cfg.__dict__, "state": model.state_dict()}, "ckpt/modul2_learned.pt")
    print("tersimpan: ckpt/modul2_learned.pt")

    # ── Grafik loss ──
    plt.figure(figsize=(7, 3.5))
    plt.plot(riwayat["step"], riwayat["train_loss"], label="train (1 batch)", alpha=0.6)
    plt.plot(riwayat["val_step"], riwayat["val_loss"], "o-", label="val (20 batch)")
    plt.axhline(loss_unigram, color="gray", ls="--", label=f"unigram {loss_unigram:.2f}")
    plt.xlabel("step"); plt.ylabel("loss"); plt.ylim(2, 9); plt.legend(); plt.grid(alpha=0.3)
    plt.title("learned position, 12,3 juta parameter")
    plt.show()
    ```

**Result (Measured).**

| Step | Train loss (1 batch) | Val loss (20 batches) | Learning rate | `grad_norm` | Time |
|---|---|---|---|---|---|
| 0 | 8.353 | | 5.0e-6 | 4.79 | 0 seconds |
| 200 | 5.087 | 4.826 | 1.0e-3 | 0.78 | 16 seconds |
| 500 | 4.365 | 4.341 | 9.7e-4 | 0.74 | 37 seconds |
| 1,000 | 3.674 | 3.832 | 8.3e-4 | 0.75 | 73 seconds |
| 1,500 | 3.493 | 3.421 | 6.0e-4 | 0.81 | 108 seconds |
| 2,000 | 3.252 | 3.209 | 3.5e-4 | 0.83 | 144 seconds |
| 2,500 | 2.933 | 3.089 | 1.7e-4 | 0.80 | 179 seconds |
| 2,999 | 2.979 | 3.030 | 1.0e-4 | 0.81 | 215 seconds |

Final evaluation on all validation data: val loss 2.993, bpb 1.303, 114,247 tokens per second, peak memory 1,313 MB, duration 3.6 minutes.

![Bits per byte: untrained model, unigram, gzip, xz, and our GPT](../assets/charts/modul2_bpb.svg)

| Model or compressor | Val loss | bpb |
|---|---|---|
| untrained model | 8.345 | 3.632 |
| unigram | 6.901 | 3.003 |
| gzip -9 | | 2.673 |
| xz -9 | | 2.031 |
| our GPT, 3,000 steps | 2.993 | 1.303 |

**How to read the result:**

- bpb arithmetic (Formula): 2.993 / 0.693 = 4.32 bits per token, divided by 3.315 bytes per token = 1.303 bits per byte. The raw text uses 8 bits per byte; our model needs only 1.3 bits, 36% fewer than xz ((2.031 − 1.303) / 2.031; Formula).
- A loss of 2.993 means e^−2.993 ≈ 0.050 (Formula). As a geometric mean, the model gives about 5% probability to the correct answer, roughly like picking at random from 20 candidates, while the vocabulary has 4,001 tokens.
- Unigram (bpb 3.003) still loses to gzip, because gzip exploits repeated words and phrases, while unigram ignores context.
- `grad_norm` drops from 4.79 to about 0.8 and stays steady, a sign of healthy training.
- The train loss is jagged (between 2.67 and 3.13 in the last 500 steps) because each value comes from 1 batch. Train and val loss are almost equal, so there is no overfitting; the model has seen only 0.29 epoch.
- The val loss is still falling at the end (3.051 at step 2,750 to 3.030 at step 2,999), so longer training would give a better model. For the comparison in Module 2B this is fine, as long as every method gets the same 3,000 steps.
- These numbers come from one seed. Training again with another seed can give a slightly different val loss, so differences below about 0.02 between models in later modules count as ties.

### Generation and embeddings after training

**Concept.** Generation repeats three things: predict next-token probabilities, pick one token, append it to the text. The `generate` function uses only the logits of the last position, truncates the context to the last 256 tokens (the `wpe` limit), divides the logits by a temperature of 0.8 to make choices more confident, allows only the top 50 tokens (top-k), and then picks at random according to probability (sampling). Greedy decoding, which always picks the top token, makes small models tend to repeat the same phrase. Generation stops after 60 new tokens or when the model picks `<|eot|>`.

For the embeddings, the model was never told that Januari and Februari are similar; it was only trained to predict the next token. If the similarity shows up, the model found it on its own because both words appear in similar contexts, such as "pada tanggal 5 ___ 2010" ("on the date ___").

??? example "Code for step 5: the generate function"

    ```python
    # ── Generate: model menulis teks sendiri, satu token demi satu token ──
    #   idx         : [1, T] id token konteks awal (prompt)
    #   setiap langkah:
    #     1) potong konteks ke 256 token terakhir (batas wpe)
    #     2) forward → ambil logits posisi TERAKHIR saja → [4001]
    #     3) bagi dengan temperature, simpan hanya top_k skor tertinggi
    #     4) sampling 1 token sesuai peluang, tempel ke idx
    #     5) berhenti kalau token = <|eot|>
    @torch.no_grad()
    def generate(model, prompt, max_new_tokens=60, temperature=0.8, top_k=50, seed=0):
        model.eval()
        g = torch.Generator(device=device).manual_seed(seed)
        idx = torch.tensor([encode(prompt)], device=device)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -model.cfg.block_size:]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(idx_cond)
            logits = logits[:, -1, :].float() / temperature              # [1, 4001]
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")                    # selain top_k → peluang 0
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=g)                 # [1, 1]
            idx = torch.cat([idx, nxt], dim=1)
            if nxt.item() == EOT:
                break
        model.train()
        return decode(idx[0].tolist())

    for prompt in ["Pembangkit listrik tenaga uap", "Jakarta adalah", "Pada tahun 1945,"]:
        print("─" * 70)
        print(generate(model, prompt))
    ```

??? example "Code for step 5: embeddings after training"

    ```python
    # ── 1. Embedding setelah training: apakah kata yang mirip jadi berdekatan? ──
    #   sama dengan Cell 8, tetapi memakai model.wte (sudah dilatih)
    def similarity_trained(a, b):
        ia, ib = encode(a), encode(b)
        assert len(ia) == 1 and len(ib) == 1
        return F.cosine_similarity(model.wte.weight[ia[0]], model.wte.weight[ib[0]], dim=0).item()

    print("                              sebelum   sesudah")
    sebelum = {(" Januari", " Februari"): +0.036, (" kota", " desa"): -0.064, (" film", " kumbang"): -0.028}
    for (a, b), s in sebelum.items():
        print(f"similarity({a!r:11}, {b!r:11}) : {s:+.3f}    {similarity_trained(a, b):+.3f}")

    # ── 2. Tetangga terdekat: 5 token yang vektornya paling mirip ──
    #   W : [4001, 384] embedding, dinormalisasi panjang 1 → W @ W[i] = cosine ke semua token
    W = F.normalize(model.wte.weight.detach(), dim=-1)
    for kata in [" Januari", " kota", " sungai", " 1945"]:
        ids = encode(kata)
        if len(ids) != 1:
            print(f"\n{kata!r} bukan 1 token, dilewati"); continue
        cs = W @ W[ids[0]]
        top = cs.topk(6).indices.tolist()[1:]            # [0] adalah token itu sendiri
        print(f"\ntetangga {kata!r}:", [decode([i]) for i in top])
    ```

**Result (Measured).** Two of the three prompts, unedited (the model writes Indonesian):

```text
Pembangkit listrik tenaga uap, sehingga tidak dapat digunakan untuk menjaga sistem pemedahan pergerakan pembangkit yang diperluas.

Pembangkit listrik tenaga uap harus memiliki rasa listrik yang dapat dioperasikan di industri dan listrik, berfungsi
```

```text
Pada tahun 1945, ketika ia tidak pernah menjalankan tugas sebagai pilot pada Agustus 1941.

Referensi 

Kemudian pada tahun 1943
Tokoh dari Bandung
Politikus Indonesia
Anggota DPR RI 2019-2024
Anggota DPR RI 2019-2024
<|eot|>
```

| Pair | Before training | After training |
|---|---|---|
| `' Januari'`, `' Februari'` | +0.036 | +0.854 |
| `' kota'`, `' desa'` | −0.064 | +0.456 |
| `' film'`, `' kumbang'` | −0.028 | +0.078 |

| Word | 5 nearest neighbours |
|---|---|
| `' Januari'` | `' Februari'`, `' Maret'`, `' Desember'`, `' Agustus'`, `' November'` |
| `' kota'` | `' Kota'`, `' kawasan'`, `' sungai'`, `' desa'`, `' provinsi'` |
| `' sungai'` | `' Sungai'`, `'egunungan'`, `'gai'`, `' gunung'`, `' pantai'` |
| `' 1945'` | `' 1943'`, `' 1949'`, `' 194'`, `' 1975'`, `' 1992'` |

**How to read the result:**

- Spelling and grammar are almost always right, and the model copies the structure of a Wikipedia article: a Referensi (references) section, a list of categories at the end ("Tokoh dari Bandung", "Politikus Indonesia"), then `<|eot|>`. The topic also holds within a sentence: the power plant prompt continues with "pembangkit" (plant), "listrik" (electricity), "industri" (industry).
- Meaning and facts are not learned yet. "Rasa listrik" ("the taste of electricity") is well-formed but makes no sense, the years contradict each other, and the category lines repeat. This pattern is common in small models trained briefly: the form of the language comes first, while meaning and facts need much larger models and far more data.
- The similarity of Januari and Februari rises from 0.036 to 0.854, and all five neighbours of `' Januari'` are month names. Film and beetle stay close to 0 (0.078) because they are unrelated. The neighbours `'gai'` and `'egunungan'` are leftovers of how BPE splits "sungai" (river) and "pegunungan" (mountains).
- Generated text depends on the sampling seed and on GPU operations that are not fully deterministic, so training again can give different text.

## Summary

1. The corpus of 221,874 articles becomes 84,984,943 train tokens and 872,246 validation tokens, about 3.3 bytes per token, stored as `uint16` (Measured).
2. One batch of 32 × 256 holds 8,192 next-token questions at once, because the target is the input shifted by one token (Formula).
3. The √64 divisor keeps softmax spread out: the mean largest weight is 0.04, versus 0.75 without the divisor (Measured). The flash path is 1.7 times faster and saves 96 MB compared with manual attention (Measured).
4. Without residual connections, 24 Blocks turn all tokens into the same vector (cosine similarity 1.000); with residuals, tokens stay distinct (0.115) (Measured).
5. A GPT with 6 layers, 6 heads, and d = 384 has 12,256,512 parameters, about 12 × d² per Block (Measured and Formula). The initial loss is 8.334, close to ln(4,001) = 8.294 (Measured).
6. bf16 autocast is 3.0 times faster than fp32 (81.1 ms versus 244.1 ms per step) and reaches about 7.4 TFLOPS (Measured and Formula).
7. Training for 3,000 steps in 3.6 minutes gives val loss 2.993 and bpb 1.303, better than unigram (3.003), gzip (2.673), and xz (2.031) (Measured).
8. The model writes Indonesian with the right form but content that has no meaning yet, and embeddings of similar words move close together (Januari and Februari 0.854) from the next-token task alone (Measured).

This learned model (val loss 2.993) is the baseline for [Module 2B](modul2b.md), which tests sinusoidal, RoPE, and ALiBi with the same settings, including on text longer than 256 tokens.

## Exercises

1. The `.bin` files use `uint16`. Why is this type enough for our vocabulary but not for a vocabulary of about 151 thousand tokens like Qwen's?
2. If `y` equals `x` (we forgot to shift), what does the model learn and what happens to the loss?
3. If `BLOCK_SIZE` is raised from 256 to 1,024, how many MB is the fp32 score matrix `[32, 6, T, T]` for manual attention?
4. How many parameters would the model have with `n_layer = 12` and `n_embd = 768` (the size of GPT-2 small), using our vocabulary (4,001 tokens) and context length 256? Use the rule of 12 × d² per Block.
5. Another model with a different tokenizer gets a val loss of 3.40 on the same validation text. Is that model necessarily worse than ours (val loss 2.993)?

<details>
<summary>Answer</summary>

1. `uint16` stores numbers 0–65,535, and our largest id is 4,000. A vocabulary of 151 thousand tokens has ids up to about 151,000, more than 65,535, so it needs `uint32` (4 bytes). The file becomes twice as large.
2. The model only learns to copy the input to the output. The task is very easy, so the loss drops quickly towards 0, but the model cannot generate text. A loss that is too good should raise suspicion. That is why the shift is checked in Step 2.
3. 32 × 6 × 1,024 × 1,024 × 4 bytes = 805,306,368 bytes = 768 MB per matrix, 16 times the 48 MB for T = 256. The manual path stores two matrices (scores and softmax output), so about 1.5 GB for a single layer. With 6 layers and the backward pass, 6 GB of GPU memory is not enough, so the flash path is required.
4. Blocks: 12 × 12 × 768² = 84,934,656. Token embedding: 4,001 × 768 = 3,072,768. Position embedding: 256 × 768 = 196,608. Total about 88.2 million. GPT-2 small has 124 million parameters; most of the gap comes from GPT-2's vocabulary of 50,257 tokens (50,257 × 768 ≈ 38.6 million).
5. Not necessarily. Loss per token depends on the tokenizer, so we need that model's bytes per token on the same text to compute its bpb. At 2.7 bytes per token, bpb = 3.40 / 0.693 / 2.7 = 1.82, worse than our model (1.303). At 4.0 bytes per token, bpb = 1.23, better.

</details>

## Further reading

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Chapter 2 (text data, input and target pairs, token and position embeddings), Chapter 3 (attention, causal mask, multi-head), Chapter 4 (LayerNorm, GELU, shortcut or residual connections, the GPT class), Chapter 5 (pretraining, loss, temperature, top-k), Appendix D (warmup, cosine decay, gradient clipping) | follows almost the same order as this module, with PyTorch code and every tensor shape explained |
| Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Chapter 3, *Looking Inside Large Language Models* | many illustrations of the forward pass, token selection, and attention; good to read before Step 3 |
| Simon J. D. Prince, *Understanding Deep Learning*, MIT Press, 2023, free at [udlbook.github.io](https://udlbook.github.io/udlbook/) | Chapter 5 (loss functions, including cross-entropy), Chapter 6 (SGD, momentum, Adam), Chapter 11 (residual networks), Chapter 12 (transformers) | clear mathematics with figures, useful for the reasoning behind residual connections and normalization |
| Daniel Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition (draft), free at [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/) | the chapter on n-gram language models and the chapters on Transformers and large language models | explains where the unigram model and loss-based evaluation of language models come from |
| Jay Alammar, *The Illustrated Transformer* and *The Illustrated GPT-2*, [jalammar.github.io](https://jalammar.github.io/) | the whole posts | visualizations of query, key, value, multi-head, and the GPT-2 flow |
| Andrej Karpathy, video *Let's build GPT: from scratch, in code, spelled out* (2023) and the [nanoGPT](https://github.com/karpathy/nanoGPT) repository | the whole video; files `model.py`, `train.py`, `config/train_shakespeare_char.py` | builds a GPT very close to this module, line by line |
| Andrej Karpathy, video *Let's reproduce GPT-2 (124M)* (2024) | the parts on weight tying, initialization, bf16, flash attention, AdamW, learning rate schedule | explains the training settings of Steps 4 and 5 for a larger model |
| Vaswani et al., *Attention Is All You Need*, 2017, [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) | the Transformer architecture and scaled dot-product attention | source of scaled dot-product attention, the 4 times wide MLP, and post-LN |
| Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019 | architecture and initialization | source of learned position, pre-LN, init 0.02, and the `<|endoftext|>` token |
| Press and Wolf, *Using the Output Embedding to Improve Language Models*, 2017, [arXiv:1608.05859](https://arxiv.org/abs/1608.05859) | the whole paper | source of weight tying |
| Xiong et al., *On Layer Normalization in the Transformer Architecture*, 2020, [arXiv:2002.04745](https://arxiv.org/abs/2002.04745) | the comparison of pre-LN and post-LN | why pre-LN is more stable |
| Geva et al., *Transformer Feed-Forward Layers Are Key-Value Memories*, 2021, [arXiv:2012.14913](https://arxiv.org/abs/2012.14913) | the whole paper | knowledge stored in the MLP |
| Loshchilov and Hutter, *Decoupled Weight Decay Regularization*, 2019, [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) | the whole paper | source of AdamW |
| Kaplan et al., *Scaling Laws for Neural Language Models*, 2020, [arXiv:2001.08361](https://arxiv.org/abs/2001.08361) | the section on compute accounting | source of the 6 × N × D formula |
| Hoffmann et al., *Training Compute-Optimal Large Language Models* (Chinchilla), 2022, [arXiv:2203.15556](https://arxiv.org/abs/2203.15556) | the main results | source of the rule of about 20 tokens per parameter |

## Download

- [Module 2A notebook (.ipynb)](../downloads/modul2a.ipynb), without outputs.
- Prerequisites: `Dataset/idwiki_part1.parquet` from [prepare_data.py](../downloads/prepare_data.py) (221,874 articles), and `tokenizer/bpe_idwiki_4000.json` from [Module 1](modul1.md).
- Packages: `torch` (with CUDA), `numpy`, `pandas`, `pyarrow`, `regex`, `matplotlib`. The `gzip` and `lzma` modules are built into Python.
- Hardware: an NVIDIA GPU with bf16 support; training peak memory 1,313 MB (Measured). While encoding the corpus, RAM use rises to about 3 GB for a while (Estimate). The data files need about 170 MB of disk space.
- Time on the RTX 4050 Laptop: encoding the corpus 68 seconds and training 3.6 minutes (Measured); the other cells finish within seconds.
- Run the cells from top to bottom. If the kernel restarts after the `data/*.bin` files are saved, encoding does not need to be repeated: run the measuring-tool and tokenizer cells, then continue from Step 2.
- The notebook saves `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json`, `results/modul2.csv`, and the checkpoint `ckpt/modul2_learned.pt`. All are used by [Module 2B](modul2b.md).
- The "Perbandingan dengan nanoGPT" (comparison with nanoGPT) paragraphs in the notebook refer to files in the [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) repository.

Author: M Farhan Tandia · Licence CC BY 4.0
