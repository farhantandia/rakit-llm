# Module 1 · Tokenizer

**Position in the lab track:** [Module 0](modul0.md) set up our timing, seed, and CSV logging tools. Module 1 continues to the first stage of language processing: turning raw text into integer sequences (tokens) ready for the mini GPT built in [Module 2A](modul2a.md).

A language model such as GPT cannot read letters directly. Inside it only matrix multiplications run, so the model accepts numbers only. Before text enters the model, it is converted into integers, and when the model generates an answer, those integers are converted back to text. The component handling both directions is the **tokenizer**. It splits text into small units called **tokens**, then assigns each token an integer **token id** from a list called the **vocabulary**.

```mermaid
flowchart LR
  T["text: 'Pembangkit listrik'"] --> K[tokenizer] --> I["[412, 873, 95]"] --> G[GPT model] --> N[guess of the next token]
  style K fill:#3f51b5,color:#fff
```

(The token ids in this diagram are only an illustration.)

The main question is: how big should the pieces be? There are three options, shown with the Indonesian word `pembangkitan` ("generation", as in power generation):

| How to cut | Example | Strength | Weakness |
|---|---|---|---|
| per character or per byte | `p e m b a n g k i t a n`, 12 tokens | small vocabulary (256 bytes), any text can be written | text becomes very long, so the model is slow |
| per word | `pembangkitan`, 1 token | short text | a huge vocabulary because every word form needs its own entry; new words and typos are unknown |
| word pieces (subword), for example BPE | `pembangkit` + `an`, 2 tokens | fairly short text, a medium vocabulary, any word can still be written | the vocabulary must be built from data first |

(The split in the third row is only an illustration. The real split depends on the vocabulary that gets built and appears in Step 6.)

Almost every modern LLM uses the third option, with the **BPE (Byte Pair Encoding)** algorithm. In this module we write BPE ourselves in Python, build its vocabulary from Indonesian Wikipedia articles, then compare it with the tokenizers of real models: GPT-2, GPT-4o, Qwen3, and Qwen3.5. [Module 0](modul0.md) prepared the measuring tools (`bench`, `set_seed`, `log_result`); this module uses them to measure tokenizers. The vocabulary built here is used by [Module 2A](modul2a.md) to train a small GPT model. All code in this module runs on the CPU.

## Goals

After this module, we can:

1. Explain how a computer stores text as UTF-8 bytes, and why bytes are the starting point of modern tokenizers.
2. Write the two core BPE functions: `get_stats` to count adjacent token pairs, and `merge` to merge one pair.
3. Build BPE vocabularies of 1,000 and 4,000 tokens from Indonesian Wikipedia.
4. Explain why text should first be cut into words (pre-tokenization) before BPE, after seeing the problem that appears when this step is skipped.
5. Write `encode` (text to token ids) and `decode` (token ids to text), and prove that no text is lost.
6. Compare several tokenizers with the same measures for all: tokens per word, bytes per token, percentage of unknown tokens, and encode time.
7. Save the tokenizer to a JSON file so it can be used in Module 2A.

This module answers three questions: for Indonesian text, how many tokens per word each tokenizer needs; how the choice of tokenizer affects model speed and size; and when we need to build our own vocabulary.

## Why it matters

The tokenizer decides how many tokens a model has to process for the same text. For this module's Indonesian validation data (27,805 words), GPT-2 produces 74,749 tokens, while Qwen3.5 produces only 51,641 tokens (Measured). For the same text, a model with the GPT-2 tokenizer has to process about 45% more tokens (74,749 / 51,641 = 1.45, Formula). The token count affects three things:

| Effect | Explanation |
|---|---|
| Speed and cost | A model processes text token by token. More tokens mean longer training and inference. Attention even works in proportion to the square of the text length: text 2 times longer needs about 4 times the attention work (Formula). |
| Context length | A model can only read a fixed number of tokens at once. A wasteful tokenizer means less text fits. |
| Model size | Every token in the vocabulary has one row in the embedding table. A 200,000-token vocabulary with model width 256 needs 200,000 × 256 = 51.2 million parameters for that table alone (Formula). |

## Prerequisites

- **Knowledge:** basic Python: lists, dictionaries, `for` and `while` loops, and functions. Every tokenizer term is explained in the glossary.
- **Earlier modules:** [Module 0](modul0.md), for the functions `bench`, `set_seed`, and `log_result`. The Module 1 notebook redefines all three in its setup cell, so the Module 0 notebook does not need to be run again.
- **To run the notebook:** no GPU is needed. It needs the file `Dataset/idwiki_part1.parquet`, which `prepare_data.py` downloads, and a few Python packages. Details are in the [Download](#download) section.

Setup code: the notebook's first cell imports the packages and redefines the Module 0 measuring tools. Here `bench` only calls `torch.cuda.synchronize()` when a GPU is present.

??? example "Setup code: measuring tools from Module 0"

    ```python
    import sys, time, random, csv, os, datetime
    import numpy as np
    import torch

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

    def set_seed(seed=42):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    LOG = "results/modul1.csv"
    def log_result(row, path=LOG):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        row = {"waktu": datetime.datetime.now().isoformat(timespec="seconds"), **row}
        file_baru = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if file_baru: w.writeheader()
            w.writerow(row)

    set_seed(42)
    print(sys.executable)
    ```

## Step map

| Step | Question | Short answer (Measured) |
|---|---|---|
| 1 | How does a computer store text? | as UTF-8 bytes; Latin letters take 1 byte, `🔥` takes 4 bytes |
| 2 | Which data is used to build the vocabulary? | 838 random Indonesian Wikipedia articles (1,001,954 characters), plus validation data of 200,865 characters |
| 3 | Which byte pair appears most often? | `'an'`, 33,221 times |
| 4 | How do we merge one pair? | the `merge` function; one merge of `'an'` removes 33,221 tokens |
| 5 | How do we build a BPE vocabulary, and what problem appears? | without pre-tokenization, the longest token is 279 bytes; with pre-tokenization, 13 bytes |
| 6 | How do we use the vocabulary on new text? | `encode` and `decode`; the validation data comes back intact, 2.43 bytes per token |
| 7 | How compact is our tokenizer compared with others? | our BPE (1,000) 2.98 tokens per word; GPT-2 2.69; Qwen3.5 1.86 |
| 8 | What does vocabulary size change, and how do we save the tokenizer? | 4,000 vocabulary: 2.22 tokens per word; saved to `tokenizer/bpe_idwiki_4000.json` |

Every number on this page carries the label **Measured**, **Formula**, **Estimate**, or **Literature**. Their meaning is explained on the [home page](../index.md).

## Glossary

| Term | Meaning | Example in this module |
|---|---|---|
| Token | One piece of text the model treats as one unit: one letter, part of a word, one word, or a punctuation mark. | `' dan'`, `'angk'`, `'.'` |
| Token id | A token's number in the vocabulary. This number is what enters the model. | the token `'an'` has number 256 |
| Tokenizer | A program that turns text into token ids (encode) and back (decode). | the `encode` and `decode` functions in Step 6 |
| Vocabulary | The list of every token the tokenizer knows, with its number. | the variable `vocab2` |
| Vocabulary size | The number of tokens in the vocabulary. | 1,000 for our vocabulary; 50,257 for GPT-2 |
| Building the vocabulary | Putting together a BPE vocabulary from data. Other documentation often calls this *training a tokenizer*; on this page the word "training" is used only for models. | the `train_bpe` function |
| Character | One letter, digit, punctuation mark, space, or symbol. | `a`, `°`, `德`, `🔥` |
| Bit, byte | A bit is the smallest unit of data (0 or 1). One byte = 8 bits, so it can store 2⁸ = 256 values, 0 to 255. | the letter `P` is stored as byte 80 |
| ASCII | An old standard that numbers 0–127 the basic Latin letters, digits, punctuation, and space. | `P` = 80, `e` = 101 |
| Unicode | A standard that gives every character in every writing system a unique number, emoji included. It holds more than 150,000 characters (Literature). | |
| UTF-8 | A way of storing Unicode characters as bytes. ASCII characters use 1 byte; others 2 to 4 bytes. | `é` = 2 bytes, `≥` = 3 bytes |
| Encode, decode | Encode turns text into token ids; decode turns token ids back into text. | Step 6 |
| Lossless | No information is lost: `decode(encode(teks))` is exactly the same as `teks`. | tested in Step 6 |
| UNK (unknown) | A stand-in token for a word or character missing from the vocabulary. The original word is lost. | word-level in Step 7 |
| Char-level, word-level | Tokenizing one character into one token, or one word into one token. | Step 7 |
| Subword | A word piece: larger than one character, smaller than or equal to one word. | `' pemb'`, `'angk'` |
| BPE (Byte Pair Encoding) | An algorithm for building a vocabulary: start from bytes, then repeatedly merge the most frequent pair of adjacent tokens. | Steps 3 to 5 |
| Byte-level BPE | BPE that starts from the 256 byte values, so any text can be written without UNK. Used by GPT-2, GPT-4o, Llama, and Qwen (Literature). | our tokenizer |
| Pair | Two tokens next to each other. | `(97, 110)` means `'a'` followed by `'n'` |
| Merge | One merging step: every occurrence of a pair is replaced with one new token. | `'a'` + `'n'` becomes token 256 |
| Merge list | The record of every merge in order. Encode must apply the merges in the same order. | the variables `merges2`, `merges4k` |
| Corpus | A collection of text used as material. | 221,874 Indonesian Wikipedia articles |
| Dataset, parquet | A dataset is a collection of data for a task; parquet is a compact, fast-to-read table file format. | `idwiki_part1.parquet` |
| Train data, validation data | Train data is used to build the vocabulary. Validation data is other text that is not used, to test the result on new text. | `train_text`, `val_text` |
| Template article | An article generated by a program with nearly identical sentences, only the names change. | articles on beetles of the family Cerambycidae |
| Deduplication | Removing identical or near-identical documents from a corpus. | |
| Pre-tokenization | Cutting text into chunks (words, numbers, punctuation) before BPE, so BPE only merges inside one chunk. | Step 5 |
| Chunk | One piece produced by pre-tokenization. | `' tekanan'`, `' 540'`, `','` |
| Regex (regular expression) | A pattern language for searching text. | the variable `PAT` |
| Bytes per token | Bytes of text divided by number of tokens. Larger is more compact. Also called the compression ratio. | 2.43 for our vocabulary |
| Tokens per word | Number of tokens divided by number of words. Smaller is more compact. | 2.98 for our vocabulary |
| Embedding, embedding table | A table inside the model with one row of numbers for every token in the vocabulary. The token id is the row number. | |
| Embedding parameters | The count of numbers in the embedding table = vocabulary size × model width. | 1,000 × 256 = 256,000 |
| d_model (model width) | How many numbers represent one token inside the model. | 256 in Step 8; Module 2A uses 384 |
| Context length | The maximum number of tokens a model can read at once. | |
| Attention | The part of the model that compares every token with the tokens before it. Its work grows with the square of the text length. | covered in [Module 3](modul3.md) |
| Inference, streaming | Inference is using a trained model to produce text; streaming is showing that output bit by bit. | |
| Special token | A special token that is not part of the text, for example an end-of-document marker. | turned off in Step 7 |
| tiktoken | OpenAI's tokenizer library. Its core is written in Rust. | GPT-2, o200k |
| o200k | The name of the GPT-4o tokenizer vocabulary (`o200k_base`), about 200 thousand tokens. | |
| Hugging Face, `transformers` | A platform for sharing models and datasets, and its Python library for loading models and tokenizers. | Qwen3, Qwen3.5 |
| Pretraining, fine-tune | Pretraining is training a model from scratch; fine-tuning continues training an existing model. When fine-tuning, the tokenizer comes with the original model. | |
| Cache | A place to store results already computed, so they are not computed again. | `encode_fast` in Step 8 |
| Diminishing returns | Each addition brings a smaller benefit. | Step 8 |
| JSON | A text file format for nested data (lists, dictionaries). | `bpe_idwiki_4000.json` |
| Bits per byte | A quality measure of a language model per byte of text, so models with different tokenizers can be compared. | used in Module 2A |

## Step 1: text as UTF-8 bytes

A computer stores all data as numbers, text included. The basic unit is the **byte** (8 bits), which can store 256 different values, 0 to 255. The most common rule for turning characters into bytes is **UTF-8**: ASCII characters (basic Latin letters, digits, space, common punctuation) use 1 byte, while accented letters, symbols, Han characters, and emoji use 2 to 4 bytes.

Modern tokenizers (GPT-2, GPT-4o, Llama, Qwen) start from bytes, not letters. There are only 256 possible bytes, and any text in any language can be written as a sequence of bytes, so there is never an unknown character. This approach is called **byte-level BPE** (Literature: Radford et al., 2019).

**Experiment:** the notebook turns the sentence `"Pembangkit listrik tenaga uap"` ("steam power plant") into bytes with `text.encode("utf-8")`, then prints the byte count of five example characters and the character and byte counts of the sentence `"Suhu uap 540°C, tekanan ≥ 16 MPa 🔥"`.

??? example "Code for step 1: text to UTF-8 bytes"

    ```python
    text = "Pembangkit listrik tenaga uap"
    ids = list(text.encode("utf-8"))
    print(len(text), len(ids))
    print(ids[:10])
    ```

??? example "Code for step 1: characters that take more than 1 byte"

    ```python
    for ch in ["a", "é", "°", "≥", "🔥"]:
        b = ch.encode("utf-8")
        print(repr(ch), len(b), list(b))

    t2 = "Suhu uap 540°C, tekanan ≥ 16 MPa 🔥"
    print("\nkarakter:", len(t2), " byte:", len(t2.encode("utf-8")))
    ```

**Result (Measured):** the first sentence has 29 characters and 29 bytes; its first ten bytes are `[80, 101, 109, 98, 97, 110, 103, 107, 105, 116]`, equal to the ASCII number of each letter (`P` = 80, `e` = 101). For other characters:

| Character | Number of bytes | Byte values |
|---|---|---|
| `a` | 1 | 97 |
| `é` | 2 | 195, 169 |
| `°` | 2 | 194, 176 |
| `≥` | 3 | 226, 137, 165 |
| `🔥` | 4 | 240, 159, 148, 165 |

The second sentence has 34 characters but 40 bytes.

**How to read the result:** one byte can only store 256 values, while Unicode holds more than 150,000 characters (Literature). So UTF-8 uses several bytes for characters outside ASCII. The second sentence is 6 bytes longer than its character count: `°` adds 1 byte, `≥` adds 2 bytes, and `🔥` adds 3 bytes, a total of 1 + 2 + 3 = 6 (Formula).

Bytes can also be turned back into text. The notebook turns `"°C"` into the bytes `[194, 176, 67]`, drops the first byte, and decodes the rest. The result is `�C` (Measured): byte 176 alone is not a valid UTF-8 character.

??? example "Code for step 1: bytes back to text, and a character cut in half"

    ```python
    print(bytes(ids).decode("utf-8"))

    # Bagaimana kalau byte-nya terpotong di tengah satu karakter?
    b = "°C".encode("utf-8")
    print(list(b))
    print(b[1:].decode("utf-8", errors="replace"))
    ```

!!! warning "Common pitfall"
    One character can be split across two tokens. A model emits tokens one at a time, and if a character is split, the first token alone cannot be shown correctly and appears as `�`. A program that streams model output has to wait until a character's bytes are complete. A real example appears in Step 6.

Bytes could be used directly as tokens, with a 256-token vocabulary and no unknown characters. The drawback is that text becomes very long. In the validation data of Step 7, one word is on average 201,484 bytes / 27,805 words = 7.2 bytes, spaces included (Formula from Measured numbers). A 1,000-word text becomes about 7,200 tokens, and a single byte carries almost no meaning. BPE solves this by merging bytes that often appear together into longer tokens.

## Step 2: reading the Indonesian Wikipedia corpus

A BPE vocabulary is built from example text, the **corpus**. The tokens that enter the vocabulary are the pieces that appear often in the corpus, so the corpus decides the vocabulary. In this module the corpus is the file `Dataset/idwiki_part1.parquet`, holding Indonesian Wikipedia articles with the columns `id`, `url`, `title`, `text`.

**Experiment:** the notebook reads the file with pandas, computes the length of every article, then shuffles the articles with seed 42 and takes two samples that do not overlap: train data of about 1 million characters to build the vocabulary, and validation data of about 200 thousand characters from the articles after it. We use samples because BPE written in pure Python is slow.

??? example "Code for step 2: reading the parquet file"

    ```python
    import pandas as pd

    df = pd.read_parquet("Dataset/idwiki_part1.parquet")
    print(df.shape)
    print(df.columns.tolist())
    print("\n==", df.iloc[0]["title"], "==")
    print(df.iloc[0]["text"][:400])
    ```

??? example "Code for step 2: article length statistics"

    ```python
    df["n_char"] = df["text"].str.len()
    print(df["n_char"].describe().round(0))
    print(f"\ntotal karakter: {df['n_char'].sum():,}")
    ```

??? example "Code for step 2: taking the train and validation samples"

    ```python
    s = df.sample(frac=1, random_state=42).reset_index(drop=True)   # acak urutan artikel

    def take(start, budget):
        out, n, i = [], 0, start
        while n < budget:
            out.append(s.at[i, "text"]); n += len(s.at[i, "text"]); i += 1
        return "\n\n".join(out), i

    train_text, nxt = take(0, 1_000_000)
    val_text, _     = take(nxt, 200_000)
    print(f"train: {nxt} artikel, {len(train_text):,} karakter, {len(train_text.encode('utf-8')):,} byte")
    print(f"val  : {len(val_text):,} karakter")
    print("karakter unik di train:", len(set(train_text)))
    print(repr(train_text[:200]))
    ```

**Result (Measured):**

| Corpus statistic | Value (characters) |
|---|---|
| number of articles | 221,874 |
| mean length | 1,279 |
| median | 563 |
| 25% of articles are shorter than | 438 |
| 75% of articles are shorter than | 1,067 |
| shortest | 8 |
| longest | 215,523 |
| total of the whole corpus | 283,772,747 |

| Sample | Value |
|---|---|
| train articles | 838 |
| train characters | 1,001,954 |
| train bytes | 1,004,901 |
| validation characters | 200,865 |
| unique characters in train | 449 |

**How to read the result:**

- The mean (1,279) is far above the median (563): most articles are short, but a few very long articles pull the mean up.
- The byte count is only 0.3% above the character count (1,004,901 / 1,001,954 = 1.0029, Formula). Almost every character in Indonesian Wikipedia is ASCII.
- There are 449 unique characters, although letters, digits, and common punctuation make up only about 100. The rest come from articles about other countries (Han characters, Hangul) and symbols such as `£` and `°`. Rare characters like these stay as separate bytes, which is safe because any byte can still be written.
- The articles are shuffled first because the parquet file is not in random order; the first article in the file is about the asteroid `2013 AB43`. Without shuffling, the vocabulary would learn the pattern of one kind of article. The validation data holds different articles from the train data, so the test is honest.

## Step 3: counting the most frequent pairs

BPE builds a vocabulary the way a person invents abbreviations while taking notes: the pieces written most often get an abbreviation first. The algorithm:

1. Start from the text as bytes. The initial vocabulary has 256 tokens, one per byte value.
2. Count every pair of adjacent tokens and how often each pair appears.
3. Take the most frequent pair, for example `a` followed by `n`. Make it one new token `an`, and replace every occurrence in the text. This step is called a **merge**.
4. Repeat steps 2 and 3. New tokens can be merged again, for example `ma` + `k` becomes `mak`.

```mermaid
flowchart LR
  A[text as bytes] --> B[count all adjacent pairs]
  B --> C[pick the most frequent pair]
  C --> D[replace with a new token, id 256, 257, ...]
  D --> E{vocabulary full?}
  E -- no --> B
  E -- yes --> F[ordered merge list = tokenizer]
```

Step 3 writes the "count" part with the function `get_stats(ids)`, which returns a dictionary `{pair: number of occurrences}`.

**Experiment:** `get_stats` runs on the small example `"makan makanan dimakan"` ("eat, food, eaten"), then on the whole train data (1,004,901 bytes), with the time measured by `bench`.

??? example "Code for step 3: get_stats on the small example"

    ```python
    def get_stats(ids):
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    toy = list("makan makanan dimakan".encode("utf-8"))
    stats = get_stats(toy)
    top = sorted(stats.items(), key=lambda kv: kv[1], reverse=True)[:6]
    for (a, b), n in top:
        print(repr(chr(a) + chr(b)), (a, b), n)
    ```

??? example "Code for step 3: get_stats on the train data"

    ```python
    train_ids = list(train_text.encode("utf-8"))

    t = bench(lambda: get_stats(train_ids), warmup=1, iters=3)
    stats = get_stats(train_ids)
    print(f"{len(train_ids):,} byte → {len(stats):,} pasangan unik, waktu {t*1000:.0f} ms\n")

    top = sorted(stats.items(), key=lambda kv: kv[1], reverse=True)[:10]
    for (a, b), n in top:
        print(repr(bytes([a, b]).decode("utf-8", errors="replace")), (a, b), f"{n:,}")
    ```

**Result (Measured):** in the small example, the top pair is `'an'` (4 times), then `'ma'`, `'ak'`, and `'ka'` (3 times each). In the train data there are 4,518 unique pairs, counted in 90 ms. The top ten pairs:

| Pair | Count | Pair | Count |
|---|---|---|---|
| `'an'` | 33,221 | `'ng'` | 15,737 |
| `'n '` | 20,244 | `'da'` | 14,543 |
| `'a '` | 17,167 | `' d'` | 14,202 |
| `'er'` | 16,105 | `'en'` | 11,591 |
| `'i '` | 15,892 | `'ar'` | 11,248 |

**How to read the result:**

- `'an'` appears most often because of the Indonesian affixes `-an`, `-kan`, `pe-an`, `ke-an` (for example `pembangkitan`, `digunakan`) and very common words such as `dan`, `yang`, `dengan` ("and", "which", "with").
- There are 256 × 256 = 65,536 possible byte pairs (Formula), yet only 4,518 appear. BPE exploits this unevenness, on the same principle as ZIP file compression.
- A space is a byte too (value 32), so pairs such as `'n '` are counted. Four of the top ten pairs contain a space. If BPE keeps merging pairs like these, it can form tokens that hold the end of one word and the start of the next. This problem shows up in Step 5.

## Step 4: merging one pair

The function `merge(ids, pair, idx)` reads `ids` from left to right. If two consecutive tokens equal `pair`, both are replaced with `idx` and reading jumps 2 positions; otherwise the token is copied as is. New tokens are numbered from 256, because numbers 0–255 are taken by bytes. Example: `merge([5, 6, 6, 7, 9, 1], (6, 7), 99)` gives `[5, 6, 99, 9, 1]` (Measured).

??? example "Code for step 4: the merge function"

    ```python
    def merge(ids, pair, idx):
        new, i = [], 0
        while i < len(ids):
            if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                new.append(idx)      # pasangan ketemu → ganti dengan token baru
                i += 2               # lompati kedua anggotanya
            else:
                new.append(ids[i])
                i += 1
        return new

    print(merge([5, 6, 6, 7, 9, 1], (6, 7), 99))
    ```

**Experiment:** the notebook runs 4 rounds of count-then-merge on `"makan makanan dimakan"` (21 bytes), then one merge of `'an'` on the whole train data.

??? example "Code for step 4: four merges on the small example"

    ```python
    vocab = {i: bytes([i]) for i in range(256)}     # 0..255 = byte asli

    ids = list("makan makanan dimakan".encode("utf-8"))
    print("awal:", len(ids), "token\n")

    for k in range(4):
        stats = get_stats(ids)
        pair = max(stats, key=stats.get)              # pasangan paling sering
        idx = 256 + k
        ids = merge(ids, pair, idx)
        vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
        print(f"merge {k+1}: {vocab[pair[0]]!r} + {vocab[pair[1]]!r} → {idx} = {vocab[idx]!r}  ({stats[pair]}×)")
        print("   ", [vocab[t].decode("utf-8") for t in ids], len(ids), "token")
    ```

**Result on the small example (Measured):**

| Merge | Pair | New token | Occurrences | Tokens afterwards |
|---|---|---|---|---|
| start | | | | 21 |
| 1 | `'a'` + `'n'` | 256 = `'an'` | 4 times | 17 |
| 2 | `'m'` + `'a'` | 257 = `'ma'` | 3 times | 14 |
| 3 | `'ma'` + `'k'` | 258 = `'mak'` | 3 times | 11 |
| 4 | `'mak'` + `'an'` | 259 = `'makan'` | 3 times | 8 |

<div class="viz" data-viz="bpe"></div>

??? example "Code for step 4: one merge on the train data"

    ```python
    train_ids = list(train_text.encode("utf-8"))
    merged = merge(train_ids, (97, 110), 256)          # 'an' → 256
    print(f"sebelum: {len(train_ids):,}   sesudah: {len(merged):,}   berkurang: {len(train_ids) - len(merged):,}")

    t = bench(lambda: merge(train_ids, (97, 110), 256), warmup=1, iters=3)
    print(f"waktu satu merge: {t*1000:.0f} ms")
    ```

**Result on the train data (Measured):** the token count drops from 1,004,901 to 971,680, a reduction of 33,221. One merge takes 73 ms.

**How to read the result:** in merges 3 and 4, tokens from earlier merges are merged again, so `'makan'` holds 5 bytes. BPE token length is therefore not fixed at 2 bytes, even though each merge only joins two tokens. In the train data, the reduction of 33,221 tokens is exactly the number of occurrences of `'an'` in Step 3, because each occurrence turns 2 tokens into 1. One BPE round (count then merge) on this data takes about 90 + 73 = 163 ms (Formula from Measured numbers).

## Step 5: building a BPE vocabulary

Building a vocabulary means running `get_stats` and `merge` in turn many times while recording every merge in order. Other documentation calls this *training a tokenizer*, but the process is very different from training a model:

| | Building a BPE vocabulary (Module 1) | Training a model (Module 2A onwards) |
|---|---|---|
| How | count the most frequent pair, then merge it | change millions of weights little by little based on gradients |
| Loss, learning rate, GPU? | no | yes |
| Output | a merge list and a vocabulary | neural network weights |
| Always the same result for the same data? | yes | no, it depends on the seed |

### 5a. A 1,000-token vocabulary without pre-tokenization

**Experiment:** the function `train_bpe(text, vocab_size)` runs `vocab_size - 256` rounds. For a target of 1,000 tokens, that is 1,000 − 256 = 744 merges (Formula). The function runs on `train_text`.

??? example "Code for step 5a: the train_bpe function"

    ```python
    def train_bpe(text, vocab_size, verbose_every=100):
        ids = list(text.encode("utf-8"))                  # mulai dari byte
        merges = {}                                       # (a, b) -> id baru, urutan penting
        vocab = {i: bytes([i]) for i in range(256)}       # id -> byte
        for k in range(vocab_size - 256):
            stats = get_stats(ids)                        # langkah 3: hitung
            pair = max(stats, key=stats.get)              #   pilih yang paling sering
            idx = 256 + k
            ids = merge(ids, pair, idx)                   # langkah 4: gabung
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if (k + 1) % verbose_every == 0:
                print(f"merge {k+1:4d}/{vocab_size-256}: {vocab[idx]!r:18} ({stats[pair]:,}×)  token: {len(ids):,}")
        return merges, vocab, ids
    ```

??? example "Code for step 5a: building the 1,000-token vocabulary"

    ```python
    t0 = time.perf_counter()
    merges, vocab, bpe_ids = train_bpe(train_text, vocab_size=1000)
    print(f"\nwaktu latih: {time.perf_counter() - t0:.0f} detik")

    n_byte = len(train_text.encode("utf-8"))
    print(f"{n_byte:,} byte → {len(bpe_ids):,} token  (1 token ≈ {n_byte/len(bpe_ids):.2f} byte)")

    print("\n20 merge pertama:")
    print([vocab[256 + k].decode("utf-8", errors="replace") for k in range(20)])
    ```

**Result (Measured):**

| Merge no. | Token created | Occurrences | Tokens afterwards |
|---|---|---|---|
| 100 | `'ro'` | 1,186 times | 605,554 |
| 200 | `'an, '` | 529 times | 527,438 |
| 300 | `' K'` | 330 times | 486,596 |
| 400 | `'er '` | 256 times | 457,863 |
| 500 | `'asion'` | 198 times | 435,522 |
| 600 | `'anet'` | 160 times | 417,819 |
| 700 | `'it '` | 142 times | 402,655 |

Time 78 seconds. Final result: 1,004,901 bytes become 396,635 tokens, or 1 token ≈ 2.53 bytes.

**How to read the result:** the same text is now written with 39% of the original token count (396,635 / 1,004,901, Formula). The reduction per 100 merges keeps shrinking: from merge 0 to 100 the token count drops by 399,347, from merge 600 to 700 by only 15,164 (Formula). The most frequent pairs were merged first. The 78 seconds are faster than the estimate of 744 × 163 ms = 121 seconds (Formula), because the text gets shorter after every merge. Some tokens hold letters followed by a space or comma, such as `'an, '` and `'er '`.

### 5b. The problem: tokens several sentences long

The vocabulary is built from data, so oddities in the data end up in the vocabulary. The notebook sorts the tokens from longest to shortest.

??? example "Code for step 5b: the ten longest tokens"

    ```python
    terpanjang = sorted(vocab.values(), key=len, reverse=True)[:10]
    for v in terpanjang:
        teks = v.decode("utf-8", errors="replace")
        print(f"{len(v):4d} byte | {teks[:90]!r}")
    ```

**Result (Measured):** the longest token holds 279 bytes, a piece of text `'ordo Coleoptera, kelas Insecta, filum Arthropoda, dan kingdom Animalia.\n\nLarva kumbang ini'`. The next nine tokens (141 to 192 bytes) all start with the same sentence: `'ini biasanya mengebor ke dalam kayu dan dapat menyebabkan kerusakan pada batang kayu hidup'`.

**How to read the result:** Indonesian Wikipedia has many template articles, for example articles on beetles of the family Cerambycidae generated by a program with nearly identical sentences. In the train sample, 151 of the 838 articles mention the word `Cerambycidae`, that is 18% (Measured with a separate count outside the notebook; the percentage is Formula). BPE knows nothing about word boundaries. It only sees that a byte sequence repeats many times, and keeps merging it until one template sentence becomes one token.

There is a second problem. To `train_bpe`, a space is just an ordinary byte, so BPE may form the token `'an d'`, which holds the end of the word `makanan`, a space, and the start of the word `dan`. The rule we want: a space may only appear at the start of a token (`' dan'`). The function `count_cross_word` checks every new token against this rule. That cell has no saved output in the notebook; when the same code was rerun separately with the same data and seed, 332 of the 744 new tokens broke the rule, that is 45% (Measured, separate run; the percentage is Formula). Examples include `'a '`, `'an '`, `'yang '`, and `'an d'`. That separate run produced exactly the same token count (396,635), so the data was identical.

??? example "Code for step 5b: counting tokens that hold parts of two words"

    ```python
    def count_cross_word(v):
        t = v[1:] if v[:1] == b" " else v              # spasi di depan boleh → buang dulu
        return any(ch in t for ch in b" \n\t") and t.strip() != b""   # masih ada spasi di tengah/akhir?

    pelanggar = [v for k, v in vocab.items() if k >= 256 and count_cross_word(v)]
    print(f"{len(pelanggar)} dari {len(vocab) - 256} token baru berisi potongan dua kata")
    print([v.decode("utf-8", errors="replace") for v in pelanggar[:15]])
    ```

Two fixes are common: **pre-tokenization**, cutting text into words before BPE (used by GPT-2 and later tokenizers, Literature: Radford et al., 2019), and **deduplication**, removing identical or near-identical documents before building the vocabulary. This module does the first.

### 5c. The word-cutting rule (regex)

Pre-tokenization cuts text into **chunks** with a **regex**, and BPE may then only merge tokens inside one chunk. The pattern `PAT` has 5 alternatives; at each position in the text, the alternatives are tried from left to right and the first match is used:

| Pattern | Meaning | Example chunk |
|---|---|---|
| ` ?\p{L}+` | an optional space followed by one or more letters, from any writing system | `' tekanan'` |
| ` ?\p{N}+` | an optional space followed by one or more digits | `' 540'` |
| ` ?[^\s\p{L}\p{N}]+` | an optional space followed by punctuation or symbols | `','`, `' ≥'` |
| `\s+(?!\S)` | a run of spaces or newlines, except its last character if a word follows | `'\n'` |
| `\s+` | remaining spaces or newlines | `'\n'` |

The space is attached to the front of the word, so `" tekanan"` becomes one chunk. Letters, digits, and punctuation are always separated, so a token such as `'an, '` can no longer form. The GPT-2 regex is the same as this pattern, plus special rules for English contractions such as `'s` and `'ll` (Literature), which Indonesian does not need. The `\p{L}` pattern needs the `regex` package, because Python's built-in `re` module does not support it.

??? example "Code for step 5c: the PAT pattern on an example sentence"

    ```python
    import regex as re

    PAT = re.compile(r""" ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    print(PAT.findall("Suhu uap 540°C, tekanan ≥ 16 MPa.\n\nPLTU Suralaya"))
    ```

??? example "Code for step 5c: cutting the train data and counting unique chunks"

    ```python
    from collections import Counter

    chunks = PAT.findall(train_text)
    word_freq = Counter(chunks)
    print(f"total potongan: {len(chunks):,}   potongan unik: {len(word_freq):,}")
    print(word_freq.most_common(10))
    ```

**Result (Measured):** the chunks of the text `"Suhu uap 540°C, tekanan ≥ 16 MPa."` are `'Suhu'`, `' uap'`, `' 540'`, `'°'`, `'C'`, `','`, `' tekanan'`, `' ≥'`, `' 16'`, `' MPa'`, `'.'`. The whole train data is cut into 186,627 chunks, but only 25,739 are unique. The most frequent chunks: `'\n'` (13,138 times), `'.'` (8,571), `','` (7,638), `' dan'` (3,239), `' yang'` (3,078).

**How to read the result:** there are about 7 times fewer unique chunks than total chunks (186,627 / 25,739 = 7.3, Formula). This speeds up building the vocabulary: instead of processing 3,078 copies of `' yang'` one by one, we process `' yang'` once and multiply its pair counts by 3,078.

### 5d. A 1,000-token vocabulary with pre-tokenization

**Experiment:** the function `train_bpe_chunks` follows the same flow as `train_bpe`, but counts pairs only inside each unique chunk, multiplied by that chunk's frequency. The target (1,000 tokens) and the data (`train_text`) are the same as in Step 5a. The only difference is pre-tokenization.

??? example "Code for step 5d: the train_bpe_chunks function"

    ```python
    def train_bpe_chunks(text, vocab_size, verbose_every=100):
        word_freq = Counter(PAT.findall(text))
        words = {w: list(w.encode("utf-8")) for w in word_freq}   # kata unik -> deret token
        merges, vocab = {}, {i: bytes([i]) for i in range(256)}

        def total_token():
            return sum(len(words[w]) * f for w, f in word_freq.items())

        for k in range(vocab_size - 256):
            stats = {}
            for w, ids in words.items():                  # hitung pasangan DI DALAM tiap kata
                f = word_freq[w]
                for pair in zip(ids, ids[1:]):
                    stats[pair] = stats.get(pair, 0) + f  # dikalikan frekuensi kata
            pair = max(stats, key=stats.get)
            idx = 256 + k
            for w in words:                               # gabung di setiap kata
                words[w] = merge(words[w], pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if (k + 1) % verbose_every == 0:
                print(f"merge {k+1:4d}/{vocab_size-256}: {vocab[idx]!r:18} ({stats[pair]:,}×)  token: {total_token():,}")
        return merges, vocab, total_token()
    ```

??? example "Code for step 5d: building and comparing the vocabulary"

    ```python
    t0 = time.perf_counter()
    merges2, vocab2, n_token2 = train_bpe_chunks(train_text, vocab_size=1000)
    print(f"\nwaktu latih: {time.perf_counter() - t0:.0f} detik")

    print(f"\n{'':22}{'5b (tanpa potong)':>20}{'5c (potong kata)':>20}")
    print(f"{'jumlah token':22}{len(bpe_ids):>20,}{n_token2:>20,}")
    print(f"{'byte per token':22}{n_byte/len(bpe_ids):>20.2f}{n_byte/n_token2:>20.2f}")

    print("\n20 merge pertama:")
    print([vocab2[256 + k].decode("utf-8", errors="replace") for k in range(20)])
    print("\n10 token terpanjang:")
    for v in sorted(vocab2.values(), key=len, reverse=True)[:10]:
        print(f"{len(v):4d} byte | {v.decode('utf-8', errors='replace')!r}")
    ```

??? example "Code for step 5d: counting cross-word tokens in both vocabularies"

    ```python
    pelanggar2 = [v for k, v in vocab2.items() if k >= 256 and count_cross_word(v)]
    print(f"5b: {len(pelanggar)} token berisi potongan dua kata")
    print(f"5c: {len(pelanggar2)} token berisi potongan dua kata")
    ```

**Result (Measured):**

| | Step 5a, without pre-tokenization | Step 5d, with pre-tokenization |
|---|---|---|
| time to build the vocabulary | 78 seconds | 32 seconds |
| tokens in the train data | 396,635 | 404,851 |
| bytes per token | 2.53 | 2.48 |
| longest token | a piece of text, 279 bytes | `' Cerambycidae'`, 13 bytes |
| tokens that hold parts of two words | 332 of 744 (separate run) | 0 (separate run) |

The other longest tokens are whole words too: `' menyebabkan'` (12 bytes), `' Arthropoda'`, `' Coleoptera'`, `' Tavakilian'`, `' Sabaruddin'` (11 bytes each).

**How to read the result:**

- The longest tokens are now sensible whole words. The result of 0 violations follows from how the method works: each chunk holds at most one word with a space only at the front, and BPE may not merge across chunks.
- Compression is slightly worse (2.48 against 2.53 bytes per token), because tokens such as `'yang '` and `'an d'` can no longer be made. We still choose this version, because the vocabulary will be used on other text. Tokens holding template sentences are only useful on the train data.
- Building the vocabulary is 2.4 times faster (78 / 32, Formula), because pairs are counted per unique chunk.
- `' Cerambycidae'`, `' Arthropoda'`, `' Coleoptera'`, and `' Tavakilian'` (a researcher's name in the beetle articles) are still in the top ten. Pre-tokenization does not remove the influence of template articles; deduplication would.

The output of this step, `merges2` (the ordered merge list) and `vocab2` (the meaning of every token in bytes), is used in Steps 6 and 7.

## Step 6: using the vocabulary (`encode` and `decode`)

A vocabulary is only useful if it works on any text. For that we need two functions:

- **decode:** look up each id in `vocab2` as bytes, join all the bytes, then turn them into text. The bytes are joined first because a multi-byte character can be split across two tokens (Step 1).
- **encode:** cut the text with the same `PAT` used to build the vocabulary, then in each chunk merge pairs found in the merge list until nothing more can be merged. If several pairs can be merged, the one created earliest wins (the smallest number in `merges2`). Later tokens are built from earlier ones, so the order must not be shuffled.

A tokenizer must satisfy `decode(encode(teks)) == teks`. A tokenizer that does is called **lossless**.

??? example "Code for step 6: the decode function"

    ```python
    def decode(ids):
        data = b"".join(vocab2[i] for i in ids)
        return data.decode("utf-8", errors="replace")

    print(decode([80, 101, 109, 98, 97, 110, 103, 107, 105, 116]))   # id 0-255 = byte biasa
    print(decode([256, 257, 258]))                                    # tiga token pertama hasil merge
    ```

**Experiment 1:** encode the chunk `" pembangkitan"` (13 bytes) while printing every merge.

??? example "Code for step 6: the encode_chunk function"

    ```python
    def encode_chunk(b, tampilkan=False):
        ids = list(b)                                   # mulai dari byte
        while len(ids) >= 2:
            stats = get_stats(ids)                      # pasangan bersebelahan (fungsi langkah 3)
            pair = min(stats, key=lambda p: merges2.get(p, float("inf")))   # yang paling awal dibuat
            if pair not in merges2:
                break                                   # tidak ada lagi yang bisa digabung
            ids = merge(ids, pair, merges2[pair])       # fungsi langkah 4
            if tampilkan:
                print(f"merge #{merges2[pair]:4d} → {[vocab2[i].decode('utf-8', errors='replace') for i in ids]}")
        return ids

    hasil = encode_chunk(" pembangkitan".encode("utf-8"), tampilkan=True)
    ```

**Result (Measured):**

| Merge number | Pieces afterwards |
|---|---|
| 256 `an` | `' ', 'p', 'e', 'm', 'b', 'an', 'g', 'k', 'i', 't', 'an'` |
| 264 `ang` | `' ', 'p', 'e', 'm', 'b', 'ang', 'k', 'i', 't', 'an'` |
| 266 `' p'` | `' p', 'e', 'm', 'b', 'ang', 'k', 'i', 't', 'an'` |
| 278 `em` | `' p', 'em', 'b', 'ang', 'k', 'i', 't', 'an'` |
| 303 `it` | `' p', 'em', 'b', 'ang', 'k', 'it', 'an'` |
| 349 `emb` | `' p', 'emb', 'ang', 'k', 'it', 'an'` |
| 638 `angk` | `' p', 'emb', 'angk', 'it', 'an'` |
| 928 `' pemb'` | `' pemb', 'angk', 'it', 'an'`, that is 4 tokens |

**How to read the result:** the merge numbers always go up. Merge 638 (`'ang'` + `'k'`) can only happen after merge 264 formed `'ang'`, and merge 264 itself needs `'an'` from merge 256. If the order were shuffled, `'angk'` would never form.

**Experiment 2:** encode three sentences with `encode`.

??? example "Code for step 6: the encode function on three sentences"

    ```python
    def encode(text):
        ids = []
        for chunk in PAT.findall(text):                 # potong per kata (sama seperti 5c)
            ids.extend(encode_chunk(chunk.encode("utf-8")))
        return ids

    for kalimat in ["Pembangkit listrik tenaga uap",
                    "PLTU Suralaya memakai batubara sebagai bahan bakar boiler.",
                    "makanan dan minuman"]:
        ids = encode(kalimat)
        potongan = [vocab2[i].decode("utf-8", errors="replace") for i in ids]
        print(f"{len(kalimat.encode('utf-8')):3d} byte → {len(ids):3d} token | {potongan}")
    ```

**Result (Measured):**

| Sentence | Bytes | Tokens | Pieces |
|---|---|---|---|
| `Pembangkit listrik tenaga uap` | 29 | 14 | `'P', 'emb', 'angk', 'it', ' l', 'ist', 'r', 'ik', ' t', 'en', 'aga', ' ', 'u', 'ap'` |
| a sentence about a coal-fired PLTU (steam power plant) with a boiler | 58 | 25 | `PLTU` becomes `'P', 'L', 'T', 'U'`; `boiler` becomes `' b', 'o', 'il', 'er'` |
| `makanan dan minuman` | 19 | 8 | `'m', 'akan', 'an', ' dan', ' m', 'in', 'um', 'an'` |

**How to read the result:** `' dan'` is now one whole token, and the token `'an d'` is gone. Technical terms such as `PLTU` become one token per letter, and `boiler` becomes 4 tokens. A 1,000-token vocabulary built from general Wikipedia does not know these terms yet; Step 8 tests whether a larger vocabulary helps.

**Experiment 3:** encode the whole `val_text`, check that decoding gives exactly the same text, then test a sentence containing `°`, `≥`, `🔥`, and the Han character `德`, including after dropping its last token.

??? example "Code for step 6: testing on the validation data"

    ```python
    t0 = time.perf_counter()
    val_ids = encode(val_text)
    print(f"waktu encode val: {time.perf_counter() - t0:.2f} detik")

    print("decode(encode(val)) == val :", decode(val_ids) == val_text)

    n_byte_val = len(val_text.encode("utf-8"))
    print(f"\nbyte per token  train: {n_byte / n_token2:.2f}   val: {n_byte_val / len(val_ids):.2f}")

    aneh = "Suhu uap 540°C, tekanan ≥ 16 MPa 🔥 德"
    print("\nteks aneh aman:", decode(encode(aneh)) == aneh)
    print("buang 1 token terakhir:", decode(encode(aneh)[:-1]))
    ```

**Result (Measured):**

| Check | Result |
|---|---|
| time to encode the validation data | 0.26 seconds |
| `decode(encode(val)) == val` | `True` |
| bytes per token on the train data | 2.48 |
| bytes per token on the validation data | 2.43 |
| sentence with special characters comes back intact | `True` |
| after dropping the last token | `Suhu uap 540°C, tekanan ≥ 16 MPa 🔥 �` |

**How to read the result:** our tokenizer is lossless: the whole validation data comes back exactly. On new text, compression is slightly lower than on the train data (2.43 against 2.48 bytes per token). The gap is small, so this vocabulary also works for text that was not used to build it. The character `德` takes 3 bytes and has no token of its own in the vocabulary, so it is stored as 3 byte tokens. After the last token is dropped, only 2 of the 3 bytes remain, and the decoded output shows `�`. This is the split-character problem from Step 1, now in a real tokenizer.

## Step 7: comparing ways to tokenize

This step answers the module's first question with numbers. Every tokenizer is tested on the same data (`val_text`: 27,805 words, 201,484 bytes) with the same measuring function.

| Tokenizer | How it cuts | Vocabulary |
|---|---|---|
| char-level | one character = one token | the unique characters in `train_text`, plus 1 UNK token |
| word-level (1,000) | one regex chunk = one token | the 1,000 most frequent chunks in `train_text`, plus UNK |
| word-level (all) | one regex chunk = one token | every unique chunk in `train_text`, plus UNK |
| our BPE (1,000) | subword, Steps 5d and 6 | 1,000 tokens from `train_text` |
| GPT-2 | byte-level BPE, vocabulary built from mostly English text (Literature) | about 50 thousand tokens |
| Qwen3 | multilingual byte-level BPE | about 152 thousand tokens |
| o200k (GPT-4o) | multilingual byte-level BPE | about 200 thousand tokens |
| Qwen3.5 | multilingual byte-level BPE, a newer generation than Qwen3 | about 248 thousand tokens |

GPT-2 and o200k are loaded with `tiktoken`. Qwen3 and Qwen3.5 are loaded with `AutoTokenizer` from `transformers`; only the tokenizer files are loaded, not the model weights. Special tokens are turned off for every tokenizer, so the comparison is even. Words are counted with `val_text.split()`, a simple definition that is the same for all.

### 7a. Char-level and word-level

These two simplest tokenizers serve as baselines. A character or word missing from the vocabulary is replaced with the **UNK** token, and the original word is lost. BPE never needs UNK because it starts from bytes.

??? example "Code for step 7a: char-level and word-level tokenizers"

    ```python
    # char-level
    char_vocab = {c: i for i, c in enumerate(sorted(set(train_text)))}
    CHAR_UNK = len(char_vocab)
    def encode_char(text):
        return [char_vocab.get(c, CHAR_UNK) for c in text]

    # word-level: kamus = n kata terbanyak (None = semua)
    def build_word_level(n):
        kamus = {w: i for i, (w, _) in enumerate(word_freq.most_common(n))}
        unk = len(kamus)
        return kamus, unk, (lambda text: [kamus.get(w, unk) for w in PAT.findall(text)])

    word1k_vocab, WORD1K_UNK, encode_word1k = build_word_level(1000)
    wordall_vocab, WORDALL_UNK, encode_wordall = build_word_level(None)

    contoh = "PLTU Suralaya memakai batubara"
    print("char      :", encode_char(contoh)[:12], "...")
    print("word 1.000:", encode_word1k(contoh), f"(UNK = {WORD1K_UNK})")
    print("word semua:", encode_wordall(contoh), f"(UNK = {WORDALL_UNK})")
    ```

**Result (Measured):** an example sentence of four words containing `PLTU`, a place name, `memakai` ("uses"), and `batubara` ("coal") is encoded by word-level (1,000) as `[1000, 1000, 1000, 1000]`: all four words become UNK. With word-level (all), the result is `[25739, 25739, 5316, 25739]`: only `' memakai'` is known. The other three words never appear in the 838 train articles. Our BPE in Step 6 can still write `PLTU` and `batubara`, though in several pieces.

### 7b. Real model tokenizers on one sentence

The notebook cuts `Pembangkit listrik tenaga uap` with four real tokenizers and with ours.

??? example "Code for step 7b: loading GPT-2, o200k, Qwen3, and Qwen3.5"

    ```python
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"

    import tiktoken
    from transformers import AutoTokenizer

    gpt2  = tiktoken.get_encoding("gpt2")
    o200k = tiktoken.get_encoding("o200k_base")
    qwen3  = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-AWQ")
    qwen35 = AutoTokenizer.from_pretrained("QuantTrio/Qwen3.5-4B-AWQ")

    contoh = "Pembangkit listrik tenaga uap"
    print("GPT-2  :", [gpt2.decode([i]) for i in gpt2.encode_ordinary(contoh)])
    print("Qwen3  :", [qwen3.decode([i]) for i in qwen3.encode(contoh, add_special_tokens=False)])
    print("o200k  :", [o200k.decode([i]) for i in o200k.encode_ordinary(contoh)])
    print("Qwen3.5:", [qwen35.decode([i]) for i in qwen35.encode(contoh, add_special_tokens=False)])
    print("kita   :", [vocab2[i].decode("utf-8") for i in encode(contoh)])
    ```

**Result (Measured):**

| Tokenizer | Pieces of `Pembangkit listrik tenaga uap` | Tokens |
|---|---|---|
| GPT-2 | `'P', 'emb', 'ang', 'kit', ' list', 'rik', ' ten', 'aga', ' u', 'ap'` | 10 |
| Qwen3 | `'P', 'emb', 'ang', 'kit', ' list', 'rik', ' ten', 'aga', ' u', 'ap'` | 10 |
| o200k | `'P', 'embang', 'kit', ' listrik', ' tenaga', ' u', 'ap'` | 7 |
| Qwen3.5 | `'P', 'embang', 'kit', ' listrik', ' tenaga', ' u', 'ap'` | 7 |
| our BPE (1,000) | `'P', 'emb', 'angk', 'it', ' l', 'ist', 'r', 'ik', ' t', 'en', 'aga', ' ', 'u', 'ap'` | 14 |

**How to read the result:** for this sentence, Qwen3 cuts the same way as GPT-2, and Qwen3.5 the same way as o200k. One sentence is not enough to conclude that the vocabularies are the same; in Step 7c the GPT-2 and Qwen3 numbers differ. The o200k and Qwen3.5 vocabularies already have the tokens `' listrik'` and `' tenaga'`.

### 7c. Measuring every tokenizer

**Experiment:** the function `measure` encodes `val_text` with each tokenizer, times it with `bench` (1 warmup, median of 3 runs), computes the UNK percentage, tokens per word, and bytes per token, then records the result in `results/modul1.csv`.

??? example "Code for step 7c: the measure function for all eight tokenizers"

    ```python
    n_kata = len(val_text.split())
    n_byte_val = len(val_text.encode("utf-8"))

    def measure(nama, ukuran_kamus, fn_encode, unk_id=None):
        ids = fn_encode(val_text)
        t = bench(lambda: fn_encode(val_text), warmup=1, iters=3)
        persen_unk = 100 * sum(1 for i in ids if i == unk_id) / len(ids) if unk_id is not None else 0.0
        baris = {"eksperimen": "banding_tokenizer", "metode": nama, "ukuran_kamus": ukuran_kamus,
                 "jumlah_token": len(ids), "token_per_kata": round(len(ids) / n_kata, 2),
                 "byte_per_token": round(n_byte_val / len(ids), 2), "persen_unk": round(persen_unk, 1),
                 "waktu_encode_ms": round(t * 1000, 1)}
        log_result(baris)
        return baris

    hasil = [
        measure("char-level",         len(char_vocab) + 1,    encode_char,    CHAR_UNK),
        measure("word-level (1.000)", len(word1k_vocab) + 1,  encode_word1k,  WORD1K_UNK),
        measure("word-level (semua)", len(wordall_vocab) + 1, encode_wordall, WORDALL_UNK),
        measure("BPE kita (1.000)",   len(vocab2),            encode),
        measure("GPT-2",              gpt2.n_vocab,           gpt2.encode_ordinary),
        measure("Qwen3",              len(qwen3),             lambda t: qwen3.encode(t, add_special_tokens=False)),
        measure("o200k (GPT-4o)",     o200k.n_vocab,          o200k.encode_ordinary),
        measure("Qwen3.5",            len(qwen35),            lambda t: qwen35.encode(t, add_special_tokens=False)),
    ]
    tabel = pd.DataFrame(hasil).drop(columns="eksperimen")
    print(f"data validasi: {n_kata:,} kata, {n_byte_val:,} byte")
    display(tabel)
    ```

**Result (Measured):**

| Tokenizer | Vocabulary size | Tokens | Tokens per word | Bytes per token | UNK percent | Encode time |
|---|---|---|---|---|---|---|
| char-level | 450 | 200,865 | 7.22 | 1.00 | 0.0 | 4.4 ms |
| word-level (1,000) | 1,001 | 37,483 | 1.35 | 5.38 | **36.1** | 10.4 ms |
| word-level (all) | 25,740 | 37,483 | 1.35 | 5.38 | **14.9** | 11.7 ms |
| our BPE (1,000) | 1,000 | 82,845 | 2.98 | 2.43 | 0.0 | 262.2 ms |
| GPT-2 | 50,257 | 74,749 | 2.69 | 2.70 | 0.0 | 13.5 ms |
| Qwen3 | 151,669 | 64,361 | 2.31 | 3.13 | 0.0 | 61.6 ms |
| o200k (GPT-4o) | 200,019 | 53,004 | 1.91 | 3.80 | 0.0 | 10.1 ms |
| Qwen3.5 | 248,077 | 51,641 | 1.86 | 3.90 | 0.0 | 63.9 ms |

The char-level UNK percent is recorded as 0.0 after rounding to one decimal place.

??? example "Code for step 7c: chart of tokens per word against vocabulary size"

    ```python
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for _, r in tabel.iterrows():
        warna = "tab:red" if r["persen_unk"] > 0 else "tab:blue"
        ax.scatter(r["ukuran_kamus"], r["token_per_kata"], color=warna, s=60)
        ax.annotate(r["metode"], (r["ukuran_kamus"], r["token_per_kata"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("ukuran kamus (skala log)")
    ax.set_ylabel("token per kata (makin kecil makin hemat)")
    ax.set_title("Bahasa Indonesia (idwiki val): merah = ada teks hilang (UNK)")
    ax.grid(alpha=0.3)
    plt.show()
    ```

![Tokens per word per tokenizer](../assets/charts/modul1_tokenizer.svg)

**How to read the result:**

1. **Char-level: a small vocabulary, but the most wasteful.** 7.22 tokens per word, so a 10-word sentence becomes about 72 tokens (Formula).
2. **Word-level: the fewest tokens, but text is lost.** Even though its vocabulary holds all 25,739 chunks in the train data, 14.9% of the tokens in the validation data still become UNK, because new articles always bring new words: names, terms, typos. With a 1,000 vocabulary, 36.1% of tokens are lost. A model cannot read or write a word that became UNK, so this approach is not used in modern LLMs. The figure is 1.35, not 1.00, because punctuation counts as separate tokens.
3. **Our BPE: as small a vocabulary as word-level (1,000), but 0% UNK.** Its tokens per word (2.98) is not far from GPT-2 (2.69), even though the GPT-2 vocabulary is 50 times larger (50,257 / 1,000, Formula). Our small vocabulary is efficient because it was built from Indonesian text.
4. **The newest multilingual tokenizers are the most compact for Indonesian.** o200k and Qwen3.5 need about 1.9 tokens per word, but their vocabularies hold 200–250 thousand tokens. For a model with billions of parameters this is fine. For a small model, the embedding table is too large: 200,019 × 256 = 51.2 million parameters for the embedding alone (Formula, with model width 256).
5. **Speed:** our tokenizer is 19 times slower than GPT-2's tiktoken (262.2 / 13.5, Formula). Both use BPE; the core of tiktoken is written in Rust, while ours is pure Python. Step 8 speeds it up with a cache.

The effect of the tokenizer on model loss cannot be measured here because there is no model yet. That measurement happens in [Module 2A](modul2a.md) with bits per byte, which is fair for tokenizers with different vocabulary sizes.

## Step 8: vocabulary size, technical terms, speed, and saving the tokenizer

In Step 7, our BPE was less compact than GPT-2 and Qwen because its vocabulary is much smaller. This step tests what happens when the vocabulary grows, whether technical terms become more compact too, and whether our Python tokenizer can be made faster.

### 8a. One large vocabulary contains every smaller one

BPE works in order: merge 1 is always the most frequent pair, merge 2 the next most frequent, and so on. The choice at merge 500 does not depend on how many merges are planned in total. So the first 744 merges of a 4,000-token vocabulary should be exactly the same as the 1,000-token vocabulary from Step 5d.

**Experiment:** build a 4,000-token vocabulary (4,000 − 256 = 3,744 merges) with `train_bpe_chunks`, then check that every merge in `merges2` has the same number in `merges4k`.

??? example "Code for step 8a: building the 4,000 vocabulary and checking the first 744 merges"

    ```python
    t0 = time.perf_counter()
    merges4k, vocab4k, _ = train_bpe_chunks(train_text, vocab_size=4000, verbose_every=500)
    print(f"\nwaktu: {time.perf_counter() - t0:.0f} detik")

    # bukti: 744 merge pertama == kamus 1.000 dari 5c
    sama = all(merges4k[pair] == idx for pair, idx in merges2.items())
    print("744 merge pertama sama dengan merges2 (5c):", sama)
    ```

**Result (Measured):**

| Merge no. | Token created | Occurrences | Tokens in the train data |
|---|---|---|---|
| 500 | `'egeri'` | 177 times | 440,093 |
| 1,000 | `' History'` | 86 times | 379,009 |
| 1,500 | `'sc'` | 51 times | 346,489 |
| 2,000 | `'ann'` | 35 times | 325,409 |
| 2,500 | `'askan'` | 26 times | 310,344 |
| 3,000 | `' kesehatan'` | 21 times | 298,709 |
| 3,500 | `' terpisah'` | 17 times | 289,385 |

Time 187 seconds. Check of the first 744 merges: `True`.

**How to read the result:** the row for merge 500 (`'egeri'`, 177 times, 440,093 tokens) matches merge 500 in Step 5d. A vocabulary of any size up to 4,000 can be taken from the start of the merge list without rebuilding. Later tokens are rarer and more specific, such as `' kesehatan'` ("health").

### 8b. Measuring each vocabulary size

**Experiment:** the function `encode_V(text, V)` only uses merges from `merges4k` whose number is below `V`. For V = 500, 1,000, 2,000, and 4,000, the notebook measures tokens per word and bytes per token on `val_text`, computes embedding parameters = V × 256, and counts the tokens of a test sentence full of power plant terms: `PLTU batubara memakai boiler, turbin uap, dan generator. Coal flow ke pulverizer diatur oleh operator.` The number 256 is an example model width for a small model. The code also encodes a second sentence (`kalimat_daily`, a Python error message) whose result does not go into the table.

??? example "Code for step 8b: encode_V and the table per vocabulary size"

    ```python
    def encode_V(text, V):
        m = {pair: idx for pair, idx in merges4k.items() if idx < V}    # pakai merge dengan id < V saja
        ids = []
        for chunk in PAT.findall(text):
            c = list(chunk.encode("utf-8"))
            while len(c) >= 2:
                stats = get_stats(c)
                pair = min(stats, key=lambda p: m.get(p, float("inf")))
                if pair not in m:
                    break
                c = merge(c, pair, m[pair])
            ids.extend(c)
        return ids

    kalimat_pltu = "PLTU batubara memakai boiler, turbin uap, dan generator. Coal flow ke pulverizer diatur oleh operator."
    kalimat_daily = "ArithmeticError: integer division or modulo by zero"

    baris = []
    for V in [500, 1000, 2000, 4000]:
        ids = encode_V(val_text, V)
        pltu_ids = encode_V(kalimat_pltu, V)
        daily_ids = encode_V(kalimat_daily, V)
        baris.append({"ukuran_kamus": V,
                      "token_per_kata": round(len(ids) / n_kata, 2),
                      "byte_per_token": round(n_byte_val / len(ids), 2),
                      "param_embedding": V * 256,
                      "token_kalimat_pltu": len(pltu_ids)})
        log_result({"eksperimen": "ukuran_kamus", "metode": f"BPE kita ({V})", "ukuran_kamus": V,
                    "jumlah_token": len(ids), "token_per_kata": round(len(ids) / n_kata, 2),
                    "byte_per_token": round(n_byte_val / len(ids), 2), "persen_unk": 0.0, "waktu_encode_ms": ""})
    tabel_V = pd.DataFrame(baris)
    display(tabel_V)

    print("\nKalimat PLTU dengan kamus 4.000:")
    print([vocab4k[i].decode("utf-8", errors="replace") for i in encode_V(kalimat_pltu, 4000)])
    ```

**Result (Measured, except the embedding parameter column = Formula):**

| Vocabulary size | Tokens per word | Bytes per token | Embedding parameters (V × 256) | Tokens in the test sentence |
|---|---|---|---|---|
| 500 | 3.68 | 1.97 | 128,000 | 56 |
| 1,000 | 2.98 | 2.43 | 256,000 | 52 |
| 2,000 | 2.54 | 2.86 | 512,000 | 48 |
| 4,000 | **2.22** | 3.27 | 1,024,000 | 47 |

??? example "Code for step 8b: vocabulary size chart with reference lines"

    ```python
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(tabel_V["ukuran_kamus"], tabel_V["token_per_kata"], "o-", label="BPE kita")
    for nama in ["GPT-2", "Qwen3", "o200k (GPT-4o)"]:
        nilai = tabel.loc[tabel["metode"] == nama, "token_per_kata"].item()
        ax.axhline(nilai, ls="--", alpha=0.5)
        ax.text(4100, nilai, f" {nama} ({nilai})", va="center", fontsize=9)
    ax.set_xlabel("ukuran kamus BPE kita")
    ax.set_ylabel("token per kata (makin kecil makin hemat)")
    ax.set_title("Efek ukuran kamus: garis putus = tokenizer besar (kamus 50–200 ribu)")
    ax.grid(alpha=0.3)
    plt.show()
    ```

![BPE vocabulary size vs tokens per word](../assets/charts/modul1_kamus.svg)

The 1,000 row (2.98 tokens per word) matches our BPE in Step 7c, as the property from Step 8a predicts. With the 4,000 vocabulary, the test sentence is cut into `'P', 'L', 'T', 'U', ' bat', 'ub', 'ara', ' mem', 'ak', 'ai', ' b', 'o', 'il', 'er', ...` up to 47 tokens.

**How to read the result:**

1. **Our 4,000 vocabulary is more compact than GPT-2 and Qwen3 for Indonesian** (2.22 against 2.69 and 2.31 tokens per word), even though it is 12.6 times smaller than GPT-2 (50,257 / 4,000) and 37.9 times smaller than Qwen3 (151,669 / 4,000) (Formula). o200k (1.91) is still more compact.
2. **The benefit keeps shrinking (diminishing returns).** Each time the vocabulary grows 2 times:

    | Vocabulary change | Drop in tokens per word (Formula) | Embedding parameters |
    |---|---|---|
    | 500 → 1,000 | 3.68 − 2.98 = 0.70 | 2 times larger |
    | 1,000 → 2,000 | 2.98 − 2.54 = 0.44 | 2 times larger |
    | 2,000 → 4,000 | 2.54 − 2.22 = 0.32 | 2 times larger |

    At some point a larger vocabulary is no longer worth it, especially for a small model, because the embedding table can become the largest part of all the parameters. For example, Module 2A uses this vocabulary (4,000 tokens plus 1 end-of-document token) with model width 384, so its embedding table has 4,001 × 384 = 1,536,384 parameters (Formula).
3. **Technical terms barely benefit.** From the 1,000 to the 4,000 vocabulary, the test sentence only drops from 52 to 47 tokens. `PLTU` stays as 4 separate letters, `boiler` stays `' b'`, `'o'`, `'il'`, `'er'`. These words are rare in general Wikipedia, so BPE has no reason to make tokens for them.

!!! warning "Common pitfall"
    A larger vocabulary does not turn terms from a specific field into single tokens. BPE only creates tokens for patterns that appear often in the data used to build the vocabulary. If a term is rare in that data, for example PLTU in general Wikipedia, it stays split whatever the vocabulary size. What helps is adding text from that field to the data used to build the vocabulary.

### 8c. Speeding up `encode` with a cache

In Step 5c, the 186,627 chunks contain only 25,739 unique ones. Without a cache, `' yang'` is encoded again every time it appears, though the result is always the same. The function `encode_fast` stores each chunk's result in the dictionary `cache`, so each unique chunk is encoded only once. OpenAI's original GPT-2 tokenizer uses a cache like this too (Literature).

??? example "Code for step 8c: encode_fast with a cache and the speed comparison"

    ```python
    cache = {}
    m4k = merges4k

    def encode_fast(text):
        ids = []
        for chunk in PAT.findall(text):
            hasil = cache.get(chunk)
            if hasil is None:                            # belum pernah → hitung seperti biasa, lalu simpan
                c = list(chunk.encode("utf-8"))
                while len(c) >= 2:
                    stats = get_stats(c)
                    pair = min(stats, key=lambda p: m4k.get(p, float("inf")))
                    if pair not in m4k:
                        break
                    c = merge(c, pair, m4k[pair])
                cache[chunk] = hasil = c
            ids.extend(hasil)
        return ids

    t_biasa = bench(lambda: encode_V(val_text, 4000), warmup=0, iters=1)
    cache.clear()
    t0 = time.perf_counter(); a = encode_fast(val_text); t_pertama = time.perf_counter() - t0
    t_kedua = bench(lambda: encode_fast(val_text), warmup=0, iters=3)
    t_tiktoken = bench(lambda: gpt2.encode_ordinary(val_text), warmup=1, iters=3)

    print("hasil sama dengan encode_V:", a == encode_V(val_text, 4000))
    print(f"tanpa cache       : {t_biasa*1000:6.0f} ms")
    print(f"cache, run pertama: {t_pertama*1000:6.0f} ms   (cache terisi {len(cache):,} potongan)")
    print(f"cache, run kedua  : {t_kedua*1000:6.0f} ms")
    print(f"tiktoken (GPT-2)  : {t_tiktoken*1000:6.0f} ms")
    ```

**Result (Measured), encoding `val_text` with the 4,000 vocabulary:**

| Method | Time |
|---|---|
| `encode_V`, no cache | 295 ms |
| `encode_fast`, first run (cache filled with 8,026 chunks) | 106 ms |
| `encode_fast`, second run | 12 ms |
| tiktoken GPT-2 (Rust) | 13 ms |

The output of `encode_fast` equals that of `encode_V`: `True`.

**How to read the result:** even on the first run, the cache makes encoding 2.8 times faster (295 / 106, Formula), because chunks repeated inside `val_text` are computed only once. On the second run every chunk is already in the cache, so the time matches tiktoken. This comparison favours our tokenizer, because the text is the same as in the first run. For new text, the time falls between 12 ms and 106 ms. Tokenizer speed depends more on the implementation than on the algorithm.

### 8d. Saving the tokenizer to a file

Notebook variables disappear when the kernel restarts, but Module 2A needs this tokenizer. Only two things need saving: the ordered merge list (because `vocab` can be rebuilt from it) and the regex pattern (because encode must use the same cutting rule). The notebook saves the 4,000-token version to `tokenizer/bpe_idwiki_4000.json`, then loads it back as if from another notebook.

??? example "Code for step 8d: saving and reloading the tokenizer"

    ```python
    import json

    os.makedirs("tokenizer", exist_ok=True)
    data_tok = {"pattern": PAT.pattern,
                "merges": [[a, b] for (a, b), idx in sorted(merges4k.items(), key=lambda kv: kv[1])]}
    with open("tokenizer/bpe_idwiki_4000.json", "w") as f:
        json.dump(data_tok, f)
    print("tersimpan:", len(data_tok["merges"]), "merge")

    # --- muat ulang, seolah-olah di notebook lain ---
    with open("tokenizer/bpe_idwiki_4000.json") as f:
        dimuat = json.load(f)
    merges_dimuat = {(a, b): 256 + k for k, (a, b) in enumerate(dimuat["merges"])}
    vocab_dimuat = {i: bytes([i]) for i in range(256)}
    for (a, b), idx in merges_dimuat.items():
        vocab_dimuat[idx] = vocab_dimuat[a] + vocab_dimuat[b]

    print("merge sama :", merges_dimuat == merges4k)
    print("vocab sama :", vocab_dimuat == vocab4k)
    ids = encode_V(val_text, 4000)
    print("lossless   :", b"".join(vocab_dimuat[i] for i in ids).decode("utf-8") == val_text)
    ```

**Result (Measured):** 3,744 merges saved. The loaded merge list equals `merges4k`, the vocabulary equals `vocab4k`, and the validation data stays lossless: all three are `True`.

## Summary

1. **Tokens per word for Indonesian** (Measured, validation data of 27,805 words): char-level 7.22; our BPE 2.98 (1,000 vocabulary) and 2.22 (4,000 vocabulary); GPT-2 2.69; Qwen3 2.31; o200k 1.91; Qwen3.5 1.86. GPT-2 is wasteful because its vocabulary is mostly English. The newest multilingual tokenizers are the most compact, but their vocabularies hold 200–250 thousand tokens.
2. **Word-level looks the most compact (1.35), but 14.9–36.1% of its tokens become UNK** and the text is lost (Measured). BPE never loses text: the whole validation data comes back intact after encode and decode.
3. **The data decides the vocabulary.** Without pre-tokenization, template articles create tokens 279 bytes long. With pre-tokenization, the longest token is 13 bytes, compression drops slightly (2.53 → 2.48 bytes per token), and the vocabulary is built 2.4 times faster (78 → 32 seconds) (Measured).
4. **Effect on model speed and size.** For the same text, Qwen3.5 produces 51,641 tokens and Qwen3 64,361 tokens, about 20% fewer (1 − 51,641 / 64,361 = 0.198, Formula). Every token in the vocabulary adds one embedding row: a 4,000 vocabulary at width 256 needs 1,024,000 parameters, a 200,019 vocabulary needs 51.2 million (Formula). Tokenizer speed depends on the implementation: with a cache, our Python tokenizer matches tiktoken (12 and 13 ms) on text it has already encoded.
5. **When to build our own vocabulary.** For pretraining from scratch, building our own vocabulary is worth it: our 4,000 tokens are more compact than GPT-2 (50,257) and Qwen3 (151,669) for Indonesian, and the size can be matched to the model size. For fine-tuning, the tokenizer comes with the original model, so what we can choose is the original model. Technical terms such as `PLTU` and `boiler` stay split even when the vocabulary grows (52 → 47 tokens for the test sentence); text from that field has to be part of the data used to build the vocabulary.

Next, [Module 2A](modul2a.md) uses `tokenizer/bpe_idwiki_4000.json` to encode the corpus, then trains a small GPT model from scratch and measures its loss in bits per byte.

## Exercises

1. If bytes are used directly as tokens (a 256 vocabulary), what are the pros and cons? Roughly how many tokens does a 1,000-word text take?
2. What does `merge(list(b"aaa"), (97, 97), 256)` return? Why does `"aaa"` not become two 256 tokens?
3. Compression with pre-tokenization is slightly worse (2.48 against 2.53 bytes per token). Why do we still choose it?
4. Word-level has the lowest tokens per word (1.35). Why is it not used in modern LLMs?
5. One model is fine-tuned from Qwen3, another from Qwen3.5. For Indonesian documents, how many times more tokens does the first model process, and what does that mean for inference cost and context length?

<details>
<summary>Answer</summary>

1. Pros: a very small vocabulary (256), never any UNK, and a small embedding table. Cons: text becomes very long. In the validation data, one word averages 7.2 bytes including the space, so 1,000 words become about 7,200 tokens (Formula). Attention work grows with the square of the text length, and the model has to learn spelling from scratch.
2. The result is `[256, 97]`, found by tracing the `merge` code from Step 4. After the pair at positions 0 and 1 is merged, `merge` jumps 2 positions. At position 2 only one `a` is left with no partner, so it is copied as is. The same byte cannot be used in two pairs at once.
3. The vocabulary will be used on other text, not only the train data. Tokens that cross word boundaries, and especially tokens holding template sentences, are only useful on the train data. With pre-tokenization, vocabulary slots go to word pieces that are useful in any text, and the vocabulary is built 2.4 times faster.
4. A word missing from the vocabulary becomes UNK and is lost. Even with every word from the train data in the vocabulary, 14.9% of the tokens in the validation data still become UNK. The model cannot read or write new words, names, or typos.
5. 64,361 / 51,641 = 1.25 times, or about 25% more tokens (Formula from Step 7c). Inference cost grows roughly in proportion to the token count, and the documents that fit in the same context length become about 20% shorter.

</details>

## Further reading

| Reading | Relevant part | Why |
|---|---|---|
| Sebastian Raschka, *Build a Large Language Model (From Scratch)*, Manning, 2024 | Chapter 2, *Working with text data*: tokenization, token ids, special tokens, BPE with tiktoken, and embeddings | covers the topics in the same order as this module and Module 2A, with code you can follow line by line |
| Jay Alammar and Maarten Grootendorst, *Hands-On Large Language Models*, O'Reilly, 2024 | Chapter 2, *Tokens and Embeddings*: comparing several models' tokenizers on the same text | many visual illustrations of why different tokenizers cut the same text differently |
| Dan Jurafsky and James H. Martin, *Speech and Language Processing*, 3rd edition (draft), free at [web.stanford.edu/~jurafsky/slp3](https://web.stanford.edu/~jurafsky/slp3/) | the chapter on words and tokenization: Unicode, UTF-8, regular expressions, and the BPE algorithm | the standard language processing textbook; its BPE explanation is orderly, with small examples worked by hand |
| Lewis Tunstall, Leandro von Werra, and Thomas Wolf, *Natural Language Processing with Transformers*, revised edition, O'Reilly, 2022 | the chapter on training a transformer from scratch, the part on building your own tokenizer | discusses when an existing tokenizer fits certain data poorly and how to build a new vocabulary with the Hugging Face library |
| Hugging Face, *LLM Course*, free at [huggingface.co/learn/llm-course](https://huggingface.co/learn/llm-course) | Chapter 6, the Tokenizers library: pre-tokenization, BPE, building a tokenizer from a corpus | a practical version of Steps 5 to 8 with the library used in industry |
| Andrej Karpathy, the video *Let's build the GPT Tokenizer* (YouTube, 2024) and the repository [github.com/karpathy/minbpe](https://github.com/karpathy/minbpe) | the whole video | builds BPE from scratch in Python like this module, including the GPT-2 and GPT-4 regex patterns |
| Rico Sennrich, Barry Haddow, and Alexandra Birch, *Neural Machine Translation of Rare Words with Subword Units*, ACL 2016, [arxiv.org/abs/1508.07909](https://arxiv.org/abs/1508.07909) | section 3, BPE for subwords | the paper that introduced BPE for tokenization; short and easy to read |
| Alec Radford et al., *Language Models are Unsupervised Multitask Learners* (the GPT-2 paper), OpenAI, 2019 | section 2.2, *Input Representation* | the original source of byte-level BPE and the reason for blocking merges across character categories |
| Aleksandar Petrov et al., *Language Model Tokenizers Introduce Unfairness Between Languages*, NeurIPS 2023, [arxiv.org/abs/2305.15425](https://arxiv.org/abs/2305.15425) | the whole paper | measures that the same text needs very different token counts in each language, as seen in Step 7 |

## Download

- [Module 1 notebook (.ipynb)](../downloads/modul1.ipynb), in Indonesian, without outputs. Run the cells from top to bottom; many cells use variables from earlier cells (for example `train_text`, `merges2`, `vocab2`), so if the kernel restarts, start again from the first cell.
- Data: run [prepare_data.py](../downloads/prepare_data.py) in the same folder as the notebook. It downloads Indonesian Wikipedia to `Dataset/idwiki_part1.parquet` (±140 MB, from the `wikimedia/wikipedia` dataset on Hugging Face) and `Dataset/tinyshakespeare.txt`.
- Packages: `torch`, `numpy`, `pandas`, `pyarrow`, `regex`, `tiktoken`, `transformers`, `matplotlib`. This module runs on the CPU; no GPU is needed.
- `tiktoken` downloads the GPT-2 and o200k vocabularies the first time they are used. Step 7 loads the Qwen3 and Qwen3.5 tokenizers from the Hugging Face cache with `HF_HUB_OFFLINE=1`. If they are not cached yet, remove that line so the tokenizer files download automatically; only the tokenizer files are downloaded, not the model weights.
- The notebook writes `tokenizer/bpe_idwiki_4000.json` (used by Module 2A) and `results/modul1.csv`.
- Run time: about 5–10 minutes on a laptop CPU (Estimate). The three slowest cells take 78, 32, and 187 seconds (Measured).

Author: M Farhan Tandia · Licence CC BY 4.0
