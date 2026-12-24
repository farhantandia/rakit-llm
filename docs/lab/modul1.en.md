# Module 1 · Tokenizer

## Goal & position

A model only understands numbers. A **tokenizer** turns text into a sequence of numbers (token ids) and back. In this module we build our own BPE tokenizer from scratch and measure it against tokenizers used by real models.

Questions this module answers:

1. How many tokens per word does Indonesian text take?
2. How does the choice of tokenizer affect model speed and size?
3. Do we need our own tokenizer, for example so technical terms such as PLTU or boiler do not get chopped up?

```mermaid
flowchart LR
  T["text: 'Pembangkit listrik'"] --> K[tokenizer] --> I["[412, 873, 95]"] --> G[GPT model] --> N[guess of the next token]
  style K fill:#3f51b5,color:#fff
```

The measuring tools from [Module 0](modul0.md) (`bench`, `set_seed`, `log_result`) are reused here.

## Theory

### 1. How big should the pieces be?

| How to cut | Example "pembangkitan" | Strength | Weakness |
|---|---|---|---|
| per character or byte | `p e m b a n g k i t a n`, 12 tokens | tiny vocabulary, any text can be written | sentences become very long |
| per word | `pembangkitan`, 1 token | short sentences | huge vocabulary, new words become `UNK` (unknown) |
| word pieces (BPE) | `pembangkit` `an`, 2 tokens | the middle ground | the vocabulary must be built from data first |

Length matters because the model processes text token by token. Attention cost even grows quadratically: 2 times the tokens means about 4 times the work (Formula). Context is also limited in tokens, so a wasteful tokenizer fits fewer documents.

### 2. Start from bytes

Any text can be written as UTF-8 bytes, numbers 0–255. Modern tokenizers (GPT-2, Llama, Qwen) start here; this is called *byte-level BPE*. Because the vocabulary starts with all 256 bytes, no word is ever truly unknown.

| Character | UTF-8 bytes | Number of bytes |
|---|---|---|
| `a` | 97 | 1 |
| `é` | 195, 169 | 2 |
| `°` | 194, 176 | 2 |
| `≥` | 226, 137, 165 | 3 |
| `🔥` | 240, 159, 148, 165 | 4 |

Indonesian text is almost entirely Latin letters, so one character is roughly one byte.

!!! warning "Common pitfall"
    One character can be split across two tokens. If byte `176` from `°` appears alone, decoding gives `�`. When a model generates text token by token, the decoder has to wait until the bytes are complete before showing them.

### 3. The BPE idea: find the most frequent pair, merge it, repeat

BPE (*byte pair encoding*) has two parts:

1. **count**: find the most frequent pair of adjacent tokens;
2. **merge**: replace every occurrence of that pair with one new token.

Both steps repeat until the vocabulary reaches the target size. Since the vocabulary already holds 256 bytes, a 1,000-token vocabulary means 744 merges.

```mermaid
flowchart LR
  A[text as bytes] --> B[count all adjacent pairs]
  B --> C[pick the most frequent pair]
  C --> D[replace it with a new token, id 256, 257, ...]
  D --> E{vocabulary full?}
  E -- no --> B
  E -- yes --> F[ordered merge list = the tokenizer]
```

An example from the lab with the text `makan makanan dimakan` (Measured):

| Step | Pair merged | Count | Tokens |
|---|---|---|---|
| start | | | 21 |
| merge 1 | `a` + `n` → `an` | 4 times | 17 |
| merge 2 | `m` + `a` → `ma` | 3 times | 14 |
| merge 3 | `ma` + `k` → `mak` | 3 times | 11 |
| merge 4 | `mak` + `an` → `makan` | 3 times | 8 |

Merged tokens can be merged again (`ma` → `mak` → `makan`), so BPE tokens have no fixed length.

In the Indonesian Wikipedia corpus the most frequent pair is `an` (33,221 times in about 1 million bytes), thanks to affixes like -an, -kan, pe-an and common words like dan, yang, dengan.

<div class="viz" data-viz="bpe"></div>

### 4. A data pitfall: tokens as long as a sentence

The first vocabulary in the lab contained giant tokens, the longest 279 bytes: a whole sentence about beetles of the order Coleoptera. Indonesian Wikipedia has many bot-written articles built from the exact same template. BPE knows nothing about word boundaries, so byte sequences that repeat often keep getting merged.

The fix is called **pre-tokenization**: split the text into words with a regex first, and let BPE merge only **inside** one piece. GPT-2, GPT-4, Llama 3 and Qwen all do this.

| Regex pattern | Meaning | Example |
|---|---|---|
| ` ?\p{L}+` | optional space + letters | `" tekanan"` |
| ` ?\p{N}+` | optional space + digits | `" 540"` |
| ` ?[^\s\p{L}\p{N}]+` | optional space + punctuation or symbols | `","`, `" ≥"` |
| `\s+(?!\S)` and `\s+` | remaining spaces and newlines | `"\n"` |

The space sticks to the front of a word, so a token like `an d` (end of "makanan" + start of "dan") can no longer form.

There is a speed bonus: of 186,627 pieces only 25,739 are unique. Each unique word is processed once and multiplied by its frequency, so building the vocabulary goes from 78 seconds → 32 seconds (Measured).

A second fix, not done in the lab but used by real LLM teams, is **data deduplication**: remove (near-)identical documents before building the vocabulary.

### 5. Encode and decode

- **decode**: look up each id (as bytes), join all bytes, then turn them into text. Bytes are joined first because one character can be split across two tokens.
- **encode**: split the text with the same regex, then inside each piece apply the merges **in the order they were learned**. Later tokens are built from earlier ones, so the order cannot be shuffled.

Encoding `" pembangkitan"` (13 bytes) with the 1,000-token vocabulary (Measured):

| Merge (id) | Result |
|---|---|
| 256 `an` | `' ' p e m b an g k i t an` |
| 264 `ang` | `' ' p e m b ang k i t an` |
| 266 `' p'` | `' p' e m b ang k i t an` |
| 278 `em` | `' p' em b ang k i t an` |
| 303 `it` | `' p' em b ang k it an` |
| 349 `emb` | `' p' emb ang k it an` |
| 638 `angk` | `' p' emb angk it an` |
| 928 `' pemb'` | `' pemb' angk it an` → **4 tokens** |

A tokenizer must satisfy `decode(encode(text)) == text`. In the lab the whole validation set (200,865 characters) passed this test.

### 6. Vocabulary size: bigger is more compact, but the gains shrink

A bigger vocabulary makes text shorter, but every token needs one row in the model's embedding table. With model width `d_model` = 256, a vocabulary of V tokens needs V × 256 embedding parameters (Formula).

Because BPE works in order, the first 744 merges of the 4,000 vocabulary are exactly the 1,000 vocabulary. Building one large vocabulary gives every smaller one for free (confirmed in the lab: `True`).

!!! warning "Common pitfall"
    A bigger vocabulary does not turn domain terms into single tokens. BPE only creates tokens for patterns that are frequent in the data the vocabulary is built from. If a term is rare there, it stays split whatever the vocabulary size.

## Lab results

Setup: Indonesian Wikipedia (221,874 articles). The vocabulary is built from 838 random articles (1,001,954 characters). Every tokenizer is tested on validation data from other articles: 27,805 words, 201,484 bytes.

**Tokenizer comparison on validation data (Measured)**

| Tokenizer | Vocabulary size | Tokens per word | Bytes per token | % UNK | Encode time |
|---|---|---|---|---|---|
| char-level | 450 | 7.22 | 1.00 | 0 | 4.4 ms |
| word-level (1,000) | 1,001 | 1.35 | 5.38 | **36.1** | 10.4 ms |
| word-level (all) | 25,740 | 1.35 | 5.38 | **14.9** | 11.7 ms |
| our BPE (1,000) | 1,000 | 2.98 | 2.43 | 0 | 262.2 ms |
| GPT-2 | 50,257 | 2.69 | 2.70 | 0 | 13.5 ms |
| Qwen3 | 151,669 | 2.31 | 3.13 | 0 | 61.6 ms |
| o200k (GPT-4o) | 200,019 | 1.91 | 3.80 | 0 | 10.1 ms |
| Qwen3.5 | 248,077 | 1.86 | 3.90 | 0 | 63.9 ms |

![Tokens per word per tokenizer](../assets/charts/modul1_tokenizer.svg)

Word-level looks the most compact, but 15–36% of its tokens become `UNK`: that text is lost for good. BPE never loses text.

**Our BPE at different vocabulary sizes (Measured, except the embedding column = Formula)**

| Vocabulary size | Tokens per word | Bytes per token | Embedding parameters (V × 256) | Tokens in the PLTU sentence |
|---|---|---|---|---|
| 500 | 3.68 | 1.97 | 128,000 | 56 |
| 1,000 | 2.98 | 2.43 | 256,000 | 52 |
| 2,000 | 2.54 | 2.86 | 512,000 | 48 |
| 4,000 | **2.22** | 3.27 | 1,024,000 | 47 |

![BPE vocabulary size vs tokens per word](../assets/charts/modul1_kamus.svg)

Each time the vocabulary doubles, the embedding cost goes up 2 times while the gain shrinks: −0.70, then −0.44, then −0.32 tokens per word (Formula, from the table).

Domain test sentence: *"PLTU batubara memakai boiler, turbin uap, dan generator. Coal flow ke pulverizer diatur oleh operator."* With the 4,000 vocabulary, `PLTU` is still 4 separate letters and `boiler` is still `b o il er`.

**Pre-tokenization (Measured)**

| | No word split | Split words first |
|---|---|---|
| tokens in the train corpus | 396,635 | 404,851 |
| bytes per token | 2.53 | 2.48 |
| time to build the vocabulary | 78 seconds | 32 seconds |
| longest token | a 279-byte sentence | whole words, e.g. `' Cerambycidae'` |

Compression is slightly worse because one token may no longer hold two words, but the vocabulary now holds sensible word pieces.

**Encoding speed of the 4,000 vocabulary on validation data (Measured)**

| Method | Time |
|---|---|
| pure Python, no cache | 295 ms |
| with cache, first run | 106 ms |
| with cache, second run | 12 ms |
| tiktoken (GPT-2, written in Rust) | 13 ms |

## Conclusion

1. **Tokens per word for Indonesian:** GPT-2 is wasteful (2.69) because its vocabulary is mostly English. Modern multilingual tokenizers are the most compact (o200k 1.91, Qwen3.5 1.86) but their vocabularies hold 200–250 thousand tokens. Our 4,000 vocabulary built from Indonesian text already beats GPT-2 and Qwen3 (2.22) with a vocabulary 12 times and 38 times smaller.
2. **Effect on speed:** fewer tokens mean faster training and inference and more text in the context. Tokenizer speed itself depends on the implementation (cache, Rust), not the algorithm. The effect on loss is measured in Module 2 with *bits per byte*, which is fair across vocabulary sizes.
3. **Own tokenizer for pretraining from scratch:** yes. A vocabulary built from the target language is far more efficient per slot. But domain terms only become whole tokens if domain text is part of the data the vocabulary is built from.

Next, [Module 2A](modul2a.md) trains a small GPT with this tokenizer.

## Download

- [Module 1 notebook (.ipynb)](../downloads/modul1.ipynb), in Indonesian, without outputs.
- Data: run [prepare_data.py](../downloads/prepare_data.py) in the same folder as the notebook. It downloads `Dataset/idwiki_part1.parquet` (±140 MB, Indonesian Wikipedia from Hugging Face) and `Dataset/tinyshakespeare.txt`.
- Packages: `pandas`, `pyarrow`, `regex`, `tiktoken`, `transformers`. This module runs on the CPU.
- Step 7 loads the Qwen3 and Qwen3.5 tokenizers from the Hugging Face cache (`HF_HUB_OFFLINE=1`). If you do not have them cached, remove that line so the tokenizers download automatically.
- The notebook saves the tokenizer to `tokenizer/bpe_idwiki_4000.json`, which Module 2 uses.

Author: M Farhan Tandia · Licence CC BY 4.0
