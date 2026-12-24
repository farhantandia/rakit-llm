# Module 2A · A first mini GPT

## Goal & position

In this module we build a small GPT from scratch and train it on Indonesian Wikipedia with the tokenizer from [Module 1](modul1.md). This model is the foundation for every later module. Each one swaps a single component through the config and compares the result against this model.

Questions this module answers:

1. What is inside a GPT, and what does each part do?
2. How good is a 12-million-parameter model after ±3.6 minutes of training on a laptop?
3. Why do we need *bits per byte* instead of loss alone?

```mermaid
flowchart LR
  T[text] --> K[tokenizer<br/>Module 1] --> E[embedding<br/>token + position]
  E --> B["6 × block<br/>(attention + MLP)"] --> L[final LayerNorm] --> H[lm_head] --> P[probabilities of the next token]
  style B fill:#3f51b5,color:#fff
```

Positional encoding (how the model knows token order) gets its own module, [Module 2B](modul2b.md). Here we use the simplest method: learned positions, as in GPT-2.

## Theory

### 1. The GPT task: guess the next token

The original Transformer (2017) has two halves: an encoder and a decoder. Modern language models use only one of them.

| Type | Part used | Attention direction | Examples |
|---|---|---|---|
| encoder-only | encoder | both ways: each token sees left and right | BERT |
| encoder-decoder | both | encoder both ways, decoder one way | T5 |
| **decoder-only** | decoder without cross-attention | **one way**: each token sees only earlier tokens | the GPT series, Llama, Qwen |

A GPT is trained for one task only: given a piece of text, guess the next token. 9 tokens give 8 questions at once. An example from the lab data (Measured):

| Question | Context seen | Answer |
|---|---|---|
| 1 | `M` | `ag` |
| 2 | `Mag` | `ell` |
| 3 | `Magell` | `an` |
| … | … | … |
| 8 | `Magellan (pesawat` | ` r` |

The input `x` and the target `y` are the same piece of text shifted by one token. All eight questions are answered in one forward pass, which is why GPT training is efficient. Question 1 is nearly impossible; question 8 is much easier. The longer the context, the easier the guess.

<div class="viz" data-viz="nexttoken"></div>

### 2. Embedding: from id to vector

A token id is just a dictionary index. Id 1025 (`Pada`) is no closer to 1026 than to 3. So each id is replaced by one row of a learned table:

- token table `[4,001, 384]` → 4,001 × 384 = 1,536,384 parameters (Formula);
- position table `[256, 384]` → 256 × 384 = 98,304 parameters (Formula).

The token vector and the position vector are added. Without the position vector, two `\n` tokens in a row have identical vectors and the model cannot tell which came first.

!!! warning "Common pitfall"
    The learned position table has only 256 rows. Feed the model a 300-token piece and you get an error (on the GPU: `device-side assert`). A model with learned positions cannot take input longer than it saw in training. Module 2B tests methods without this limit.

### 3. Self-attention: each token pulls information from earlier tokens

Each token makes three vectors from its embedding through three learned matrices:

| Vector | Role | Library analogy |
|---|---|---|
| **q** (query) | what this token is looking for | the question you write down |
| **k** (key) | what this token offers | the title on a book's spine |
| **v** (value) | the content it hands over if chosen | the book's contents |

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}} + \text{mask}\right) V$$

1. **Score**: `q[i] · k[j]` measures how well token *i*'s question matches token *j*'s title.
2. **Divide by √d<sub>k</sub>**: without it, scores grow with the dimension, softmax becomes too sharp and gradients shrink.
3. **Causal mask**: scores to future tokens become −∞, so their weight is 0.
4. **Softmax per row**: scores become weights ≥ 0 that sum to 1.
5. **Output**: a mix of the v vectors according to the weights.

An example on 6 tokens `Pemb angk it ' l' istr ik`, with weights of the untrained model (Measured):

| asking ↓ / seen → | Pemb | angk | it | ' l' | istr | ik |
|---|---|---|---|---|---|---|
| Pemb | 1.00 | | | | | |
| angk | 0.80 | 0.20 | | | | |
| it | 0.12 | 0.43 | 0.45 | | | |
| ' l' | 0.20 | 0.35 | 0.23 | 0.22 | | |
| istr | 0.12 | 0.10 | 0.39 | 0.10 | 0.28 | |
| ik | 0.16 | 0.21 | 0.21 | 0.07 | 0.20 | 0.15 |

The upper-right triangle is empty because of the mask. The first row is always 1.00: the first token can only see itself. Working out the `angk` row: scores `[0.030, −1.338]` → e<sup>score</sup> `[1.031, 0.262]`, which sum to 1.293 → weights `[0.80, 0.20]`.

**Multi-head**: the computation above runs 6 times in parallel, each with q, k, v of width 64 (6 × 64 = 384). Each head is free to learn its own kind of relation. The six results are concatenated and projected back to 384. Attention parameters per block = 4 × 384² = 589,824 (Formula).

<div class="viz" data-viz="mask"></div>

### 4. MLP, LayerNorm, residual: one full block

```mermaid
flowchart TB
  X0["x (residual stream)"] --> N1[LayerNorm] --> A[attention] --> P1(("+"))
  X0 --> P1
  P1 --> N2[LayerNorm] --> M["MLP 384 → 1536 → 384"] --> P2(("+"))
  P1 --> P2
  P2 --> X1[x to the next block]
```

| Part | Job | Parameters per block |
|---|---|---|
| attention | **communication** between tokens: moves information | 4 × 384² = 589,824 |
| MLP (Linear → GELU → Linear, 4× wide) | **processes** information per token, without looking at other tokens | 8 × 384² = 1,179,648 |
| LayerNorm | evens out each token's scale (mean 0, std 1) | 384 per LayerNorm |
| residual `x + ...` | each block only **adds** a correction to `x` | 0 |

Total per block ≈ 12 × d² (Formula). This shortcut holds for every GPT and is how model size is estimated.

An experiment shows what the residual does. 24 blocks with random weights are stacked, and we measure how similar tokens are to each other and to the input (Measured):

| After block | No residual: between tokens | No residual: to input | With residual: between tokens | With residual: to input |
|---|---|---|---|---|
| 1 | 0.672 | 0.010 | 0.010 | 0.990 |
| 6 | 0.958 | 0.000 | 0.028 | 0.940 |
| 24 | **1.000** | −0.006 | 0.115 | **0.795** |

Without the residual, after 24 blocks every token becomes the same vector (similarity 1.000) and the model cannot tell one token from another. With the residual, the original information survives. The residual also gives gradients a direct path to early layers, which is why models with hundreds of layers can still be trained.

GPT-2 and modern models put LayerNorm **before** attention and the MLP (*pre-norm*), not after the addition as in the original Transformer. The main path `x` is never normalized, so training is more stable.

### 5. Training: loss, learning rate, AdamW

**Loss** = the average −ln(probability given to the right answer). A model that guesses uniformly over 4,001 tokens scores ln(4,001) = 8.294 (Formula). Our untrained model: 8.334 (Measured), almost the same, a sign that initialization is sensible.

The **learning rate** sets how far the weights move each step:

| Phase | Steps | Learning rate | Why |
|---|---|---|---|
| warmup | 0–199 | rises linearly to 0.001 | weights are still random and gradients large; big steps could wreck the model |
| cosine decay | 200–2,999 | falls smoothly to 0.0001 | big steps early, fine-tuning at the end |

**AdamW** keeps two "memories" per parameter: the average gradient (momentum) and the average of its square (so each parameter steps according to its own scale). The settings match GPT-3 and nanoGPT: `betas = (0.9, 0.95)`, weight decay 0.1 on matrices only, gradient clipping 1.0. The memory cost is 16 bytes per parameter (weight, gradient, two Adam states, all fp32).

### 6. Bits per byte: a fair unit

Loss per token depends on the tokenizer. Long tokens make each guess harder but there are fewer guesses. **Bits per byte (bpb)** divides by the number of bytes in the original text, so models with different tokenizers, and even file compressors like gzip, can be compared:

$$\text{bpb} = \frac{\text{loss} / \ln 2}{\text{bytes per token}}$$

A language model is a compressor: the better it guesses the next token, the fewer bits it needs to store the text.

## Lab results

**Data (Measured)**

| | Articles | Tokens | Bytes per token |
|---|---|---|---|
| train | 219,656 | 84,984,943 | 3.32 |
| validation | 2,218 | 872,246 | 3.31 |

The whole corpus is encoded once (68 seconds) and stored as `uint16`, 2 bytes per token, so the train file is only 162 MB. Data is split by article, not by token, so no article ends up half in train and half in validation. Each article ends with a special `<|eot|>` token, so the model's vocabulary is 4,000 + 1 = 4,001.

**Model (Measured)**

| Part | Parameters |
|---|---|
| token embedding (also used as `lm_head`) | 1,536,384 |
| position embedding | 98,304 |
| 6 blocks × 1,770,240 | 10,621,440 |
| final LayerNorm | 384 |
| **total** | **12,256,512** |

The token embedding is reused as the output layer (*weight tying*), saving 1.5 million parameters.

**Small experiments (Measured)**

| Experiment | Result |
|---|---|
| attention scores without / with ÷√64 | score std 8.04 vs 1.01; average largest weight 0.75 vs 0.04 |
| manual vs flash attention (batch 32 × 256) | 8.14 ms / 156 MB vs 4.70 ms / 60 MB, same result (max difference 7.2 × 10⁻⁷) |
| change the token at position 100 | outputs at positions 0–99 do not change at all: the future does not leak |
| one training step, fp32 vs bf16 | 244.1 ms vs 81.1 ms (3.0× faster); peak memory 1,690 MB vs 1,077 MB |

With bf16 the model reaches ±7.4 TFLOPS. That is ±35% of the bf16 matmul speed in [Module 0](modul0.md) (21.2 TFLOPS) (Formula). The rest goes to operations that are not large matrix multiplies: softmax, LayerNorm, GELU, cross-entropy.

**Training: 3,000 steps × batch 32 × 256 tokens (Measured)**

| Step | 200 | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 2,999 |
|---|---|---|---|---|---|---|---|
| val loss (20 batches) | 4.826 | 4.341 | 3.832 | 3.421 | 3.209 | 3.089 | 3.030 |

Final evaluation on the whole validation set: **val loss 2.993, bpb 1.303**. Speed 114,247 tokens/second, peak memory 1,313 MB, 3.6 minutes in total. The model has seen only ±24.6 million tokens, ±0.29 epoch (Formula), so it has not had time to memorize: train loss and val loss stay close. Val loss is still falling at the end, so longer training would give a better model.

![Bits per byte: untrained model, unigram, gzip, xz, and our GPT](../assets/charts/modul2_bpb.svg)

| Baseline | val loss | bpb |
|---|---|---|
| untrained | 8.345 | 3.632 |
| unigram (token frequency only, no context) | 6.901 | 3.003 |
| gzip -9 | | 2.673 |
| xz -9 | | 2.031 |
| **our GPT** | **2.993** | **1.303** |

Our GPT is ±36% more compact than xz (Formula). A loss of 2.993 means the average probability on the right answer is about e<sup>−2.993</sup> ≈ 0.05 (Formula). Out of 4,001 candidates, the model has narrowed each position down to roughly 20 plausible ones.

**Generation** (temperature 0.8, top-k 50, at most 60 tokens; raw output, unedited, in Indonesian):

```text
Pembangkit listrik tenaga uap, sehingga tidak dapat digunakan untuk menjaga sistem pemedahan pergerakan pembangkit yang diperluas.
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

Spelling, grammar, and Wikipedia article structure (a References section, a list of categories, `<|eot|>` at the end) are already right. Meaning and facts are not: the years in the first sentence contradict each other and a category line repeats. Pretraining always goes in this order: form first, meaning and facts later. Meaning and facts need much bigger models and much more data.

**Embeddings after training (Measured)**

| Pair | Similarity before | Similarity after |
|---|---|---|
| ' Januari' – ' Februari' | +0.036 | **+0.854** |
| ' kota' – ' desa' (city – village) | −0.064 | +0.456 |
| ' film' – ' kumbang' (film – beetle) | −0.028 | +0.078 |

The five nearest neighbours of `' Januari'` are all month names: Februari, Maret, Desember, Agustus, November. The neighbours of `' 1945'` are other years. Nobody taught the model what words mean. Meaning emerges from the task of guessing the next token.

## Conclusion

1. **What is inside a GPT:** embeddings (id → vector), then a repeated block. In each block, attention moves information between tokens and the MLP processes it per token. Residuals and LayerNorm keep it all stable. One block ≈ 12 × d² parameters.
2. **12 million parameters, 3.6 minutes:** bpb 1.303, ±36% more compact than xz. The model writes Indonesian with the right form but not yet with meaning.
3. **Why bpb:** loss per token cannot be compared across tokenizers. bpb can, even against file compressors.

This result (val loss 2.993) is the reference for Module 2B, which swaps how the model knows token positions.

## Download

- [Module 2A notebook (.ipynb)](../downloads/modul2a.ipynb), in Indonesian, without outputs.
- Prerequisites: `Dataset/idwiki_part1.parquet` from [prepare_data.py](../downloads/prepare_data.py), and `tokenizer/bpe_idwiki_4000.json` from Module 1.
- Packages: `torch` (with CUDA), `numpy`, `pandas`, `pyarrow`, `regex`, `matplotlib`. Runs on a 6 GB laptop GPU.
- The "Bandingkan dengan nanoGPT" (compare with nanoGPT) sections link to files in `nanoGPT/` and `minGPT/`. Clone [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT) and [karpathy/minGPT](https://github.com/karpathy/minGPT) next to the notebook for those links to open.
- The notebook saves `data/*.bin` and the checkpoint `ckpt/modul2_learned.pt`, which Module 2B uses.

Author: M Farhan Tandia · Licence CC BY 4.0
