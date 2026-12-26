# Module 9 · Diffusion LLMs

After [Module 0](modul0.md) through [Module 7](modul7.md) built **autoregressive (AR)** language models and [Module 8](modul8.md) evaluated them, this final module tests a completely different generation paradigm. In AR models, text is generated one token at a time from left to right with *causal attention*. Its best result is the modern architecture bundle (*modern recipe*, combining the 5 components RoPE, RMSNorm, SwiGLU, GQA-2, and QK-norm) in [Module 7](modul7.md) (`ckpt/modul7_modern.pt`, 10,979,328 parameters), which reached `val_loss` 2.8546 (`bpb` 1.2423) on the Indonesian Wikipedia (IDWiki) validation set (Measured).

Module 9 tackles that sequential 1-token-per-step bottleneck directly on the same laptop (RTX 4050 Laptop 6 GB) using a **Masked Diffusion Language Model (MDLM)**. Instead of typing one token per step, a diffusion model starts from a sequence filled with `[MASK]` tokens and reveals many tokens at once across iterative steps. The full theory, ELBO derivation, and comparison of MDLM, LLaDA, and Block Diffusion live in [Theory: Diffusion LLMs](../teori/diffusion.md).

To keep the comparison fair, we keep the Module 7 modern recipe architecture intact and change only two things:

1. **Bidirectional attention:** flip `is_causal=True` to `is_causal=False`, so each `[MASK]` position reads both left and right context at once.
2. **`[MASK]` token and $1/t$ ELBO objective:** add 1 special `[MASK]` token (ID 4,001, making `vocab_size` 4,002 and total parameters 10,979,712), then train the model to predict original tokens only at `[MASK]` positions across the full masking range $t \in (0, 1]$.

## Goals

After reading and running this module, we can:

1. Verify numerically that the $1/t$-weighted ELBO estimator gives an untrained random-model loss consistent with the theoretical bound $\ln(4{,}002) = 8.2945$ nats (Formula).
2. Compare training cost and modeling quality (ELBO, BPB, training speed, peak VRAM) between MDLM and AR Modern GPT under the exact same 3,000-step budget.
3. Measure parallel generation throughput (`tok/s`) at `steps = 8, 16, 32, 64` for `batch = 1` and `batch = 16`, and pinpoint where diffusion beats or falls behind AR + KV cache.
4. Judge the text quality difference between *low-confidence remasking* and *random remasking*, and observe diffusion's native strength on middle-of-sentence *infilling*.

## Prerequisites

- **Knowledge:** [Module 7](modul7.md) (modern recipe and KV cache) and [Theory: Diffusion LLMs](../teori/diffusion.md) (forward/reverse process, $1/t$ ELBO, and remasking).
- **Files from earlier modules:** vocabulary `tokenizer/bpe_idwiki_4000.json` (Module 1), data `data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json` (Module 2A), and baselines `results/modul7.csv` and `results/modul7_kv.csv` (Module 7).
- **Hardware & time:** an NVIDIA GPU supporting bf16 and FlashAttention SDPA (RTX 4050 Laptop 6 GB). Total notebook runtime from top to bottom is about 6 minutes (Measured; 359 seconds).

## Short glossary

| Term | Short meaning |
|---|---|
| Absorbing-state / Masked Diffusion | Discrete diffusion that corrupts text by replacing selected tokens with a single special `[MASK]` token. |
| Bidirectional attention | Full attention without a *causal mask* (`is_causal=False`), so every token sees both left and right sides at once. |
| ELBO (Evidence Lower Bound) | Lower bound on $\log p_\theta(x_0)$; its negation gives an upper bound on NLL (*Negative Log-Likelihood*) comparable to AR `val_loss`. |
| Stratified sampling of $t$ | Splitting $[\epsilon, 1]$ into $B$ uniform sub-intervals within each batch to reduce gradient variance from the $1/t$ weight. |
| Low-confidence remasking | Locking in predicted tokens with the highest probability and remasking the rest to be re-predicted in later steps. |
| Random remasking | Unmasking and remasking positions at random following the $s/t$ schedule. |
| Infilling | Filling a missing middle span of a sentence using both left and right context simultaneously. |

## Fair experiment setup

Every external variable (dataset, context length, batch size, optimizer, learning-rate schedule, precision, step count, and seed) is locked identical to the [Module 7](modul7.md) modern recipe.

| Component | AR Modern GPT (`ckpt/modul7_modern.pt`) | MDLM Modern (`ckpt/modul8_diffusion.pt`) |
|---|---|---|
| Dataset | IDWiki BPE 4k (84,984,943 train tokens, 872,246 val tokens) | Identical |
| Vocabulary (`vocab_size`) | 4,001 (4,000 BPE + `eot = 4000`) | 4,002 (+ `[MASK] = 4001`) |
| Architecture | 6 layers, `d_model = 384`, 6 q heads, 2 kv heads (GQA-2), RoPE, RMSNorm, SwiGLU 1,024, QK-norm | Identical |
| Attention pattern | Causal (`is_causal=True`) | Bidirectional (`is_causal=False`) |
| Parameter count | 10,979,328 (Measured) | 10,979,712 (+384 for 1 `[MASK]` row, Measured) |
| Training | 3,000 steps, `B = 32`, `T = 256` (~24.58 million tokens), AdamW `lr` 1e-3 to 1e-4, warmup 200, bf16, seed 42 | Identical |
| Objective | Next-token cross-entropy | Weighted masked cross-entropy ($1/t$, stratified $t \in [10^{-3}, 1]$) |

The core code diff from Module 7 GPT to MDLM touches only one attention line, the $1/t$ loss function, and the iterative sampling loop:

```python
# 1. Single change in attention: disable causal mask
y = F.scaled_dot_product_attention(
    q, k, v, is_causal=False, enable_gqa=(self.n_kv_head != self.n_head)
)

# 2. 1/t-weighted ELBO loss (only on [MASK] positions)
ce = F.cross_entropy(logits.view(-1, logits.size(-1)), x0.view(-1), reduction="none").view(B, L)
loss = ((ce * mask.float()) / t[:, None]).sum() / (B * L)
```

## Step 1: numeric verification of ELBO

Before starting the 3,000-step training run, we check two things on a freshly initialized random model:

1. The test sentence `"Jakarta adalah ibu kota negara Indonesia"` splits into 7 BPE tokens; at $t = 0.5$, part of the positions immediately turn into `[MASK]`.
2. If the $1/t$ estimator is unbiased, the average `mdlm_loss` on an untrained model should sit close to $-\ln(1/4{,}002) = 8.2945$ nats (Formula).

**Result (Measured):** the mean ELBO over 10 random validation batches is **8.3840 nats** (about 1% away from 8.2945 nats due to batch sampling noise). This confirms that the $1/t$ weighting and $B \times L$ normalization are implemented properly.

## Step 2: MDLM vs AR Modern GPT training results

Final MDLM evaluation uses a Monte Carlo average of `k_mc = 8` stratified $t$ samples across all 106 fixed batches of `data/idwiki_val.bin` (3.3149 bytes per token), then converts to BPB with the same formula as Module 7: $\text{BPB} = \text{ELBO} / (\ln 2 \times 3.3149)$.

**Result (Measured, `results/modul8_diffusion.csv` vs `results/modul7.csv`):**

| Model (3,000 steps, seed 42, bf16) | Parameters | Val NLL / ELBO | BPB | Training speed | Peak VRAM | Duration |
|---|---|---|---|---|---|---|
| AR Modern GPT (`modul7_modern.pt`) | 10,979,328 | 2.8546 (exact NLL) | 1.2423 | 98,037 tok/s | 1,605 MB | 4.2 min |
| MDLM Modern (`modul8_diffusion.pt`) | 10,979,712 | 4.4611 (ELBO) | 1.9415 | 86,520 tok/s | 1,386 MB | 4.7 min |

During training, `val_elbo` (20 batches, `k_mc = 2`) dropped smoothly from 6.343 (step 250) to 5.140 (step 1,000), 4.755 (step 2,000), down to 4.580 at step 2,999, with full validation reaching **4.4611** (BPB **1.9415**).

Three takeaways from these measured numbers:

1. **Comparable training cost:** MDLM training throughput (86,520 tok/s) is only about 11.7% slower than AR (98,037 tok/s) because *bidirectional attention* evaluates the full $T \times T$ matrix without skipping the upper triangle. Peak VRAM stays light (1,386 MB, well under the 6 GB limit).
2. **NLL gap at small token budgets:** at 3,000 steps (~24.58 million tokens), MDLM ELBO sits +1.6065 nats above AR NLL. This matches the literature (Literature, Sahoo et al. 2024; Nie et al. 2025): in each diffusion step, only half the tokens on average contribute to the loss, and the model must learn every noise level $t \in (0, 1]$ at once. Diffusion therefore needs more training tokens to catch up to AR NLL.
3. **ELBO is an upper bound:** 4.4611 is an upper bound on NLL rather than exact NLL. The true NLL gap can be slightly tighter than this bound.

## Step 3: parallel generation speed and remasking strategies

Diffusion's main payoff shows up during **generation**: we can freely pick the number of steps $S$. Here we measure median throughput (`tok/s`) at `steps = 8, 16, 32, 64`, `batch = 1` and `batch = 16`, for `gen_len = 128` (`low_conf` and `random`) and `gen_len = 252` (`low_conf`, filling `BLOCK_SIZE = 256` after the 4-token prompt `"Indonesia adalah"`).

Baseline AR Modern GPT + KV cache from `results/modul7_kv.csv` (Measured): **254.4 tok/s** at `batch = 1` and **3,665 tok/s** at `batch = 16`.

**`low_conf` throughput results (Measured, `results/modul8_gen.csv`):**

| MDLM configuration (`low_conf`) | `steps = 8` | `steps = 16` | `steps = 32` | `steps = 64` |
|---|---|---|---|---|
| `batch = 1`, `gen_len = 128` | 2,200.6 tok/s (8.7× AR) | 1,341.6 tok/s (5.3× AR) | 652.7 tok/s (2.6× AR) | 328.2 tok/s (1.3× AR) |
| `batch = 16`, `gen_len = 128` | 16,239.6 tok/s (4.4× AR) | 8,586.0 tok/s (2.3× AR) | 4,276.3 tok/s (1.2× AR) | 2,053.9 tok/s (0.56× AR) |
| `batch = 1`, `gen_len = 252` | 5,700.8 tok/s | 2,704.8 tok/s | 1,177.7 tok/s | 650.5 tok/s |
| `batch = 16`, `gen_len = 252` | 21,456.3 tok/s | 10,614.6 tok/s | 5,340.2 tok/s | 2,721.1 tok/s |

At `gen_len = 128`, the `random` strategy records nearly identical throughput (`batch = 1`: 3,427.4 / 1,265.9 / 593.9 / 302.4 tok/s; `batch = 16`: 17,754.5 / 8,697.0 / 4,496.6 / 2,109.9 tok/s, Measured).

Two technical patterns stand out clearly:

- **At `batch = 1`, diffusion wins all the way to `steps = 64`:** on an 11-million-parameter model at batch 1, AR is bottlenecked by per-step *launch overhead* for 1 token (254.4 tok/s). Diffusion unmasks 2 to 16 tokens per step and jumps to 2,200.6 tok/s (`gen_len = 128`) and 5,700.8 tok/s (`gen_len = 252`).
- **At `batch = 16`, the crossover happens at `steps = 64`:** up to `steps = 32`, MDLM stays faster than AR + KV cache (4,276.3 vs 3,665 tok/s). At `steps = 64`, MDLM drops to 2,053.9 tok/s because global diffusion **has no KV cache** and recomputes full 132-token attention on every step. This is the exact motivation behind **Block Diffusion (BD3-LM)**, which combines KV caching across blocks with parallel diffusion inside each block (Literature).

**Text quality comparison (`low_conf` vs `random`):**

From the prompt `"Indonesia adalah"` (64 new tokens, temperature 0.8):

- **`low_conf`:** at `steps = 32`, it writes fluent Wikipedia-style Indonesian (*"Indonesia adalah sebuah asteroid Troya, yang terletak dekat dengan bumi..."*, factually wrong as expected for an 11M model). At `steps = 16` and `64`, however, it sometimes locks into repeating frequent boilerplate tokens (`Catatan`, `Filmografi`) because common words receive the highest early confidence scores.
- **`random`:** produces more varied text without rigid repetition, but suffers more broken word fragments at `steps = 8` and `16`, improving noticeably by `steps = 64`.

## Step 4: middle-of-sentence infilling test

To test the advantage of bidirectional context, we take 3 validation excerpts of 48 tokens from `data/idwiki_val.bin`, replace 12 tokens at positions 18 to 29 with `[MASK]`, and keep both left and right context intact. MDLM fills the gap in `steps = 16` (`low_conf`) with zero *fill-in-the-middle* retraining.

**Result (Measured):**

- **Example 1:** left context ends on `197` and right context begins with `Guillermo. "Venezuela, integración`. MDLM fills the span with `8. Legia, Armello,`, completing the year `1978.` and matching the name-list structure right before `Guillermo`.
- **Examples 2 & 3:** the model fills the gap with encyclopedia-style phrasing that links syntactically to both sides, though factual accuracy remains limited by the 10.98-million-parameter size and 3,000 training steps.

A standard AR model cannot do this naturally because its *causal mask* prevents middle positions from attending to the right context.

## Summary

1. Turning AR Modern GPT ([Module 7](modul7.md)) into a Masked Diffusion LM takes only disabling `is_causal` and adding 1 `[MASK]` token (10,979,712 parameters).
2. Under the same small budget (3,000 steps, seed 42), MDLM reaches `elbo_val_loss = 4.4611` (`bpb = 1.9415`, 86,520 tok/s, 1,386 MB VRAM, 4.7 minutes), still behind AR NLL `2.8546` (`bpb = 1.2423`) because diffusion needs more training tokens.
3. At generation time, MDLM leads heavily at `batch = 1` (up to 8.7× AR at `steps = 8`) and stays faster at `batch = 16` up to `steps = 32` (4,276.3 vs 3,665 tok/s), before falling behind at `steps = 64` due to the lack of a KV cache.
4. Bidirectional attention provides native middle-of-sentence *infilling* in a single generation pass.

## Exercises

1. Why does MDLM speed at `batch = 16` and `steps = 64` (2,053.9 tok/s) fall below AR Modern + KV cache (3,665 tok/s), even though MDLM runs fewer *forward passes* (64) than AR (128)?
2. Change `MAX_STEPS` in the notebook from 3,000 to 6,000 steps. How much further does `elbo_val_loss` drop, and does boilerplate repetition under `low_conf` decrease?
3. In Step 4 (*infilling*), try `steps = 4` and `steps = 32` instead of `steps = 16`. Observe how the transition into the right context changes.

<details>
<summary>Short answer key (Exercise 1)</summary>

At each decode step, AR + KV cache processes only 1 new token per sequence (16 tokens per step at `batch = 16`), whereas global diffusion without a KV cache processes the entire sequence (132 tokens per sequence, 2,112 tokens per step). Across 64 steps, MDLM processes 64 × 2,112 = 135,168 tokens, far more than the 128 × 16 = 2,048 tokens processed during AR decode (Formula).

</details>

## Further reading

- [Theory: Diffusion LLMs](../teori/diffusion.md): full $1/t$ ELBO derivation, 6-token numeric walkthrough, and comparison of MDLM, LLaDA, and Block Diffusion.
- Stanford CME 295 (Autumn 2026), Lecture 8: *Diffusion LLMs* by Afshine Amidi & Shervine Amidi ([YouTube](https://youtu.be/rkByitBwAQo)).
- Subham Sekhar Sahoo et al. (NeurIPS 2024), *Simple and Effective Masked Diffusion Language Models* ([arXiv:2406.07524](https://arxiv.org/abs/2406.07524)).
- Shen Nie et al. (2025), *Large Language Diffusion Models (LLaDA)* ([arXiv:2502.09992](https://arxiv.org/abs/2502.09992)).
- Marianne Arriola et al. (ICLR 2025 Oral), *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models* ([arXiv:2503.09573](https://arxiv.org/abs/2503.09573)).

## Download

- [Module 9 notebook (.ipynb)](../downloads/modul9.ipynb), without outputs (Notebook in Indonesian).
- Prerequisites: tokenizer (`tokenizer/bpe_idwiki_4000.json`), data (`data/idwiki_train.bin`, `data/idwiki_val.bin`, `data/meta.json`), and [Module 7](modul7.md) baselines (`results/modul7.csv`, `results/modul7_kv.csv`).
- Packages: `torch` with CUDA (2.14.0), `numpy`, `pandas`, `matplotlib`, `regex`.
- Time: about 6 minutes on an RTX 4050 Laptop 6 GB (Measured; 359 seconds total: training 316.5 seconds, generation benchmark 35.8 seconds, initial check 4.3 seconds, remaining cells under 3 seconds).
- Results are saved to `results/modul8_diffusion.csv` and `results/modul8_gen.csv`; the checkpoint is saved to `ckpt/modul8_diffusion.pt`.

Author: M Farhan Tandia · Licence CC BY 4.0
