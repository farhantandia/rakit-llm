# Module 8 · Evaluating LLMs and agents

[Module 7](modul7.md) wrapped up architecture design by comparing two model architecture bundles (the GPT-2 *recipe* and modern *recipe*, covering the 5 choices of position, normalization, FFN, attention, and QK-norm) using `val_loss` and `bpb` (bits per byte) on the Indonesian Wikipedia (IDWiki) validation set. The modern architecture bundle (`ckpt/modul7_modern.pt`, 10,979,328 parameters) reached `val_loss` 2.8546 and `bpb` 1.2423 (Measured), beating the GPT-2 architecture bundle (`ckpt/modul7_gpt2.pt`, 12,256,512 parameters) at `val_loss` 2.9932 and `bpb` 1.3027 (Measured).

Module 8 addresses the gap left by Module 7: `val_loss` only measures pretraining compression, not whether answers are accurate, consistent, or cost-effective in real applications. This module puts five layers of modern evaluation into practice directly on an RTX 4050 Laptop 6 GB GPU using the existing lab checkpoints and data. Full theory, derivations, and interactive animations are in [Theory: Evaluating LLMs and agents](../teori/evaluasi.md).

## Goals

After running this module, we can:

1. Compute **Cohen's kappa** ($\kappa$) from a 2×2 contingency table and compare it with raw percent agreement ($p_o$).
2. Compute **ROUGE-1**, **ROUGE-L**, and **BLEU-1** on IDWiki validation continuations, then contrast them with the unbiased **`pass@k`** estimator backed by local Python unit tests.
3. Measure the flip rate caused by **position bias** in a pairwise judge, then apply position swapping and repetition penalties to reduce **verbosity bias**.
4. Evaluate two local **mini-agent** policies on outcome accuracy, tool selection accuracy, JSON schema validity, step count, and token cost per solved task.
5. Build a **Pareto frontier** (quality `1/bpb` against decode speed and KV cache memory) across 6 checkpoints trained in Modules 2 through 7.

## Prerequisites

- **Knowledge:** [Module 7](modul7.md) (GPT-2 vs modern recipe and KV cache) and [Theory: Evaluating LLMs and agents](../teori/evaluasi.md).
- **Files from earlier modules:** `tokenizer/bpe_idwiki_4000.json`, `data/idwiki_val.bin`, `data/meta.json`, and 6 checkpoints (`ckpt/modul2_learned.pt`, `ckpt/modul2_rope.pt`, `ckpt/modul3_gqa2.pt`, `ckpt/modul3_qknorm.pt`, `ckpt/modul7_gpt2.pt`, `ckpt/modul7_modern.pt`).
- **Environment:** an NVIDIA GPU with CUDA PyTorch, `numpy`, `pandas`, `matplotlib`, and `regex`. All 8 code cells run in 73.6 seconds on an RTX 4050 Laptop 6 GB (Measured), with fixed seed 42.

Number labels on this page: **Measured** (from running the notebook on an RTX 4050 6 GB), **Formula** (computed from closed-form equations), and **Literature** (from cited papers or Stanford CME295 Lecture 7).

## Glossary

| Term | Short meaning |
|---|---|
| Cohen's kappa ($\kappa$) | Agreement between two raters after correcting for agreement expected by chance ($p_e$). |
| `pass@k` | Probability that at least 1 of $k$ candidate solutions passes all unit tests, computed with an unbiased estimator from $n \ge k$ samples. |
| ROUGE-1 / ROUGE-L | Word overlap (unigram) and Longest Common Subsequence overlap against a reference text. |
| BLEU-1 | Unigram precision multiplied by a brevity penalty to discourage overly short outputs. |
| Position swapping | Swapping `(A, B)` to `(B, A)` in a pairwise judge to detect position bias via the flip rate. |
| Verbosity bias | Tendency of an automated judge to score longer answers higher even when they pad with repetition. |
| Outcome vs trajectory | Evaluating an agent by its final environment state (outcome) vs the sequence of steps and tool calls taken (trajectory). |
| Pareto frontier | Set of non-dominated models: no other model is simultaneously more accurate and faster (or uses less memory). |

---

## Step 0 · Verifying Module 7 checkpoints

Before running the five experiments, the notebook reloads the 4,000-token BPE tokenizer (`VOCAB_SIZE` = 4,001), the validation file `data/idwiki_val.bin` (872,246 tokens, 3.3104 bytes per token), and the `GPT` class from Module 7. Both main checkpoints are re-evaluated to verify they match `results/modul7.csv` (Measured):

| Checkpoint | Parameters | `val_loss` | `bpb` |
|---|---:|---:|---:|
| `ckpt/modul7_gpt2.pt` | 12,256,512 | 2.9932 | 1.3027 |
| `ckpt/modul7_modern.pt` | 10,979,328 | 2.8546 | 1.2423 |

The numbers match to 4 decimal places, so every comparison in Steps 1 through 5 starts from a clean baseline.

---

## Step 1 · Inter-rater agreement and Cohen's kappa

Before using human labels to tune an automated judge, we measure inter-rater agreement with **Cohen's kappa** (Formula, Cohen 1960):

$$
\kappa = \frac{p_o - p_e}{1 - p_e}
$$

The notebook first verifies the 2×2 theory example ($N$ = 50, $p_o$ = 0.8000, $p_e$ = 0.5504, $\kappa$ = 0.5552). Next, it generates 20 blind text samples from 10 Indonesian prompts (10 from `modul7_gpt2.pt` and 10 from `modul7_modern.pt`, `temperature` = 0.8, `top_k` = 50, `max_new_tokens` = 80, seed 42), then compares two independent raters under an **initial loose rubric** versus a **revised clear rubric**.

Measured results are logged to `results/l7_kappa.csv` (Measured):

| Scenario | Samples | $p_o$ | $p_e$ | $\kappa$ | Landis & Koch category |
|---|---:|---:|---:|---:|---|
| `contoh_teori_2x2` (Formula) | 50 | 0.8000 | 0.5504 | 0.5552 | moderate |
| `rubrik_awal_20sampel` (Measured) | 20 | 0.9000 | 0.4950 | 0.8020 | almost perfect |
| `rubrik_revisi_20sampel` (Measured) | 20 | 1.0000 | 0.5050 | 1.0000 | almost perfect |

**Takeaway:** in the theory example, raw agreement of 0.8000 looks high, yet correcting for chance agreement (0.5504) drops $\kappa$ to 0.5552 (moderate). On the 20 lab text samples, tightening objective rubric criteria raises $\kappa$ from 0.8020 to 1.0000.

---

## Step 2 · Rule-based metrics: ROUGE, BLEU, and `pass@k`

The second experiment contrasts two families of automated metrics: word overlap on open-ended text continuation, and execution-based verification on code with deterministic unit tests.

### 2a. ROUGE-1, ROUGE-L, and BLEU-1 on IDWiki

The notebook slices 30 fixed passages from `data/idwiki_val.bin`: the first 32 tokens form the prompt, and the next 64 tokens serve as the ground-truth reference. Both Module 7 models continue for 64 tokens (`temperature` = 0.7, `top_k` = 40, seed 42).

Results in `results/l7_rule_metrics.csv` (Measured):

| Model | Prompts | `ROUGE-1 F1` | `ROUGE-L F1` | `BLEU-1` | Avg length (words) |
|---|---:|---:|---:|---:|---:|
| `resep_gpt2` | 30 | 0.2114 | 0.1947 | 0.1687 | 23.07 |
| `resep_modern` | 30 | 0.2118 | 0.2001 | 0.1693 | 23.33 |

The modern recipe edges ahead on all three metrics (for instance `ROUGE-L F1` 0.2001 vs 0.1947). Even so, both stay near 0.21 because an open-ended continuation can read smoothly while choosing different words than the reference article. This shows the limit of surface overlap metrics on free-form generation.

### 2b. Unbiased `pass@k` estimator on 20 Python tasks

For tasks with exact unit tests, we use the unbiased `pass@k` estimator (Formula, Chen et al. 2021):

$$
\text{pass@}k = \mathbb{E}_{\text{problem}} \left[ 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} \right]
$$

The notebook runs 20 mini Python coding tasks (each with 3 test cases) and $n$ = 10 executable candidate implementations per task across two generator profiles. Results in `results/l7_passk.csv` (Measured):

| Generator profile | Tasks | Samples $n$ | Avg passes $c$ | `pass@1` | `pass@3` | `pass@5` |
|---|---:|---:|---:|---:|---:|---:|
| `generator_dasar` | 20 | 10 | 3.50 | 0.3500 | 0.7258 | 0.8812 |
| `generator_terkalibrasi` | 20 | 10 | 5.65 | 0.5650 | 0.9271 | 0.9839 |

**Takeaway:** when a verifier is allowed 5 attempts, `generator_dasar` jumps from 0.3500 (`pass@1`) to 0.8812 (`pass@5`), and `generator_terkalibrasi` rises from 0.5650 to 0.9839. `pass@1` measures single-shot reliability, while `pass@5` measures upside when paired with an automated verifier.

---

## Step 3 · Pairwise judge bias demo (position & verbosity bias)

In LLM-as-a-Judge setups (Literature, Zheng et al. 2023), a pairwise judge returns structured JSON (`alasan`, `skor_a`, `skor_b`, `pemenang`). The notebook tests two systematic biases directly:

1. **Position bias:** across 20 pairs of `resep_gpt2` (A) vs `resep_modern` (B) outputs, the judge receives a 0.15 first-slot preference and is run on both `(A, B)` and the swapped order `(B, A)`.
2. **Verbosity bias:** across 10 pairs from IDWiki validation text, answer A is the concise original passage, while answer B repeats the same passage three times (padded).

Results in `results/l7_judge_bias.csv` (Measured):

| Test | Pairs | A wins initial | A wins swapped | `flip_rate` / bias | Consistent A | Consistent B | Tie |
|---|---:|---:|---:|---:|---:|---:|---:|
| `position_bias_aktif` | 20 | 6 | 4 | 0.1000 | 4 | 14 | 2 |
| `position_netral` | 20 | 4 | 4 | 0.0000 | 4 | 16 | 0 |
| `verbosity_rubrik_polos` | 10 | 1 | 1 | 0.9000 | 1 | 9 | 0 |
| `verbosity_rubrik_anti_ulang` | 10 | 5 | 5 | 0.5000 | 5 | 5 | 0 |

**Takeaway:** position swapping catches the 2 out of 20 pairs that flip when swapped (`flip_rate` = 0.1000) and converts them into Ties. On verbosity, the plain rubric lets padded answers win wrongly 9 out of 10 times (0.9000); adding a repetition penalty lowers that error to 5 out of 10 (0.5000).

---

## Step 4 · Local deterministic mini-agent evaluation

Multi-step agent evaluation must separate final outcomes from intermediate step accuracy. The notebook builds a local sandbox with 2 deterministic tools (`cari_wiki` over 10 local fact entries and `kalkulator` using a safe Python abstract syntax tree / AST evaluator) and runs 15 tasks: 5 lookups, 5 calculations, and 5 two-step lookup-then-calculate tasks.

Two policies are compared in `results/l7_agent_eval.csv` (Measured):

| Configuration | Tasks | `outcome_acc` | `tool_select_acc` | `schema_valid_rate` | Avg steps | Latency (ms) | Tokens / solved task |
|---|---:|---:|---:|---:|---:|---:|---:|
| `agen_baseline` | 15 | 0.6000 | 0.6667 | 0.9333 | 1.00 | 0.060 | 91.6 |
| `agen_react_validasi` | 15 | 1.0000 | 1.0000 | 1.0000 | 1.33 | 0.052 | 119.6 |

**Takeaway:** `agen_baseline` scores high on JSON schema validity (0.9333), yet its `outcome_acc` is only 0.6000 because it stops after one step on all 5 multi-step tasks and misnames 1 argument key. The ReAct loop with schema validation (`agen_react_validasi`) reaches 1.0000 `outcome_acc` at an extra cost of 0.33 steps and 119.6 tokens per solved task.

---

## Step 5 · Pareto frontier across 6 local lab checkpoints

The best model in production is rarely the one with the highest single score. The notebook benchmarks 6 checkpoints trained in Modules 2 through 7 on the RTX 4050 6 GB GPU to plot quality (`1/bpb`, higher is better) against batch-16 KV-cache decode speed (`tok/s`) and FP32 KV cache memory (`MB`).

Results in `results/l7_pareto.csv` (Measured):

| Checkpoint | Parameters | `val_loss` | `bpb` | Quality (`1/bpb`) | Decode b16 (`tok/s`) | KV cache b16 (`MB`) | Pareto status |
|---|---:|---:|---:|---:|---:|---:|---|
| `modul2_learned` | 12,256,512 | 2.9932 | 1.3027 | 0.7677 | 5,449.3 | 72.0 | Dominated |
| `modul2_rope` | 12,158,208 | 2.9034 | 1.2636 | 0.7914 | 3,844.3 | 72.0 | Dominated |
| `modul3_gqa2` | 10,978,560 | 2.8961 | 1.2604 | 0.7934 | 4,284.4 | 24.0 | **Pareto-optimal** |
| `modul3_qknorm` | 12,158,976 | 2.8557 | 1.2428 | 0.8046 | 3,562.4 | 72.0 | **Pareto-optimal** |
| `modul7_gpt2` | 12,256,512 | 2.9932 | 1.3027 | 0.7677 | 6,225.9 | 72.0 | **Pareto-optimal** |
| `modul7_modern` | 10,979,328 | 2.8546 | 1.2423 | 0.8049 | 2,922.9 | 24.0 | **Pareto-optimal** |

**Takeaway:** two checkpoints are clearly **dominated**. `modul2_rope` loses to `modul3_gqa2` on both quality and speed while also using 3 times more KV cache memory (72.0 MB vs 24.0 MB). `modul2_learned` loses to `modul7_gpt2` on speed at the same quality. The other four models form the Pareto frontier: pick `modul7_gpt2` when raw decode speed matters most (6,225.9 tok/s), or `modul7_modern` for the best quality (`val_loss` 2.8546) and smallest KV cache (24.0 MB).

---

## Summary

| Experiment | Question | Measured answer |
|---|---|---|
| 1 · Cohen's kappa | Is raw agreement $p_o$ enough? | No: in the theory example $p_o$ = 0.8000 yields $\kappa$ = 0.5552; sharpening the lab rubric raises $\kappa$ from 0.8020 to 1.0000 |
| 2 · ROUGE & `pass@k` | When do rule-based metrics work best? | Word overlap (`ROUGE-1` ~0.21) is weak on open text; unit-test `pass@k` captures gains from 0.3500 (`pass@1`) to 0.8812 (`pass@5`) |
| 3 · Judge bias | How do we catch pairwise judge bias? | Position swapping catches a 0.1000 `flip_rate`; a repetition penalty cuts length bias from 0.9000 to 0.5000 |
| 4 · Mini-agent | Does schema validity guarantee task success? | No: `agen_baseline` hits 0.9333 schema validity yet only 0.6000 `outcome_acc`; the ReAct loop lifts outcome to 1.0000 |
| 5 · Pareto frontier | Which lab checkpoints are worth picking? | 4 Pareto-optimal models (`modul3_gqa2`, `modul3_qknorm`, `modul7_gpt2`, `modul7_modern`); `modul2_learned` and `modul2_rope` are dominated |

Next step: compare the autoregressive paradigm from Modules 0 to 8 against parallel masked diffusion in [Module 9 · Diffusion LLMs](modul9.md).

## Exercises

1. In Step 1, two raters agree on 40 of 50 samples ($p_o$ = 0.8000). Why is Cohen's kappa only 0.5552?
2. For a coding task with $n$ = 10 samples and $c$ = 2 passing solutions, compute `pass@1` and `pass@3` using the unbiased estimator.
3. Why is `modul2_rope` in Step 5 dominated by `modul3_gqa2`?
4. If an agent achieves 0.95 `tool_select_acc` but only 0.50 `outcome_acc`, name two likely causes based on Step 4.

<details>
<summary>Answers</summary>

1. Because both raters frequently assign the "Good" label (32/50 and 34/50), expected agreement by chance is already high ($p_e$ = 0.5504). Cohen's kappa measures agreement above that chance baseline.
2. `pass@1` = $1 - \binom{8}{1}/\binom{10}{1} = 1 - 8/10 = 0.2000$. `pass@3` = $1 - \binom{8}{3}/\binom{10}{3} = 1 - 56/120 \approx 0.5333$ (Formula).
3. Because `modul3_gqa2` wins on every axis at once: lower `val_loss` (2.8961 vs 2.9034), higher decode speed (4,284.4 vs 3,844.3 tok/s), and 3 times smaller KV cache memory (24.0 vs 72.0 MB).
4. First, JSON arguments passed to a tool do not match its schema (schema mismatch). Second, the agent stops before finishing a multi-step chain or fails to recover when a tool returns an error.

</details>

## Further reading

| Source | Relevant focus |
|---|---|
| Afshine Amidi & Shervine Amidi, *Stanford CME295 Lecture 7: LLM Evaluation* (2026), [YouTube video](https://youtu.be/uoSynlTDyMs) | Core 5-layer evaluation framework, judge biases, agent evaluation, and benchmaxxing (Literature) |
| Jacob Cohen, *A Coefficient of Agreement for Nominal Scales* (1960) | Original definition of Cohen's kappa (Formula / Literature) |
| Mark Chen et al., *Evaluating Large Language Models Trained on Code* (2021), [arXiv:2107.03374](https://arxiv.org/abs/2107.03374) | Derivation of the unbiased `pass@k` estimator (Formula / Literature) |
| Lianmin Zheng et al., *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (2023), [arXiv:2306.05685](https://arxiv.org/abs/2306.05685) | Empirical study of position bias, verbosity bias, and self-enhancement bias (Literature) |
| **Companion theory:** [Theory: Evaluating LLMs and agents](../teori/evaluasi.md) | Full theory walkthrough with interactive judge bias simulator and `pass@k` calculator |

## Download

- [Module 8 notebook (.ipynb)](../downloads/modul8.ipynb), without outputs (Notebook in Indonesian).
- Prerequisites: run [Module 1](modul1.md) through [Module 7](modul7.md) first so the tokenizer, `data/idwiki_val.bin`, and the 6 `ckpt/modul*.pt` checkpoints exist.
- Time: 73.6 seconds on an RTX 4050 Laptop 6 GB (Measured; 8 code cells, 0 errors).
- Results are logged to `results/l7_kappa.csv`, `results/l7_rule_metrics.csv`, `results/l7_passk.csv`, `results/l7_judge_bias.csv`, `results/l7_agent_eval.csv`, and `results/l7_pareto.csv`.

Author: M Farhan Tandia · Licence CC BY 4.0
