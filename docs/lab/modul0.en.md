# Module 0 · GPU and measuring tools

## Goal & position

Before comparing architectures or training methods, we need measuring tools we can trust. This module builds four tools that every later module uses:

| Tool | Measures | Used for |
|---|---|---|
| `bench` | the time of a GPU operation | tokens/second, ms per step |
| `mem_mb` / `peak_mb` | current and peak GPU memory | predicting *out of memory* |
| `set_seed` | locks every source of randomness | repeatable experiments |
| `log_result` | records one experiment as one CSV row | comparison tables and charts |

```mermaid
flowchart LR
  M0[Module 0<br/>measuring tools] --> M1[Module 1<br/>tokenizer] --> M2[Module 2<br/>GPT & position] --> M3[Module 3<br/>attention]
  style M0 fill:#3f51b5,color:#fff
```

Number labels on this site: **Measured** = lab result, **Formula** = calculated, **Estimate** = not measured yet.

## Theory

### 1. The GPU works asynchronously, so a plain timer lies

When Python runs `y = x @ x` on the GPU, it only *sends* the command to the GPU queue and moves straight on to the next line. Timing with `time.perf_counter()` alone measures only how long it took to send the command.

```mermaid
sequenceDiagram
  participant P as Python
  participant G as GPU
  P->>G: queue the matmul
  Note over P: perf_counter() stops here<br/>without sync
  G-->>G: computes for ±27 ms
  P->>G: torch.cuda.synchronize()
  G-->>P: done
  Note over P: only now is the time right
```

An example from the lab, a 4096 × 4096 matmul in fp32:

| How it was timed | Time | Label |
|---|---|---|
| without `synchronize()` | 0.785 ms | Measured |
| with `synchronize()` | 27.201 ms | Measured |

The correct time gives us compute speed. An N × N matmul takes 2 · N³ operations (one multiply and one add per element per step):

2 · 4096³ = 137,438,953,472 FLOP ≈ 1.374 × 10¹¹ FLOP, then 1.374 × 10¹¹ / 0.027201 seconds ≈ **5.05 TFLOPS** (Formula).

The `bench` function combines three good habits: a few **warmup** runs first, a **sync** after every repeat, and the **median** rather than the mean. The median is not thrown off by one or two repeats slowed down by the system.

!!! warning "Common pitfall"
    The first run without sync can take ±100 ms (Measured). That is cuBLAS initialisation, paid once at the start, not compute time. Without warmup it ends up in your result.

<div class="viz" data-viz="async"></div>

### 2. Number formats: fp32, tf32, bf16, fp16

Computers store decimals like scientific notation, for example 1.2345 × 10³. The bits split three ways: **sign**, **exponent** (range: how large or small) and **mantissa** (precision: how many significant digits).

![Bit layout of fp32, tf32, bf16, fp16](../assets/diagrams/format-bit.svg)

| Format | Exponent | Mantissa | Precision | Maximum value | Used for |
|---|---|---|---|---|---|
| fp32 | 8 | 23 | ±7 digits | 3.4 × 10³⁸ | master weights, optimizer state |
| tf32 | 8 | 10 | ±3 digits | 3.4 × 10³⁸ | Tensor Core compute mode for fp32 matmul |
| bf16 | 8 | 7 | ±2–3 digits | 3.4 × 10³⁸ | modern LLM training and inference |
| fp16 | 5 | 10 | ±3 digits | 65,504 | older inference; training needs *loss scaling* |

LLMs use bf16 because its exponent has 8 bits, like fp32. Large values such as activations and gradients do not turn into `inf`. Only precision is lost, and neural networks tolerate that well.

Real examples from the lab (Measured):

| Format | 1/3 is stored as | 1 + 0.001 | eps (smallest step near 1) |
|---|---|---|---|
| fp32 | 0.3333333433 | 1.001000 | 1.2 × 10⁻⁷ |
| bf16 | 0.3339843750 | **1.000000** | 7.8 × 10⁻³ |
| fp16 | 0.3332519531 | 1.000977 | 9.8 × 10⁻⁴ |

In bf16, 1 + 0.001 stays 1. The smallest step near 1 is 0.0078, so bf16 can store 1.0000 and then jumps straight to 1.0078. The value 1.001 is closer to 1.0000 and gets rounded there.

This is why we use **mixed precision**. A weight update `w = w − lr · grad` is often tiny, say 0.0001. With weights stored in bf16 that update vanishes at every step and the model does not learn. So the heavy matmuls run in bf16 for speed, while master weights and AdamW state stay in fp32.

### 3. Memory: the peak is what hurts

*Out of memory* is caused by a momentary peak, not by what is left at the end. Three numbers from PyTorch:

| Function | Meaning |
|---|---|
| `torch.cuda.memory_allocated()` | memory currently held by tensors |
| `torch.cuda.max_memory_allocated()` | peak since `reset_peak_memory_stats()` |
| `torch.cuda.memory_reserved()` | memory PyTorch has reserved from the GPU (cache) |

Quick arithmetic: an fp32 4096 × 4096 tensor = 16,777,216 numbers × 4 bytes = 67,108,864 bytes = **64 MB** (Formula, 1 MB = 2²⁰ bytes).

Peak ≠ final: `s = (a @ a).relu().sum()` leaves a single number, but while it runs two 64 MB intermediates live at the same time. In training, every layer's activations are kept during the forward pass for the backward pass, so the peak is far above the model size.

Rule of thumb for AdamW training in fp32: **16 bytes per parameter** (weights 4 + gradients 4 + two Adam states 4 + 4), activations not included.

| Model | Arithmetic | Result (Formula) |
|---|---|---|
| 20 million parameters | 20,000,000 × 16 bytes | ±305 MB |
| 1 billion parameters | 1,000,000,000 × 16 bytes | ±14.9 GB, does not fit a 6 GB GPU |

### 4. Seeds: repeatable results, and how much luck matters

All "randomness" on a computer is *pseudo-random*: a sequence fixed by one starting number, the **seed**. `set_seed` locks three sources at once: `random`, `numpy` and `torch`.

Seeds also show how much luck affects a result. In the lab, the exact same small model was trained on the same data with only the initialisation seed changed. Final losses differ by up to ±2.3 times (table in Lab results).

!!! warning "Common pitfall"
    One run per method is not enough to conclude that method A beats B. If the gap is smaller than the spread between seeds, call it a tie. Later modules read small gaps with this rule.

### 5. One experiment = one CSV row

`log_result` appends one row to a CSV (*append* mode) with a timestamp column. Results do not get lost in cell outputs that disappear when a notebook is rerun, and every run can be compared in one table. Every chart on this site is redrawn straight from those lab CSVs.

## Lab results

Setup: NVIDIA GeForce RTX 4050 Laptop GPU 6 GB, PyTorch 2.14 (CUDA 13.0), matmul N = 4096, median of 10 repeats after 3 warmup runs.

**Matmul speed (Measured)**

| Format | ms | TFLOPS |
|---|---|---|
| fp32 | 24.41 | 5.6 |
| tf32 | 12.82 | 10.7 |
| bf16 | 6.49 | 21.2 |

A second run logged to the CSV gave fp32 27.29 ms (5.0 TFLOPS) and bf16 6.82 ms (20.2 TFLOPS). A 5–12% gap between runs is normal on a laptop GPU.

![Matmul 4096 × 4096 on RTX 4050](../assets/charts/modul0_matmul.svg)

**Memory (Measured)**

| Event | Memory |
|---|---|
| before starting | 8.1 MB |
| after creating `a` (fp32 4096 × 4096) | 72.1 MB |
| after `b = a @ a` | 136.1 MB |
| `(a @ a).relu().sum()`: increase at the end | 0.0 MB |
| `(a @ a).relu().sum()`: increase at the peak | 128.0 MB |

**bf16 precision (Measured):** the maximum difference between the fp32 and bf16 matmul results is 1.2467. Values in this matmul are on the order of √4096 = 64, so that difference means a relative bf16 error of about 1–2% (Formula).

**Effect of the seed (Measured)**, small MLP, 200 steps, same data:

| Seed | Final loss |
|---|---|
| 1 | 0.00324 |
| 2 | 0.00213 |
| 3 | 0.00143 |
| 1 (repeated) | 0.00324 |

## Conclusion

- Always time the GPU with warmup, `synchronize()` and the median. Without sync, 0.785 ms is far from the real 27.2 ms.
- bf16 is almost 4 times faster than fp32 on this GPU (6.49 ms vs 24.41 ms) and uses half the memory. The price is precision, so master weights stay in fp32.
- *Out of memory* is decided by the peak, not by final usage.
- Seed-to-seed spread can be 2-fold on a small model. Small gaps between methods need several seeds before drawing a conclusion.

Next, [Module 1](modul1.md) builds our own tokenizer and measures it with these tools.

## Download

- [Module 0 notebook (.ipynb)](../downloads/modul0.ipynb). Notebook in Indonesian, without outputs: run it yourself and compare with the numbers above.
- Needs an NVIDIA GPU with CUDA. The bf16 part needs an Ampere or newer GPU (RTX 30xx, A100, RTX 40xx). The free Colab T4 does not handle bf16 well, so your bf16 numbers will differ.
- This module needs no dataset. Later modules use [prepare_data.py](../downloads/prepare_data.py) to download the data.

Author: M Farhan Tandia · Licence CC BY 4.0
