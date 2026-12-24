# Module 3 · Attention

## Goal & position

[Module 2B](modul2b.md) chose RoPE (val loss 2.903). This module takes attention itself apart, with the same model and training setting.

Questions this module answers:

1. How expensive does attention get as context grows, and how do FlashAttention and the KV cache deal with it?
2. How much KV cache do GQA and MQA (used in Llama 3, Qwen3, Mistral) save, and how much quality do they lose?
3. Are sliding window and QK-norm worth using?

There are two kinds of change, and they need to be kept apart:

| | Question | In this module | Effect on quality |
|---|---|---|---|
| **implementation** | *how* attention is computed | manual vs FlashAttention, KV cache | none: the result is identical |
| **mechanism** | *what* is computed | MHA/GQA/MQA, sliding window, QK-norm | can change; has to be measured |

## Theory

### 1. Why long context is expensive

Each token checks every earlier token, so T tokens produce T × T scores. Computed by hand, all those scores sit in VRAM as a `[B, h, T, T]` tensor. For batch 8 and 6 heads in bf16 (Formula):

| T | One score tensor, one layer | Compared with T = 256 |
|---|---|---|
| 256 | 6 MB | ×1 |
| 1,024 | 96 MB | ×16 |
| 4,096 | 1,536 MB | ×256 |
| 8,192 | 6,144 MB | ×1,024 |

A context 32 times longer means 1,024 times the memory. At T = 8,192, one score tensor in one layer is already more than a 6 GB laptop GPU holds.

### 2. The bottleneck is often memory traffic, not arithmetic

A GPU has two kinds of memory: **HBM/VRAM** (large but relatively slow) and on-chip **SRAM** (small but very fast). The key measure is *arithmetic intensity*: how many operations are done per byte fetched from VRAM.

An example with this lab's GPU: bf16 matmul measured 21.2 TFLOPS in [Module 0](modul0.md), and the RTX 4050 Laptop's VRAM bandwidth is 192 GB/s by spec. To keep the Tensor Cores busy, each byte has to feed ±110 operations (Estimate). When generating 1 token at batch 1, each bf16 weight (2 bytes) is used for only 2 operations, which is 1 operation per byte. The GPU spends more time waiting for data than computing.

| Phase | Nature | What speeds it up |
|---|---|---|
| training and prefill (processing the prompt) | many tokens at once, compute-bound | fast matmul kernels, bf16 |
| decode (making tokens one at a time) | memory-bound | read less data: a small KV cache (GQA), bigger batches |

### 3. FlashAttention: never build the T × T table

Softmax needs the max and the sum of a whole row, which is why the manual method builds the T × T table. FlashAttention uses three tricks:

1. **Tiling**: k and v are processed in small blocks (say 64 tokens) that fit in SRAM.
2. **Online softmax**: keep three running values, the max so far (m), the sum of e<sup>score − m</sup> (l), and the weighted sum of v (acc). When a larger score turns up, the old results are multiplied by a correction factor e<sup>old m − new m</sup>.
3. **Recompute**: in the backward pass, scores are recomputed from q and k instead of stored. Recomputing is cheaper than reading and writing a T × T table to VRAM.

The result is identical to ordinary attention; FlashAttention only changes *how* it is computed. Blocks entirely in the future (causal) are skipped, so the work is also roughly halved.

| | FlashAttention 1 (2022) | FlashAttention 2 (2023) | FlashAttention 3 (2024) |
|---|---|---|---|
| outer loop | key/value blocks | query blocks, easier to parallelize | query blocks, plus asynchronous data movement |
| GPU | general | general, including the RTX 40 series | Hopper only (H100/H200), plus FP8 |
| used in | | PyTorch SDPA, vLLM | vLLM and training on Hopper |

<div class="viz" data-viz="flash"></div>

### 4. KV cache: don't recompute old tokens

Without a cache, every new token makes the model reprocess the whole text. But the k and v of old tokens do not change, because old tokens do not see new ones (causal). So each layer's k and v are stored, and a new token only computes its own q, k, v.

```text
no cache:    [t0 ... t199] → forward 200 tokens → t200
             [t0 ... t200] → forward 201 tokens → t201
with cache:  [t199] + cache k,v 0..198 → forward 1 token → t200
             [t200] + cache k,v 0..199 → forward 1 token → t201
```

Cache size per token = 2 (k and v) × layers × kv_heads × head_dim × 2 bytes (bf16) (Formula). In serving, this cache decides how many users fit at once, not the model weights. vLLM manages it in blocks (PagedAttention) so no memory is wasted.

<div class="viz" data-viz="kvcache"></div>

### 5. MHA, GQA, MQA: sharing k and v

```text
MHA   (6 kv heads): q0 q1 q2 q3 q4 q5 → k0 k1 k2 k3 k4 k5   (each q head has its own k/v)
GQA-2 (2 kv heads): q0 q1 q2 | q3 q4 q5 → k0 | k1          (3 q heads share 1 k/v)
MQA   (1 kv head):  q0 q1 q2 q3 q4 q5 → k0                 (all share 1 k/v)
```

The KV cache shrinks by the number of q heads per kv head. Qwen3-4B uses 32 q heads and 8 kv heads, so its cache is 4 times smaller than with MHA.

<div class="viz" data-viz="gqa"></div>

### 6. Sliding window and QK-norm

**Sliding window**: each token sees only the last W tokens. Through the stack of layers, information can still travel further (6 layers × W). The KV cache stops growing after W tokens. The *hybrid* variant uses windows in some layers and full attention in the rest, as in Gemma 3 and gpt-oss.

**QK-norm**: each head's q and k are normalized with RMSNorm before the score, so their length is always ±√64 = 8 (times a learned gamma). Attention scores cannot grow without limit, and softmax cannot collapse onto a single token. The cost is only 6 layers × 2 × 64 = 768 parameters (Formula). Used in OLMo 2, Qwen3, and Gemma 3.

<div class="viz" data-viz="mask" data-mode="window"></div>

## Lab results

**1. Attention cost, forward + backward, batch 8 × 6 heads (Measured)**

| T | manual (ms) | manual (MB) | flash (ms) | flash (MB) |
|---|---|---|---|---|
| 256 | 2.07 | 66 | 0.71 | 22 |
| 512 | 9.23 | 211 | 1.14 | 43 |
| 1,024 | 28.24 | 805 | 1.90 | 84 |
| 2,048 | 112.44 | 3,149 | 6.53 | 169 |
| 4,096 | 4,085.59 | 12,448 | 21.86 | 338 |
| 8,192 | out of memory | | 75.10 | 675 |

![Attention time: manual vs flash](../assets/charts/modul3_biaya_ms.svg)

![Peak attention memory: manual vs flash](../assets/charts/modul3_biaya_mb.svg)

Manual memory grows ±4 times each time T doubles (∝ T²); flash memory grows exactly 2 times (∝ T). At T = 2,048, flash is 17 times faster and uses 19 times less memory (Formula, from the table).

!!! warning "Common pitfall: running out of VRAM is not always an error"
    Manual attention at T = 4,096 needs 12.4 GB on a 6 GB GPU, yet it does not crash. It takes 4.1 seconds, 36 times slower than T = 2,048, where ±4 times would be expected. The most likely cause: on Windows/WSL2 the NVIDIA driver borrows system RAM over PCIe (*sysmem fallback*) when VRAM is full. In training this shows up as training that suddenly gets very slow, not as an error. On a Linux server, exceeding VRAM is an out-of-memory error straight away.

Manual and flash agree up to bf16 precision: a max difference of 1.6 × 10⁻² between them, 7.7 × 10⁻³ between flash in bf16 and fp32.

**2. A mini FlashAttention in Python (Measured)**

| Check | Result |
|---|---|
| difference from manual attention, fp32 | 4.2 × 10⁻⁷ (T = 256), 8.3 × 10⁻⁷ (T = 1,024) |
| the same difference, fp64 | 6.7 × 10⁻¹⁶ |
| largest score table built | `[64, 64]`, against `[1,024, 1,024]` for the manual method (256 times smaller) |
| blocks computed | 136 of 256 (53%); the rest are in the future and skipped |
| time | 24.94 ms (Python) vs 0.080 ms (real FlashAttention) |

The difference drops by hundreds of millions of times when precision goes from fp32 to fp64. So the algorithm is exact, and what is left is rounding. The Python version is ±300 times slower because every block becomes its own GPU kernel call; the real one does everything in a single kernel.

**3. KV cache, generating 240 tokens greedily (Measured)**

| | Time | Tokens/second | ms per token, first → last |
|---|---|---|---|
| no cache | 2.49 s | 96.3 | 2.43 → 16.02 |
| with cache | 0.82 s | 293.1 | 3.05 → 9.28 |

With the cache it is 3.0 times faster, and all 240 tokens match the no-cache run exactly. Time per token still creeps up because the cache keeps growing and is copied on every token (`torch.cat`). vLLM's PagedAttention avoids this copy.

KV cache size in bf16 (Formula):

| Model | Layers with KV | q heads | KV heads | head_dim | Per token | 32,768 tokens |
|---|---|---|---|---|---|---|
| lab model | 6 | 6 | 6 | 64 | 9 KB | 0.28 GB |
| Qwen3-4B | 36 | 32 | 8 | 128 | 144 KB | 4.50 GB |
| Qwen3-4B if it used MHA | 36 | 32 | 32 | 128 | 576 KB | 18.00 GB |
| Qwen3.5-4B (hybrid) | 8 | 16 | 4 | 256 | 32 KB | 1.00 GB |

Qwen3-4B at 32 thousand tokens needs 4.5 GB of cache per user. Eight users at once means 36 GB, far more than the model's ±8 GB of bf16 weights (Formula). Qwen3.5-4B uses full attention in only 8 layers; the other layers use linear attention, whose cache does not grow.

**4. MHA vs GQA vs MQA, 3,000 steps (Measured, except KV cache per token = Formula)**

| | KV heads | Parameters | val loss | bpb | KV cache per token |
|---|---|---|---|---|---|
| MHA (RoPE, Module 2B) | 6 | 12,158,208 | 2.9034 | 1.2636 | 9.0 KB |
| GQA-2 | 2 | 10,978,560 | 2.8961 | 1.2604 | 3.0 KB |
| MQA | 1 | 10,683,648 | 2.8944 | 1.2597 | 1.5 KB |

![Val loss: MHA, GQA/MQA, sliding window and QK-norm](../assets/charts/modul3_kv.svg)

The differences of −0.007 and −0.009 are smaller than seed-to-seed variation (±0.01–0.02), so all three are **tied**. What is certain: a KV cache 3–6 times smaller and ±10% fewer parameters, with no quality loss at this scale. For large models, the GQA paper (Ainslie et al., 2023) reports that MQA starts to lose quality while GQA nearly matches MHA. That is why GQA is the standard today.

**5. Sliding window (Measured)**

The RoPE model trained without a window, then tested with window W:

| W | 8 | 16 | 32 | 64 | 128 | no window |
|---|---|---|---|---|---|---|
| val loss | 3.4648 | 3.2530 | 3.0921 | 2.9770 | 2.9182 | 2.9034 |

Each time W doubles, the loss penalty roughly halves. At W = 128 the penalty is only +0.015 (Formula, from the table): nearly everything the model uses to guess is in the last 128 tokens.

Trained from the start with window 64 (3,000 steps):

| | val loss | Difference from full attention |
|---|---|---|
| full attention | 2.9034 | |
| window 64 in every layer | 2.9594 | +0.056 |
| hybrid: 5 layers with window 64 + 1 full layer | 2.9016 | −0.002 |

A window in every layer costs real quality. One full layer out of six is enough to remove the penalty. Training with a window is ±7–9% slower in this lab because the hand-made mask cannot use the flash kernel.

KV cache per sequence in bf16 (Formula):

| Context | Full | Window 64 | Hybrid |
|---|---|---|---|
| lab model, 256 tokens | 2.25 MB | 0.56 MB | 0.84 MB |
| lab model, 32,768 tokens | 288 MB | 0.56 MB | 48.5 MB |
| Qwen3-4B, 32,768 tokens, window 4,096, hybrid 5:1 | 4.5 GB | 0.56 GB | 1.22 GB |

**6. QK-norm: a stress test at high learning rates, 1,000 steps (Measured)**

The normal learning rate in this lab is 0.001. To provoke instability, it was raised 10 and 30 times:

| Learning rate | QK-norm | final val loss | Max attention score |
|---|---|---|---|
| 0.01 | no | 4.9864 | 5,907.9 |
| 0.01 | yes | **3.7534** | 16.8 |
| 0.03 | no | 5.9127 | 44,160.6 |
| 0.03 | yes | **3.7923** | 19.5 |

Baseline, the normal model (learning rate 0.001, no QK-norm): max score per layer from 12.3 to 39.6. Without QK-norm, attention scores blow up into the tens of thousands and softmax effectively picks a single token, so the model barely learns. With QK-norm, scores stay below 20 and training still works at 30 times the learning rate.

![High learning rate stress test](../assets/charts/modul3_qknorm.svg)

**7. QK-norm at the normal learning rate, 3,000 steps (Measured)**

The stress test above leaves one question open: does QK-norm cost quality when training runs normally? The same model was trained again with QK-norm, learning rate 0.001, seed 42:

| | Without QK-norm (Module 2B) | With QK-norm |
|---|---|---|
| val loss | 2.9034 | **2.8557** (−0.048) |
| bits per byte | 1.2636 | 1.2428 |
| max attention score per layer | 12.3 to 39.6 | 10.0 to 12.4 |
| training tokens/second (same session, high learning rate runs) | ±88,000 | ±79,000 (−10%) |
| peak memory (same session, high learning rate runs) | 1,394 MB | 1,541 MB (+147 MB) |
| extra parameters | | +768 |

Quality does not drop; it is 0.048 better, above the ±0.02 noise margin used in this lab. With only 1 seed, the safe conclusion is "no worse, probably slightly better". Calling it better needs 2–3 more seeds.

The cost is ±10% in speed. Training tokens per second are compared between runs from the same session, because the Module 2B run was measured on another day. The cause is that `nn.RMSNorm` runs as a separate kernel for q and k in every layer. In large training runs this operation is usually fused with others, so it costs far less.

<div class="viz" data-viz="qknorm"></div>

## Conclusion

1. **FlashAttention and the KV cache are implementation, not mechanism:** the results are identical, but attention memory drops from ∝ T² to ∝ T and generation gets 3 times faster. Both are a must, and PyTorch SDPA and vLLM already use them automatically.
2. **In serving, the KV cache sets the capacity.** A 4B model at 32 thousand tokens needs more cache than its own weights once it serves a few users.
3. **GQA cuts the KV cache 3–6 times with no quality loss** at this lab's scale. The literature shows the same for GQA in large models.
4. **A pure sliding window costs quality; a hybrid does not.** One full-attention layer among the window layers is enough, and the KV cache stays much smaller.
5. **QK-norm locks the scale of attention scores** for 768 parameters, and makes training survive a 30 times larger learning rate. At the normal learning rate quality does not drop (2.8557 vs 2.9034, 1 seed), at a cost of ±10% speed without a fused kernel.

## Download

- [Module 3 notebook (.ipynb)](../downloads/modul3.ipynb), in Indonesian, without outputs.
- Prerequisites: run [Module 2A](modul2a.md) and [Module 2B](modul2b.md) first. This notebook uses `data/*.bin`, `tokenizer/bpe_idwiki_4000.json`, and `ckpt/modul2_rope.pt`.
- Packages: `torch` (with CUDA), `numpy`, `pandas`, `regex`, `matplotlib`.
- The KV cache size table reads the Qwen3-4B and Qwen3.5-4B `config.json` from the Hugging Face cache if present; otherwise the notebook uses the official values written into its code.
- Step 1 deliberately pushes the GPU until it runs out of memory. On Windows/WSL2 this can slow the system down for a while.

Author: M Farhan Tandia · Licence CC BY 4.0
