---
icon: lucide/server
---

# LLM training and inference systems

!!! info "Source"
    Summarized from [Stanford CME295](https://cme295.stanford.edu/) Lecture 5 (LLM systems and hardware) and the papers listed under [References](#references).

[Module 3](../lab/modul3.md) measures what attention costs on a laptop GPU. This page explains why those numbers look the way they do. We also cover how LLM servers handle many users at once, and how large models train across many GPUs.

Every section comes back to one simple fact. On a modern GPU, moving data from memory is much slower than doing the math on it.

## Quick glossary

New to GPU hardware and LLM systems? Here are plain-English meanings for eight terms used on this page:

| Term | Plain meaning for beginners |
|---|---|
| **GPU & VRAM (HBM)** | The graphics chip where an LLM runs. VRAM (*Video RAM*) or HBM (*High Bandwidth Memory*) is its large main memory. |
| **SRAM** | High-speed memory inside the GPU chip (*Static RAM*), with very small capacity right next to the compute units. |
| **Memory bandwidth** | How wide the road is for moving data from memory to the GPU's math units each second. |
| **Prefill & Decode** | Two phases of answering: *prefill* reads the whole prompt at once, then *decode* writes the reply word by word. |
| **KV cache** | Saved notes from earlier words so the GPU does not have to redo old math while writing each new word. |
| **Batching** | Serving several users together on one read of the model weights so the GPU stays busy. |
| **Speculative decoding** | A trick where a tiny model guesses fast and the big model checks several guesses at once. |
| **Sharding (ZeRO)** | Splitting a big model's training data across several GPUs so no duplicate copies waste memory. |

Select any section below to jump directly to its explanation:

| Section | Question answered |
|---|---|
| [1. Roofline](#1-roofline-waiting-for-memory-or-busy-computing) | When does the GPU wait for memory, and when is it busy computing? |
| [2. Prefill and decode](#2-prefill-decode-and-latency-metrics) | Why does the first token appear quickly, then the rest arrive one by one? |
| [3. KV cache](#3-kv-cache-the-price-of-not-recomputing) | How much memory does it take to stop recomputing old tokens? |
| [4. GQA, MQA, MLA](#4-shrinking-the-cache-gqa-mqa-and-mla) | How do we shrink the cache size? |
| [5. FlashAttention](#5-flashattention-the-t-t-table-is-never-written-to-memory) | How is attention computed without writing a T × T table to memory? |
| [6. PagedAttention](#6-pagedattention-the-kv-cache-in-small-blocks) | How do many requests share memory without wasting space? |
| [7. Speculative decoding](#7-speculative-decoding-draft-fast-verify-in-parallel) | How is decode sped up 2–3 times without changing the final output? |
| [8. Distributed training](#8-distributed-training-zero-and-5d-parallelism) | How is a model too large for 1 GPU trained using ZeRO and 5D parallelism? |

## 1. Roofline: waiting for memory or busy computing

A GPU can compute at very high speed. Still, its compute units sit idle when data arrives too slowly from main memory.

From a GPU spec sheet, three numbers tell most of the story:

| Number | RTX 4050 Laptop (lab) | H100 SXM |
|---|---|---|
| bf16 compute speed | 21.2 TFLOPS (Measured, [Module 0](../lab/modul0.md)) | 989 TFLOPS (Literature, NVIDIA datasheet, without sparsity) |
| Memory capacity | 6 GB | 80 GB |
| Memory bandwidth | 192 GB/s (spec) | 3.35 TB/s (Literature) |

To tell whether a GPU is waiting for memory or busy computing, we use **arithmetic intensity**. This is how many math operations happen for every 1 byte read from memory.

A GPU only reaches peak speed when this value sits above the **ridge point**:

$$\text{ridge point} = \frac{\text{compute speed}}{\text{bandwidth}}$$

For the RTX 4050, that gives 21.2 TFLOPS / 192 GB/s ≈ 110 operations per byte (Formula). For the H100, it gives 989 / 3.35 ≈ 295 operations per byte (Formula).

When a task falls below the ridge point, it is **memory-bound**. The GPU spends most of its time waiting for bytes to arrive. Making the compute engine faster will not help; reading fewer bytes will.

Take a concrete example: generating 1 token at batch 1. Each bf16 weight takes 2 bytes. That weight is read from memory and used for only 2 operations (1 multiply and 1 add).

So the intensity is just 1 operation per byte. On an H100, the GPU uses only about 1/295 ≈ 0.3% of its compute capacity (Formula). The rest is spent waiting on memory.

<div class="viz" data-viz="roofline"></div>

## 2. Prefill, decode, and latency metrics

When a prompt is sent to an LLM, the server runs two phases with opposite traits. The first phase is **prefill** (reading the whole prompt at once). The second phase is **decode** (writing the answer one token at a time).

The total wait time for one request follows this equation:

$$T_\text{request} = T_\text{queue} + T_\text{prefill} + (O - 1) \times \text{TPOT}$$

Here O is the number of tokens in the answer. Production servers track three latency numbers:

- **TTFT** (*time to first token*): queue time plus prefill time ($T_\text{queue} + T_\text{prefill}$). This decides how quickly the first word appears on screen.
- **TPOT** (*time per output token*): the pause between tokens as the answer streams out.
- **TTLT** (*time to last token*): the total wait until the whole answer finishes ($T_\text{request}$).

| | Prefill (reading the prompt) | Decode (writing the answer) |
|---|---|---|
| How it runs | all prompt tokens at once, matrix × matrix | one token per step, matrix × vector |
| Intensity | high: weights are read once for thousands of tokens | very low: all weights are read for 1 token |
| Limited by | compute speed | memory bandwidth |
| Determines | TTFT | TPOT, plus TTLT when the answer is long |
| How to speed it up | FlashAttention, prefix caching, chunked prefill | continuous batching, KV cache + GQA, weight quantization, speculative decoding |

The cheapest way to speed up decode is **batching**. When B users are served together, weights already loaded from memory serve B tokens at once. Arithmetic intensity rises roughly B times. Drag the batch slider in the roofline widget above to watch the decode dot move right.

Production servers do not wait for every answer in a batch to finish together. Instead, they use **continuous batching**. The moment one user finishes, their empty slot is filled by a waiting request on the very next step.

What if one user sends a huge prompt? Its prefill could stall decode for everyone else. To avoid that, servers use **chunked prefill**: they slice the long prompt into small pieces and weave them between decode steps.

## 3. KV cache: the price of not recomputing

During decode, each new token needs the k and v vectors of all earlier tokens. Because of the causal mask, old tokens never change their k and v values. So we can simply save them.

Without saving them, generating token 1,000 means recomputing k and v for 999 earlier tokens. With a **KV cache**, the model computes k and v for only 1 new token.

<div class="viz" data-viz="kvcache"></div>

This compute savings is paid for with memory. For one request, the KV cache size per token is:

$$\text{KV cache per token} = 2 \times L \times n_{kv} \times d_\text{head} \times \text{bytes}$$

The factor 2 covers both k and v. Here L is the number of layers, $n_{kv}$ is the number of k/v heads, and bytes is 2 for bf16.

| Model | L | n_kv | d_head | Per token | 32,768 tokens |
|---|---|---|---|---|---|
| lab model (MHA) | 6 | 6 | 64 | 9 KB | 288 MB |
| Llama 3 8B (GQA) | 32 | 8 | 128 | 128 KB | 4 GB |
| Qwen3-4B (GQA) | 36 | 8 | 128 | 144 KB | 4.5 GB |
| an 8B model with MHA | 32 | 32 | 128 | 512 KB | 16 GB |

Every number in this table is Formula. Look at the last row: one user with a 32 thousand token context on an MHA 8B model needs 16 GB. That is nearly as large as the model weights themselves in bf16.

That is why the KV cache often decides how many users a server can handle at once. In the Module 3 lab, the cache made generation 3 times faster: from 96.3 to 293.1 tokens per second (Measured).

## 4. Shrinking the cache: GQA, MQA, and MLA

The simplest lever to shrink the KV cache is reducing the number of k/v heads ($n_{kv}$). Three main designs exist:

- **MHA** (*multi-head attention*): each query head has its own k and v pair.
- **GQA** (*grouped-query attention*): several query heads share one k and v pair.
- **MQA** (*multi-query attention*): all query heads share a single k and v pair.

<div class="viz" data-viz="gqa"></div>

For example, Qwen3-4B uses 32 query heads and 8 k/v heads. As a result, its cache is 4 times smaller than an MHA version (Formula).

In the Module 3 lab, GQA-2 and MQA reached val loss 2.8961 and 2.8944. That matches MHA at 2.9034 (Measured). The GQA paper reports the same pattern at large scale: quality stays close to MHA while speed approaches MQA (Literature).

DeepSeek-V2 uses another idea called **MLA** (*multi-head latent attention*). Instead of storing k and v per head, it compresses both into one small vector per token. When needed, k and v are rebuilt from that vector. The DeepSeek-V2 paper reports a 93.3% smaller KV cache than DeepSeek 67B (Literature).

## 5. FlashAttention: the T × T table is never written to memory

Standard attention wastes a lot of memory traffic. It computes a score table S = QKᵀ of size T × T per head and writes it to main GPU memory (HBM). Next, it reads that table back to compute weights P = softmax(S) and writes it to HBM again.

Inside the GPU chip sits a tiny, much faster memory called **SRAM**. **FlashAttention** uses SRAM through three tricks:

1. **Tiling (working in blocks):** Q, K, and V are split into small blocks that fit inside SRAM. Scores are computed per block and used right away.
2. **Online softmax:** plain softmax needs the whole row at once, yet blocks arrive one by one. The fix is keeping a running max m, denominator D, and numerator N. When a new block raises the max, earlier values are scaled by \(\alpha = e^{m_\text{old} - m_\text{new}}\).
3. **Recompute (redo in backward):** the table P is never stored in memory. The model saves only m and D of size T, then recomputes P block by block during the backward pass.

<div class="viz" data-viz="flash"></div>

Here is online softmax on scores [2, 5, 1] and values v [10, 20, 30] arriving one by one (Formula):

| Step | Score | m | α | D | N | N / D |
|---|---|---|---|---|---|---|
| 1 | 2 | 2 | – | 1.0000 | 10.0000 | 10.0000 |
| 2 | 5 | 5 | 0.0498 | 1.0498 | 20.4979 | 19.5257 |
| 3 | 1 | 5 | 1.0000 | 1.0681 | 21.0473 | 19.7054 |

Plain softmax gives weights [0.0466; 0.9362; 0.0171]. Multiplying those weights by v also gives 19.7054. So FlashAttention is exact, not an approximation. Subtracting m before exponentiating keeps every exponential ≤ 1, preventing overflow.

FlashAttention adds a little extra math, yet cuts memory traffic far more. In the FlashAttention paper for GPT-2 medium on an A100, compute rose from 66.6 to 75.2 GFLOPs. However, HBM traffic plunged from 40.3 GB to 4.4 GB, and runtime dropped from 41.7 ms to 7.3 ms (Literature).

In the Module 3 lab at T = 2,048, manual attention took 112.44 ms and 3,149 MB. With FlashAttention, runtime fell to 6.53 ms and memory to just 169 MB (Measured).

Later versions use GPU hardware even better. FlashAttention-2 balances work across GPU units and parallelizes along the sequence, running about 2 times faster than the first version. FlashAttention-3 adds async features and FP8 on Hopper GPUs, while FlashAttention-4 is tuned for Blackwell (Literature).

## 6. PagedAttention: the KV cache in small blocks

When a new request arrives, the server does not know how long the answer will be. Older servers played it safe: they reserved one contiguous chunk of memory up to the maximum token limit.

When the answer turned out short, the leftover space stayed locked away from other users. The vLLM paper found that earlier systems wasted 60–80% of KV cache memory this way (Literature).

**PagedAttention** borrows *paging* from operating systems. The KV cache is split into fixed-size small blocks (16 tokens by default in vLLM). Those blocks can live anywhere in memory, tracked by a **block table**.

The server allocates a new block only when the last one fills up. As a result, each request wastes less than one block. The vLLM paper reports waste under 4% and 2–4 times higher throughput (Literature).

<div class="viz" data-viz="paged"></div>

This design unlocks **prefix caching**. When many users share the same system prompt, their block tables point to the same physical blocks. Memory is saved, and that prefix does not need to be prefilled again.

## 7. Speculative decoding: draft fast, verify in parallel

During small-batch decode, the GPU sits mostly idle because it is *memory-bound*. Checking 5 tokens at once in 1 forward pass of a large model takes almost the same time as generating 1 token. The reason is the same: the model weights are still read from HBM only once.

**Speculative decoding** puts that idle compute to work by pairing two models:

1. **Drafting (fast guessing):** a small, fast model (Draft $D$, say 0.5B) guesses the next $K$ tokens one by one (say $K = 4$ or $5$).
2. **Parallel verification:** the large model (Target $T$, say 32B) checks all $K$ guesses in 1 forward pass. This produces the distributions $T_1, \dots, T_{K+1}$.
3. **Modified rejection sampling:** guesses are checked left to right with a special rule. This rule guarantees the output distribution is **100% identical (lossless)** to sampling directly from Target $T$ (Literature, Leviathan et al. 2023; Chen et al. 2023):
   - If $T_i(x) \ge D_i(x)$, accept token $x$ right away (acceptance probability = 1).
   - If $T_i(x) < D_i(x)$, accept token $x$ with probability $T_i(x) / D_i(x)$.
   - If rejected, discard $x$ and all later guesses. Draw 1 replacement token from the normalized positive difference $[T_i - D_i]_+$: $\max(0, T_i(v) - D_i(v)) / Z$.

A small worked example shows how this works. Suppose the vocabulary has only 2 words: `bear` and `cat`. Draft assigns $D = (0.80;\; 0.20)$ and Target assigns $T = (0.50;\; 0.50)$ (Formula):

- **Chance of emitting `bear`:** Draft picks `bear` with probability 0.80. Because $T(0.50) < D(0.80)$, it passes with probability $0.50 / 0.80 = 0.625$. Acceptance probability becomes $0.80 \times 0.625 = 0.50$. On rejection (probability $0.80 \times 0.375 = 0.30$), $[T - D]_+$ for `bear` is $\max(0,\; 0.50 - 0.80) = 0$. So total $P(\text{bear}) = 0.50$, matching $T(\text{bear})$ exactly.
- **Chance of emitting `cat`:** Draft picks `cat` (0.20) and it always passes because $T(0.50) \ge D(0.20)$. Whenever `bear` is rejected (0.30), the replacement distribution $[T - D]_+ = (0;\; 0.30)$ normalizes to $(0;\; 1.0)$, so the replacement is guaranteed to be `cat`. Total $P(\text{cat}) = 0.20 + 0.30 = 0.50$, matching $T(\text{cat})$ exactly.

Speculative decoding speeds up decode 2–3 times without losing any quality (Literature). It helps most at small to medium batch sizes and on predictable text like code or summaries. At very large batches where the GPU is already busy computing, verifying $K$ draft tokens can actually add overhead.

<div class="viz" data-viz="speculative"></div>

## 8. Distributed training: ZeRO and 5D parallelism

When a model and its batch no longer fit on 1 GPU, training must be split across $N$ GPUs. The simplest method is **Data Parallelism (DP)**. Every GPU holds a full copy of the model, runs a slice of the batch, and syncs gradients with All-Reduce.

The flaw of plain DP is memory waste: the entire model state is duplicated on every GPU.

**ZeRO** (*Zero Redundancy Optimizer* in DeepSpeed, or **FSDP** / *Fully Sharded Data Parallel* in PyTorch) removes that duplication (Literature, Rajbhandari et al. 2020). Instead of copying everything, ZeRO splits (*shards*) training states across $N$ GPUs in stages.

Here is the memory breakdown. In mixed-precision BF16 training with AdamW, every 1 parameter needs **16 bytes** before activations. That breaks down to 2 bytes for BF16 weights, 2 bytes for BF16 gradients, and 12 bytes for FP32 optimizer states (4 bytes master weight + 4 bytes momentum + 4 bytes variance).

Here is the memory per GPU for a **7B-parameter** model (112 GB total) across **8 GPUs** (Formula):

| Method | Sharded across GPUs | Bytes per param per GPU | Memory per GPU (7B, 8 GPUs) |
|---|---|---|---|
| Plain DP | none (everything duplicated) | 16.00 B | 112.0 GB |
| ZeRO-1 | optimizer states (12 B) | $2 + 2 + 12/8 = 5.50$ B | 38.5 GB |
| ZeRO-2 | optimizer states + gradients (14 B) | $2 + 14/8 = 3.75$ B | 26.25 GB |
| ZeRO-3 (FSDP) | optimizer + gradients + weights (16 B) | $16/8 = 2.00$ B | 14.0 GB |

If a single layer or a very long sequence still exceeds 1 GPU, we add four ways to split the model itself. Together with DP/ZeRO, all five are called **5D parallelism**:

| Dimension | Split across GPUs | Communication & requirement | Practical notes |
|---|---|---|---|
| **Tensor Parallelism (TP)** | weight matrices inside 1 layer (Megatron-LM) | All-Reduce 2 times per layer; needs ultra-fast links (NVLink) | usually kept to TP ≤ 8 inside 1 server |
| **Pipeline Parallelism (PP)** | consecutive groups of layers across GPUs | sends activations between stages (lightweight) | causes a *pipeline bubble* (idle GPUs at batch start/end); fits across servers |
| **Context Parallelism (CP)** | token sequence length $T$ (such as Ring Attention) | passes K, V blocks in a ring across GPUs | used for extreme long-context training (64K–1M tokens) |
| **Expert Parallelism (EP)** | each FFN expert sits on a different GPU (MoE) | All-to-All token routing | required for large MoE models; sensitive to uneven load |

!!! warning "Common pitfalls"
    Do not turn on every kind of parallelism at once. Running TP without fast GPU links is often slower than 1 GPU because time is lost waiting on syncs. Use as little parallelism as possible as long as the model and batch fit in VRAM.

## Summary

| Problem | Technique | What it saves |
|---|---|---|
| decode waits for memory | continuous batching | weights already read serve many tokens |
| recomputing old tokens | KV cache | compute, paid for with memory |
| the cache is too large | GQA, MQA, MLA | bytes per token |
| a T × T table in HBM | FlashAttention | memory traffic, with exact results |
| memory reserved but empty | PagedAttention | fragmentation, so more requests fit |
| decoding 1 token per step | Speculative decoding | 2–3 times faster TPOT, 100% identical to Target |
| model does not fit on 1 GPU | ZeRO 1/2/3 & TP/PP/CP/EP | memory per GPU near 1/N with controlled sync cost |

## Exercises

??? question "1. A GPU has 100 TFLOPS and 2 TB/s of bandwidth. Where is the ridge point, and is batch-1 decode memory-bound?"
    100 / 2 = 50 operations per byte. Batch-1 decode is only about 1 operation per byte, far below 50, so it is memory-bound.

??? question "2. A model with 32 layers, 8 k/v heads, head_dim 128, bf16. How large is the KV cache for 10 users with an 8,192 token context?"
    Per token: 2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB. Per user: 128 KB × 8,192 = 1 GB. So 10 users need 10 GB.

??? question "3. Why is FlashAttention faster even though it does more operations?"
    Attention is limited by memory traffic, not compute. FlashAttention never writes the T × T table to HBM, so bytes moved drop far more than the extra math adds.

??? question "4. With 16-token blocks, how many slots can one request waste at most in PagedAttention?"
    At most 15 slots: the unused space left in the last, partly filled block.

??? question "5. In speculative decoding, Draft gives probability 0.80 and Target gives 0.40 to token x. What is the probability x is accepted, and where is the replacement drawn from if rejected?"
    Accepted with probability 0.40 / 0.80 = 0.50 (50%). If rejected, the replacement is drawn from the normalized [T − D]_+ distribution.

??? question "6. A 7B model (16 bytes/param in mixed-precision AdamW training) trains on 4 GPUs with ZeRO-2. How much weight + gradient + optimizer memory does each GPU hold?"
    Weights stay at 2 B/param, while gradients + optimizer (14 B) split 4 ways = 3.5 B/param. Total is 5.5 B/param × 7B = 38.5 GB per GPU (excluding activations).

## References

- Stanford CME295, [course site](https://cme295.stanford.edu/), Lecture 5.
- Williams et al. (2009). [Roofline: An Insightful Visual Performance Model for Multicore Architectures](https://doi.org/10.1145/1498765.1498785). Communications of the ACM.
- Pope et al. (2022). [Efficiently Scaling Transformer Inference](https://arxiv.org/abs/2211.05102).
- Milakov and Gimelshein (2018). [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867).
- Dao et al. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135).
- Dao (2023). [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691).
- Shah et al. (2024). [FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision](https://arxiv.org/abs/2407.08608).
- Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150).
- Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245).
- DeepSeek-AI (2024). [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434).
- Kwon et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180).
- Leviathan et al. (2023). [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192).
- Chen et al. (2023). [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318).
- Rajbhandari et al. (2020). [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054).
- Shoeybi et al. (2019). [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053).
