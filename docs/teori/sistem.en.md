# LLM training and inference systems

!!! info "Source"
    Summarized from [Stanford CME295](https://cme295.stanford.edu/) Lecture 5 (LLM systems and hardware) and the papers listed under [References](#references).

[Module 3](../lab/modul3.md) measures what attention costs on a laptop GPU. This page explains why those numbers look the way they do, how LLM servers handle many users efficiently, and how large models train across many GPUs.

Every systems optimization below traces back to one hardware fact: on a modern GPU, moving data from main memory is much slower than doing the math on it.

## Quick glossary

Here are brief definitions for eight terms used throughout this page:

| Term | Short meaning |
|---|---|
| **GPU & VRAM (HBM)** | The graphics chip where an LLM runs. VRAM (*Video RAM*) or HBM (*High Bandwidth Memory*) is its large main memory. |
| **SRAM** | High-speed memory inside the GPU chip (*Static RAM*), with very small capacity right next to the compute units. |
| **Memory bandwidth** | The capacity for moving data from memory to the GPU's compute units each second. |
| **Prefill & Decode** | Two phases of answering: *prefill* reads the whole prompt at once, then *decode* writes the reply word by word. |
| **KV cache** | Stored vectors from earlier tokens so the GPU does not have to recompute them while writing each new token. |
| **Batching** | Serving several users together on one read of the model weights so the GPU's compute units stay busy. |
| **Speculative decoding** | Using a small model to guess several tokens quickly while the large model checks all guesses at once. |
| **Sharding (ZeRO)** | Splitting a large model's training state across several GPUs so no duplicate copies waste memory. |

Click any section below to jump straight to it:

| Part | Question |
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

Before optimizing an LLM server, we need to know what actually makes a GPU run slowly. The Roofline model separates two hardware ceilings: whether a workload is held back by memory transfer speed (*memory-bound*) or whether the compute units are already running at full load (*compute-bound*).

Modern GPU compute units are extremely fast, yet they sit idle when data arrives too slowly from main memory. Consider generating 1 token for 1 user. The GPU reads 1 `bf16` (*bfloat16*, a 16-bit floating-point format commonly used on AI GPUs) weight of 2 bytes from memory, uses it for 2 operations (1 multiply and 1 add), and moves on.

The ratio of operations to bytes read is called **arithmetic intensity**. In this case it is 2 operations divided by 2 bytes, or 1 operation per byte. Compare 1 against the GPU's **ridge point**, the threshold where compute units finally reach peak speed. On an H100, the ridge point sits at 295 operations per byte, so batch-1 generation uses only about 1/295 ≈ 0.3% of the chip's compute capacity (Formula).

In a *memory-bound* regime like this, faster compute units barely help. Real speedups come from reading fewer bytes from memory.

From a GPU spec sheet, three numbers tell most of the story:

| Number | RTX 4050 Laptop (lab) | H100 SXM |
|---|---|---|
| bf16 compute speed | 21.2 TFLOPS (Measured, [Module 0](../lab/modul0.md)) | 989 TFLOPS (Literature, NVIDIA datasheet, without sparsity) |
| Memory capacity | 6 GB | 80 GB |
| Memory bandwidth | 192 GB/s (spec) | 3.35 TB/s (Literature) |

The ridge point formula for any GPU is:

$$\text{ridge point} = \frac{\text{compute speed}}{\text{bandwidth}}$$

For the RTX 4050, that gives 21.2 TFLOPS / 192 GB/s ≈ 110 operations per byte (Formula). For the H100, it gives 989 / 3.35 ≈ 295 operations per byte (Formula).

<div class="viz" data-viz="roofline"></div>

## 2. Prefill, decode, and latency metrics

That split between *memory-bound* and *compute-bound* work shows up directly when a server handles a prompt. Every request passes through two contrasting phases: **prefill** (reading the whole prompt at once) and **decode** (writing the answer one token at a time).

Consider a 10-word prompt with a 5-word answer. After a brief wait in the queue ($T_\text{queue}$), the server runs prefill by processing all 10 words at once in one large matrix multiplication ($T_\text{prefill}$). Because each loaded weight serves many tokens, prefill tends to be *compute-bound*. Decode works the opposite way: the server generates the 5 answer words one by one, and each 1 word forces the GPU to re-read all model weights from memory, making decode *memory-bound*.

Total request latency follows this equation:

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

The cheapest way to speed up decode is **batching**. When B users are served together, weights already loaded from memory serve B tokens at once, raising arithmetic intensity roughly B times. Drag the batch slider in the roofline widget above to watch the decode dot move right.

Production servers run batching dynamically through two mechanisms:

1. **Continuous batching:** the moment one user finishes, their empty slot is filled by a waiting request on the very next step without waiting for the longest answer in the batch to finish.
2. **Chunked prefill:** when one user sends a very long prompt, the server slices its prefill into small chunks and weaves them between decode steps so other users do not stall.

## 3. KV cache: the price of not recomputing

Decode is already expensive because it reads model weights on every token. Without caching, the cost gets much worse: generating token 5 would require recomputing the key (k) and value (v) vectors of tokens 1, 2, 3, and 4 from scratch.

Because the causal mask guarantees that old tokens never change their k and v values once computed, those vectors can be stored in temporary memory called a **KV cache**. When generating token 5, the model fetches k and v for tokens 1 through 4 from memory, computes k and v only for token 5, and appends them to the cache. On long text the difference is dramatic: generating token 1,000 no longer recomputes 999 earlier tokens, just 1 new token.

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

Every number in this table is Formula. A single user with a 32 thousand token context on an MHA 8B model already needs 16 GB, nearly as large as the model's bf16 weights. That is why the KV cache often sets the hard ceiling on concurrent users. In the Module 3 lab, the cache made generation 3 times faster: from 96.3 to 293.1 tokens per second (Measured).

## 4. Shrinking the cache: GQA, MQA, and MLA

The KV cache avoids recomputation, yet the table above shows how quickly its memory grows at long context lengths. To reduce the bytes stored per token without giving up language quality, modern architectures change how query heads share k and v pairs.

For a model with 32 query heads, four main designs exist:

1. **MHA (*multi-head attention*):** each 1 query head has its own 1 k and v pair (32 pairs total). It is the most expressive, yet uses the largest cache.
2. **GQA (*grouped-query attention*):** several query heads share one k and v pair. In Qwen3-4B, 32 query heads share 8 groups (only 8 k and v pairs), cutting cache size 4 times (Formula).
3. **MQA (*multi-query attention*):** all 32 query heads share just 1 k and v pair. The cache is tiny, with a slightly higher risk of quality drop.
4. **MLA (*multi-head latent attention*):** used by DeepSeek-V2. Instead of storing k and v per head, MLA compresses both into 1 small vector per token and rebuilds k and v on demand.

<div class="viz" data-viz="gqa"></div>

In the Module 3 lab, GQA-2 and MQA reached val loss 2.8961 and 2.8944, on par with MHA at 2.9034 (Measured). The GQA paper reports the same pattern at large scale: quality stays close to MHA while speed approaches MQA (Literature). For MLA, the DeepSeek-V2 paper reports a 93.3% smaller KV cache than DeepSeek 67B (Literature).

## 5. FlashAttention: the T × T table is never written to memory

GQA and MLA shrink cache memory during decode, yet another memory bottleneck sits inside attention itself during long prompt prefill or training. Standard attention computes a T × T score table S = QKᵀ per head, writes it to main GPU memory (HBM), reads it back for softmax, and writes the weight table P = softmax(S) back to HBM.

**FlashAttention** removes this memory traffic while producing a 100% identical result to standard attention. It relies on **SRAM** inside the GPU chip, which is small but much faster than HBM:

1. **Tiling (working in blocks):** Q, K, and V are cut into small blocks that fit inside SRAM.
2. **Online softmax:** score blocks are processed one by one inside SRAM without waiting for the whole row. The algorithm keeps a running max m, denominator D, and numerator N. When a new block raises the max, earlier values are scaled by \(\alpha = e^{m_\text{old} - m_\text{new}}\).
3. **Write only the final output:** once all blocks finish, the final output is written directly to HBM. The T × T table never touches HBM.
4. **Recompute in backward:** during training (backward pass), P is not stored. The model saves only m and D of size T, then recomputes P block by block in SRAM.

<div class="viz" data-viz="flash"></div>

Here is online softmax on scores [2, 5, 1] and values v [10, 20, 30] arriving one by one (Formula):

| Step | Score | m | α | D | N | N / D |
|---|---|---|---|---|---|---|
| 1 | 2 | 2 | – | 1.0000 | 10.0000 | 10.0000 |
| 2 | 5 | 5 | 0.0498 | 1.0498 | 20.4979 | 19.5257 |
| 3 | 1 | 5 | 1.0000 | 1.0681 | 21.0473 | 19.7054 |

Plain softmax gives weights [0.0466; 0.9362; 0.0171], and multiplying them by v also gives 19.7054. The result is exact, not an approximation. Subtracting m before exponentiating keeps every exponential ≤ 1, preventing overflow.

FlashAttention adds a little extra math, yet cuts memory traffic far more. In the FlashAttention paper for GPT-2 medium on an A100, compute rose from 66.6 to 75.2 GFLOPs, while HBM traffic dropped from 40.3 GB to 4.4 GB and runtime fell from 41.7 ms to 7.3 ms (Literature). In the Module 3 lab at T = 2,048, manual attention took 112.44 ms and 3,149 MB, whereas FlashAttention took just 6.53 ms and 169 MB (Measured).

Later versions use GPU hardware even better. FlashAttention-2 balances work across GPU units and parallelizes along the sequence, running about 2 times faster than the first version. FlashAttention-3 adds async features and FP8 on Hopper GPUs, while FlashAttention-4 is tuned for Blackwell (Literature).

## 6. PagedAttention: the KV cache in small blocks

FlashAttention cleans up memory inside a single attention operation, yet at the serving layer, KV cache memory across users is still heavily wasted when allocated rigidly. When a request arrives, the server does not know how long the answer will be. Older systems reserved one contiguous block up to the maximum token limit; when the answer turned out short, the unused space stayed locked away from other requests. The vLLM paper found that earlier systems wasted 60–80% of KV cache memory this way (Literature).

**PagedAttention** (used in vLLM) fixes this fragmentation by borrowing *paging* from operating systems:

1. **Split memory into fixed blocks:** KV cache space is divided into small blocks (vLLM default: 16 tokens per block) that can sit anywhere in memory.
2. **Allocate on demand:** when a request starts, the server allocates only 1 block. When token 17 arrives, it allocates 1 more block in any free spot.
3. **Track via a block table:** the physical addresses of all blocks for that request are listed in a tiny **block table**.

Under this layout, each request wastes less than one block. The vLLM paper reports waste under 4% and 2–4 times higher throughput (Literature).

<div class="viz" data-viz="paged"></div>

A useful side effect of block-level storage is **prefix caching**. When many users share the same system prompt, their block tables point to the same physical blocks. Memory is saved, and that prefix does not need to be prefilled again.

## 7. Speculative decoding: draft fast, verify in parallel

PagedAttention packs more users into server memory, yet decode still emits only 1 token per step. At small batch sizes, the GPU remains *memory-bound* and mostly idle. Checking 5 tokens at once in 1 forward pass of a large model takes nearly the same time as generating 1 token, because the model weights are still read from HBM only once.

**Speculative decoding** puts that idle compute to work by pairing two models: a small model guesses several tokens sequentially, and the large model verifies all guesses in one parallel pass. Its acceptance rule guarantees the output distribution stays 100% identical (*lossless*) to running the large model alone:

1. **Drafting (fast guessing):** a small, fast model (Draft $D$, say 0.5B) guesses the next $K$ tokens one by one (say $K = 4$ or $5$).
2. **Parallel verification:** the large model (Target $T$, say 32B) checks all $K$ guesses in 1 forward pass, producing distributions $T_1, \dots, T_{K+1}$.
3. **Modified rejection sampling:** guesses are checked left to right (Literature, Leviathan et al. 2023; Chen et al. 2023):
   - If $T_i(x) \ge D_i(x)$, accept token $x$ right away (acceptance probability = 1).
   - If $T_i(x) < D_i(x)$, accept token $x$ with probability $T_i(x) / D_i(x)$.
   - If rejected, discard $x$ and all later guesses. Draw 1 replacement token from the normalized positive difference $[T_i - D_i]_+$: $\max(0, T_i(v) - D_i(v)) / Z$.

To see why the distribution stays exact, take a 2-word vocabulary, `bear` and `cat`, with $D = (0.80;\; 0.20)$ and $T = (0.50;\; 0.50)$ (Formula):

- **Chance of emitting `bear`:** Draft picks `bear` with probability 0.80. Because $T(0.50) < D(0.80)$, it passes with probability $0.50 / 0.80 = 0.625$, giving acceptance probability $0.80 \times 0.625 = 0.50$. On rejection (probability $0.80 \times 0.375 = 0.30$), $[T - D]_+$ for `bear` is $\max(0,\; 0.50 - 0.80) = 0$. Total $P(\text{bear}) = 0.50 = T(\text{bear})$.
- **Chance of emitting `cat`:** Draft picks `cat` (0.20) and it always passes because $T(0.50) \ge D(0.20)$. Whenever `bear` is rejected (0.30), the replacement distribution $[T - D]_+ = (0;\; 0.30)$ normalizes to $(0;\; 1.0)$, so the replacement is guaranteed to be `cat`. Total $P(\text{cat}) = 0.20 + 0.30 = 0.50 = T(\text{cat})$.

In practice, speculative decoding speeds up decode 2–3 times without losing any quality (Literature). Gains are largest at small to medium batch sizes and on predictable text like code or summaries. At very large batches where the GPU is already *compute-bound*, verifying $K$ draft tokens can add overhead instead.

<div class="viz" data-viz="speculative"></div>

## 8. Distributed training: ZeRO and 5D parallelism

Everything so far addressed inference on a server. Training brings a different memory constraint: once a large model's weights, gradients, and optimizer states no longer fit on 1 GPU, the workload has to be split across multiple GPUs.

The simplest approach is **Data Parallelism (DP)**: every GPU keeps a full copy of the model, runs a slice of the batch, and syncs gradients with **All-Reduce** (gathering and averaging gradients across all GPUs, then sending the same result back to every GPU). Its downside is memory duplication across every GPU.

**ZeRO** (*Zero Redundancy Optimizer* in DeepSpeed, or **FSDP** / *Fully Sharded Data Parallel* in PyTorch) removes that duplication (Literature, Rajbhandari et al. 2020). In mixed-precision BF16 training with AdamW, every 1 parameter needs **16 bytes** before **activations** (intermediate layer outputs saved to compute gradients): 2 bytes BF16 weights, 2 bytes BF16 gradients, and 12 bytes FP32 optimizer states (4 bytes master weight + 4 bytes momentum + 4 bytes variance).

ZeRO shards those 16 bytes across $N$ GPUs in stages:

1. **Plain DP:** every GPU holds all 16 bytes per parameter.
2. **ZeRO-1:** optimizer states (12 bytes) are split across $N$ GPUs; each GPU still keeps full weights and gradients.
3. **ZeRO-2:** optimizer states and gradients (14 bytes) are split across $N$ GPUs; each GPU keeps only a full copy of weights.
4. **ZeRO-3 (FSDP):** all 16 bytes (optimizer, gradients, and weights) are split evenly across $N$ GPUs, gathering weight shards on the fly for each layer.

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
