# Attention at inference time

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) Lecture 5 (LLM systems and hardware), plus the papers it cites (listed under [References](#references)). The text is written in our own words, and the illustrations are our own.

[Module 3](../lab/modul3.md) measures what attention costs on a laptop GPU. This page explains why the numbers look the way they do, and which techniques real LLM servers use. Every section comes back to one fact: on a modern GPU, moving data in memory costs more than computing on it.

| Part | Question |
|---|---|
| 1. Roofline | When does the GPU wait for memory, and when for compute? |
| 2. Prefill and decode | Why does the first token appear quickly while the rest come one by one? |
| 3. KV cache | How much memory does it take to avoid recomputing? |
| 4. GQA, MQA, MLA | How is the cache made smaller? |
| 5. FlashAttention | How is attention computed without a T × T table in memory? |
| 6. PagedAttention | How do many requests share memory without waste? |

## 1. Roofline: waiting for memory or waiting for compute

From a GPU spec sheet, three numbers are enough:

| Number | RTX 4050 Laptop (lab) | H100 SXM |
|---|---|---|
| bf16 compute speed | 21.2 TFLOPS (Measured, [Module 0](../lab/modul0.md)) | 989 TFLOPS (Literature, NVIDIA datasheet, without sparsity) |
| Memory capacity | 6 GB | 80 GB |
| Memory bandwidth | 192 GB/s (spec) | 3.35 TB/s (Literature) |

The quantity that links them is *arithmetic intensity*: how many operations are done for each byte read from memory. The GPU only runs at peak speed when the intensity is above the ridge point:

$$\text{ridge point} = \frac{\text{compute speed}}{\text{bandwidth}}$$

For the RTX 4050, 21.2 TFLOPS / 192 GB/s ≈ 110 operations per byte; for the H100, 989 / 3.35 ≈ 295 (Formula). Below that point an operation is *memory-bound*: more compute speed does not help, reading fewer bytes does.

Example: producing 1 token with batch 1. Every bf16 weight (2 bytes) is read from memory and used for 2 operations (one multiply, one add). The intensity is 1 operation per byte. On an H100 that means only ±1/295 ≈ 0.3% of the compute is used (Formula).

<div class="viz" data-viz="roofline"></div>

## 2. Prefill and decode

One request to an LLM goes through two phases with opposite behaviour:

$$T_\text{request} = T_\text{queue} + T_\text{prefill} + (O - 1) \times \text{TPOT}$$

where O is the number of answer tokens. *TTFT* (time to first token) = queue time + prefill; *TPOT* (time per output token) = the gap between tokens while the answer streams.

| | Prefill (reading the prompt) | Decode (writing the answer) |
|---|---|---|
| How it runs | all prompt tokens at once, matrix × matrix | one token per step, matrix × vector |
| Intensity | high: weights are read once and used for thousands of tokens | very low: all weights are read for 1 token |
| Limited by | compute | memory bandwidth |
| Determines | TTFT | TPOT, and the total time when the answer is long |
| How to speed it up | FlashAttention, prefix caching | batching, KV cache + GQA, smaller weights (quantization) |

Batching is the cheapest way to speed up decode: when B requests are decoded together, weights that were already read serve B tokens, so the intensity rises about B times. Move the batch slider in the roofline illustration above to watch the decode point move right.

## 3. KV cache: the price of not recomputing

During decode, a new token needs k and v of every earlier token. Because of the causal mask, k and v of old tokens never change, so they can simply be stored. Without a cache, producing token 1,000 means recomputing k and v for 999 other tokens; with a cache, only the new token is computed.

<div class="viz" data-viz="kvcache"></div>

The price is memory. For one request:

$$\text{KV cache per token} = 2 \times L \times n_{kv} \times d_\text{head} \times \text{bytes}$$

(2 for k and v, L layers, n_kv k/v heads, bytes = 2 for bf16.)

| Model | L | n_kv | d_head | Per token | 32,768 tokens |
|---|---|---|---|---|---|
| lab model (MHA) | 6 | 6 | 64 | 9 KB | 288 MB |
| Llama 3 8B (GQA) | 32 | 8 | 128 | 128 KB | 4 GB |
| Qwen3-4B (GQA) | 36 | 8 | 128 | 144 KB | 4.5 GB |
| an 8B model with MHA | 32 | 32 | 128 | 512 KB | 16 GB |

Every number in this table is Formula. One user with a 32 thousand token context on an MHA version of an 8B model already needs 16 GB, about as much as its bf16 weights. On a server, the KV cache decides how many users can be served at once. In the Module 3 lab, the cache made generation 3 times faster: 96.3 → 293.1 tokens per second (Measured).

## 4. Shrinking the cache: GQA, MQA, MLA

The number of k/v heads (n_kv) is the most direct lever. MHA gives every query head its own k/v pair; GQA groups several query heads onto one k/v; MQA uses one k/v for all heads.

<div class="viz" data-viz="gqa"></div>

Qwen3-4B uses 32 query heads and 8 k/v heads, so its cache is 4 times smaller than the MHA version (Formula). In the Module 3 lab, GQA-2 and MQA reached val loss 2.8961 and 2.8944, on par with MHA at 2.9034 (Measured). The GQA paper reports the same for large models: quality close to MHA at a speed close to MQA (Literature).

MLA (*multi-head latent attention*, DeepSeek-V2) takes another route: instead of k and v per head, it stores one compressed latent vector per token and rebuilds k and v from it when needed. The DeepSeek-V2 paper reports a KV cache 93.3% smaller than DeepSeek 67B (Literature).

## 5. FlashAttention: the T × T table is never written to memory

Standard attention writes the score table S = QKᵀ and the weight table P = softmax(S) to GPU memory (HBM), each T × T per head, and reads them back. Inside the chip there is SRAM, which is much faster but small. FlashAttention uses three ideas:

1. **Tiling**: Q, K and V are cut into blocks that fit in SRAM; scores are computed per block and used right away.
2. **Online softmax**: softmax needs the whole row of scores, yet blocks arrive one at a time. The fix is to keep a running max m, a denominator D and a numerator N. When a new block raises the max, the old values are multiplied by a correction factor \(\alpha = e^{m_\text{old} - m_\text{new}}\).
3. **Recompute**: in the backward pass, P is not stored; only m and D are kept (size T), and P is recomputed block by block.

<div class="viz" data-viz="flash"></div>

Online softmax for scores [2, 5, 1] and values v [10, 20, 30], processed one at a time (Formula):

| Step | Score | m | α | D | N | N / D |
|---|---|---|---|---|---|---|
| 1 | 2 | 2 | – | 1.0000 | 10.0000 | 10.0000 |
| 2 | 5 | 5 | 0.0498 | 1.0498 | 20.4979 | 19.5257 |
| 3 | 1 | 5 | 1.0000 | 1.0681 | 21.0473 | 19.7054 |

Plain softmax gives the weights [0.0466; 0.9362; 0.0171], and those weights times v also give 19.7054. The result is exact, not an approximation. Each score has m subtracted before it is exponentiated, so every exponential is ≤ 1 and cannot overflow.

FlashAttention adds a little compute but removes far more memory traffic. In the FlashAttention paper, for GPT-2 medium attention on an A100, GFLOPs went up from 66.6 to 75.2, but HBM reads and writes fell from 40.3 GB to 4.4 GB and the time fell from 41.7 ms to 7.3 ms (Literature). In the Module 3 lab at T = 2,048, manual attention took 112.44 ms and 3,149 MB, while flash took 6.53 ms and 169 MB (Measured).

Later versions use the GPU more efficiently. FlashAttention-2 splits work across GPU warps better and parallelizes along the token sequence, which makes it ±2 times faster than the first version. FlashAttention-3 uses asynchronous features and FP8 on Hopper GPUs (Literature).

## 6. PagedAttention: the KV cache in small blocks

The length of an answer is only known once it is finished. A naive server reserves contiguous memory up to the maximum length for every request from the start. When the answer turns out short, the rest of the reservation stays locked and no other request can use it. The vLLM paper reports that earlier systems wasted 60–80% of KV cache memory this way (Literature).

PagedAttention borrows *paging* from operating systems. The KV cache is cut into small fixed-size blocks (16 tokens by default in vLLM) that may sit anywhere, and their locations are recorded in a *block table*. A new block is taken only when the last one is full, so each request wastes less than one block. The vLLM paper reports waste under 4% and 2–4 times the throughput of earlier systems (Literature).

<div class="viz" data-viz="paged"></div>

A bonus is *prefix caching*: when many requests share the same system prompt, their block tables can point to the same physical blocks. Memory is saved, and prefill for that part does not have to be repeated.

## Summary

| Problem | Technique | What it saves |
|---|---|---|
| decode waits for memory | batching | weights already read serve many tokens |
| recomputing old tokens | KV cache | compute, paid for with memory |
| the cache is too large | GQA, MQA, MLA | bytes per token |
| a T × T table in HBM | FlashAttention | memory traffic, with identical results |
| memory reserved but empty | PagedAttention | fragmentation, so more requests fit |

## Exercises

??? question "1. A GPU has 100 TFLOPS and 2 TB/s of bandwidth. Where is the ridge point, and is batch-1 decode memory-bound?"
    100 / 2 = 50 operations per byte. Batch-1 decode is only ±1 operation per byte, far below 50, so it is memory-bound.

??? question "2. A model with 32 layers, 8 k/v heads, head_dim 128, bf16. How large is the KV cache for 10 users with an 8,192 token context?"
    Per token 2 × 32 × 8 × 128 × 2 = 131,072 bytes = 128 KB. Per user 128 KB × 8,192 = 1 GB, so 10 users need 10 GB.

??? question "3. Why is FlashAttention faster even though it does more operations?"
    Attention is limited by memory traffic, not compute. FlashAttention does not write the T × T table to HBM, so the bytes moved drop far more than the extra compute adds.

??? question "4. With 16-token blocks, how many slots can one request waste at most in PagedAttention?"
    At most 15 slots: the unused rest of the last, partly filled block.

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
