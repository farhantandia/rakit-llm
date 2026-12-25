# Diffusion LLMs

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) Lecture 8 (Diffusion LLMs), plus the papers it cites (listed under [References](#references)). The text is written in our own words, and the diagrams are our own.

Across [Module 0](../lab/modul0.md) through [Module 7](../lab/modul7.md), we build **autoregressive (AR)** language models from scratch: a 4,000-token BPE tokenizer, RoPE, GQA, QK-norm, RMSNorm, SwiGLU, up to a 10.98 million parameter modern recipe (`ckpt/modul7_modern.pt`). Every one of those models follows the same rule: predict text 1 token at a time from left to right.

This page introduces a different approach covered in Stanford CME295 Lecture 8: **Diffusion Large Language Models (Diffusion LLMs)**. Instead of typing word by word like a typewriter, a diffusion model starts from a draft filled with `[MASK]` blanks and fills in many positions at once over several refinement rounds.

!!! note "Companion Mini-Lab"
    This page focuses on the theory and worked calculations. The full hands-on lab (training a Masked Diffusion LM on the same IDWiki BPE 4k dataset as Module 7, then comparing ELBO BPB, parallel generation speed, and infilling against AR Modern GPT) is available in [Module 9 · Diffusion LLMs](../lab/modul9.md).

| Part | Question |
|---|---|
| 1. Autoregressive (AR) limits | Why does generating 1 token per step hit memory and direction bottlenecks? |
| 2. Continuous vs discrete diffusion | Why does Gaussian noise fit images while text uses `[MASK]`? |
| 3. Masked Diffusion LMs | How do forward masking, bidirectional attention, and modern models work? |
| 4. ELBO objective and 1/t weighting | Why does the diffusion loss simplify to $1/t$-weighted cross-entropy? |
| 5. Training vs BERT MLM | Why can Masked Diffusion generate text from scratch while BERT cannot? |
| 6. Inference, remasking, & Block Diffusion | How do we pick which tokens to unmask and combine diffusion with KV caching? |

## 1. Limits of the autoregressive (AR) paradigm

A GPT model factorizes the probability of a sentence $x = (x_1, x_2, \dots, x_T)$ left to right:

$$p_\theta(x_1, \dots, x_T) = \prod_{i=1}^{T} p_\theta(x_i \mid x_1, \dots, x_{i-1})$$

That factorization is clean and very stable to train. Behind its success, however, sit four structural limits:

1. **Sequential $O(T)$ bottleneck:** generating 256 tokens requires 256 sequential forward passes. Token 100 cannot even start computing until token 99 has been chosen.
2. **Memory-bound decode and KV cache:** when serving 1 user (`batch_size=1`), each step processes only 1 new token, yet the GPU must still read every model weight and the entire KV cache from VRAM. Compute units sit idle waiting on memory traffic. In Module 7, AR Modern GPT reaches only 254.4 `tok/s` at `batch=1` with KV cache, far below 3,665 `tok/s` at `batch=16` (Measured).
3. **Left-to-right rigidity:** once an early token is emitted, an AR model cannot go back to revise it. It is also awkward at *infilling* (filling a gap in the middle of a sentence) because the causal mask forbids attention from reading text to the right.
4. **Reversal curse:** because information only flows one way, an AR model that memorizes "A is B" often fails the reversed question "B is A" (Literature).

### Worked example: forward pass count for 256 tokens

Suppose we want to generate $T = 256$ tokens (Formula):

| Method | Forward passes | Average tokens unmasked per step |
|---|---:|---:|
| AR GPT (Module 7) | 256 | 1 |
| Masked Diffusion ($S = 64$ steps) | 64 | 4 |
| Masked Diffusion ($S = 32$ steps) | 32 | 8 |
| Masked Diffusion ($S = 16$ steps) | 16 | 16 |

At $S = 32$ steps, the number of forward passes drops 8× compared to AR. Keep in mind that each global diffusion forward pass processes the full sequence length in parallel without a KV cache, so real-world speedup still depends on context length, batch size, and GPU compute capacity.

!!! warning "Common pitfall"
    Many beginners think a **KV cache** makes an AR model generate tokens in parallel. It does not. A KV cache only stops the GPU from recomputing $K$ and $V$ vectors for past tokens. The AR model still has to finish 1 token before it can start computing the next.

## 2. Continuous vs discrete diffusion for text

In image generation (such as DDPM or Stable Diffusion), diffusion operates in continuous space. Pixel intensities are continuous numbers, so adding a bit of Gaussian noise produces a slightly blurry image, and step by step turns it into pure random noise. A neural network then learns to reverse the process.

Continuous diffusion fits text poorly for three reasons:

1. **Tokens are discrete:** tokens in our BPE vocabulary are integer IDs from `0` to `4,000`. IDs `120` and `121` do not share smooth semantic proximity the way pixel intensities `120` and `121` do.
2. **Rounding errors:** if Gaussian noise is added to continuous embedding vectors, generation still has to project a slightly off vector back to the nearest vocabulary token at the end. A tiny shift in vector space can jump to a completely unrelated word.
3. **Language does not blur uniformly:** an undecided word is modeled much more naturally as a blank slot than as a fuzzy blend of many words.

The solution is **Discrete Diffusion**, especially its most effective modern variant: **Absorbing-State Diffusion** or **Masked Diffusion**. Here, "adding noise" means randomly replacing a fraction of tokens with 1 special `[MASK]` token. `[MASK]` is an *absorbing state* because in the forward process, once a token turns into `[MASK]`, it stays `[MASK]` until the end.

| Aspect | Continuous diffusion (images) | Masked Diffusion (text) |
|---|---|---|
| Data space | Continuous ($\mathbb{R}^d$) | Discrete (vocabulary of size $V + 1$) |
| Noise form | Gaussian noise $\mathcal{N}(0, I)$ | Replacing tokens with `[MASK]` |
| Terminal state ($t = 1$) | Pure random noise | Every position holds `[MASK]` |
| Network task | Predict noise $\epsilon_\theta$ or $x_0$ | Predict original token distribution $p_\theta(x_0 \mid x_t)$ |

!!! warning "Common pitfall"
    Do not confuse discrete diffusion with embedding noise. In modern Masked Diffusion (MDLM, LLaDA), there is no Gaussian noise at all. All corruption happens purely at the token-ID level using `[MASK]`.

## 3. Masked Diffusion Language Models

Masked Diffusion models language through two opposing processes governed by a continuous time variable $t \in [0, 1]$:

```mermaid
flowchart LR
    X0["Clean text (t = 0)\nJakarta adalah ibu kota Indonesia"] -->|"Forward process q(x_t | x_0)\nmask each token with prob t"| XT["Partially masked (t = 0.5)\nJakarta [MASK] ibu [MASK] Indonesia"]
    XT -->|"Continue to t = 1"| X1["Fully masked (t = 1)\n[MASK] [MASK] [MASK] [MASK] [MASK]"]
    X1 -.->|"Reverse process p_theta(x_0 | x_t)\nbidirectional Transformer, S steps"| X0
```

### Forward masking process $q(x_t \mid x_0)$

Given a clean sequence $x_0 = (x_0^{(1)}, \dots, x_0^{(L)})$ and noise level $t \in [0, 1]$, each position $i$ is independently kept with probability $\alpha(t)$ or replaced with `[MASK]` with probability $1 - \alpha(t)$:

$$q(x_t^{(i)} \mid x_0^{(i)}) = \begin{cases} \alpha(t) & \text{if } x_t^{(i)} = x_0^{(i)} \\ 1 - \alpha(t) & \text{if } x_t^{(i)} = \text{[MASK]} \end{cases}$$

The simplest and most popular noise schedule is the linear schedule $\alpha(t) = 1 - t$. At time $t$, every token has exact probability $t$ of turning into `[MASK]`:

- At $t = 0$: 0% mask probability, the sentence is intact.
- At $t = 0.5$: on average 50% of tokens become `[MASK]`.
- At $t = 1$: 100% mask probability, the entire sequence is `[MASK]`.

### Reverse denoising $p_\theta(x_0 \mid x_t)$ and bidirectional attention

To reverse this process, we train a Transformer $p_\theta(x_0 \mid x_t)$ that takes a masked sequence $x_t$ and predicts the original token distribution for all `[MASK]` positions at once in 1 forward pass.

The architecture change from the Module 7 GPT to Masked Diffusion is tiny: **remove the causal mask**. In PyTorch, you simply change `is_causal=True` to `is_causal=False` in `scaled_dot_product_attention`. With **bidirectional attention**, every `[MASK]` position can read full context on both its left and its right.

This design has scaled well in both research and commercial systems (Literature):

- **SEDD** (Lou et al., ICML 2024): showed that discrete diffusion via score entropy can rival GPT-2 perplexity.
- **MDLM** (Sahoo et al., NeurIPS 2024): simplified the Masked Diffusion objective into a clean, stable weighted cross-entropy formula.
- **LLaDA** (Nie et al., 2025): trained an 8 billion parameter Masked Diffusion model from scratch, matching 8B Llama 3 class AR models while outperforming them on the reversal curse.
- **Mercury** (Inception Labs, 2025) and **Gemini Diffusion** (Google DeepMind, 2025): demonstrated commercial and experimental deployments reaching much higher generation speeds than comparable AR models on modern accelerators.

!!! warning "Common pitfall"
    When adapting Module 7 GPT code into Masked Diffusion, the most fatal bug is forgetting to turn off `is_causal=True`. If the causal mask stays on, the diffusion model cannot see tokens to the right of `[MASK]`, losing its main advantage in bidirectional context and infilling.

## 4. The ELBO objective and 1/t weighting

In an AR model, the exact $-\log p_\theta(x_0)$ is computed in 1 pass. In a diffusion model, the same sentence $x_0$ can be reached through many different unmasking orders. Summing over every possible unmasking path is intractable.

Instead, we optimize the **ELBO** (*Evidence Lower Bound*), a lower bound on $\log p_\theta(x_0)$, or equivalently minimize an upper bound on the Negative Log-Likelihood (NLL).

### From ELBO to weighted cross-entropy

In continuous-time masked diffusion (Sahoo et al., 2024; Nie et al., 2025), summing the KL divergence terms across steps $t \to s$ as step size approaches 0 collapses into a single integral over $t \in (0, 1]$ (Formula):

$$-\log p_\theta(x_0) \le \mathcal{L}_{\text{ELBO}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_t \sim q(\cdot \mid x_0)} \left[ -\frac{\alpha'(t)}{1 - \alpha(t)} \sum_{i=1}^{L} \mathbf{1}\big[x_t^{(i)} = \text{[MASK]}\big] \log p_\theta\big(x_0^{(i)} \mid x_t\big) \right]$$

With the linear schedule $\alpha(t) = 1 - t$, the derivative is $\alpha'(t) = -1$ and $1 - \alpha(t) = t$. The weighting factor $-\frac{\alpha'(t)}{1 - \alpha(t)}$ simplifies to $\frac{1}{t}$:

$$-\log p_\theta(x_0) \le \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_t \sim q(\cdot \mid x_0)} \left[ -\frac{1}{t} \sum_{i=1}^{L} \mathbf{1}\big[x_t^{(i)} = \text{[MASK]}\big] \log p_\theta\big(x_0^{(i)} \mid x_t\big) \right]$$

### Why does the $1/t$ weight appear?

Compare two extremes:

- At $t = 0.8$, on average 80% of tokens become `[MASK]`. Many terms enter the sum $\sum$, so the weight $1 / 0.8 = 1.25$ is small.
- At $t = 0.1$, only about 10% of tokens become `[MASK]`. Few terms enter the sum $\sum$, so the weight $1 / 0.1 = 10$ scales up each `[MASK]` token to keep expected contributions balanced across time.

Mathematically, each position $i$ enters the sum with probability $t$. Multiplying by $1/t$ makes the expected weight per position equal to $t \times \frac{1}{t} = 1$.

### Worked example: 6-token sentence at $t = 0.5$ and $t = 0.25$

Take a sentence $x_0$ of length $L = 6$ tokens:

`["Jakarta", "adalah", "ibu", "kota", "negara", "Indonesia"]`

Suppose on one training step we sample $t = 0.5$, giving weight $1 / t = 2$. Random masking with probability 0.5 turns positions 2, 4, and 6 into `[MASK]`:

`x_t = ["Jakarta", "[MASK]", "ibu", "[MASK]", "negara", "[MASK]"]`

The bidirectional model processes `x_t` and outputs probabilities for the true token at each position (Formula):

| Position $i$ | True token $x_0^{(i)}$ | Input $x_t^{(i)}$ | In loss? | $p_\theta(x_0^{(i)} \mid x_t)$ | $-\ln p_\theta$ (nat) |
|---:|---|---|---|---:|---:|
| 1 | Jakarta | Jakarta | No | 0.99 (ignored) | 0 |
| 2 | adalah | `[MASK]` | Yes | 0.50 | 0.6931 |
| 3 | ibu | ibu | No | 0.98 (ignored) | 0 |
| 4 | kota | `[MASK]` | Yes | 0.80 | 0.2231 |
| 5 | negara | negara | No | 0.97 (ignored) | 0 |
| 6 | Indonesia | `[MASK]` | Yes | 0.40 | 0.9163 |

Computing the NLL upper bound:

1. Sum $-\ln p_\theta$ on `[MASK]` positions only: $0.6931 + 0.2231 + 0.9163 = 1.8325$ nat.
2. Multiply by $1 / t = 1 / 0.5 = 2$: sequence NLL upper-bound estimate $= 2 \times 1.8325 = 3.6650$ nat.
3. Divide by sequence length $L = 6$: per-token NLL upper bound $\hat{\mathcal{L}}_{\text{tok}} = 3.6650 / 6 = 0.6108$ nat/token.

Compare this with another iteration where $t = 0.25$ and only 1 token is masked with $-\ln p_\theta = 0.50$ nat. The weight becomes $1 / t = 4$, sequence NLL estimate $= 4 \times 0.50 = 2.00$ nat, and per-token estimate $= 2.00 / 6 = 0.3333$ nat/token (Formula).

!!! warning "Common pitfall"
    When $t$ is close to 0 (say $t = 0.0001$), the weight $1/t = 10,000$ causes gradient variance to explode whenever 1 token happens to be masked. In practice, we sample $t \sim \mathcal{U}(\epsilon, 1)$ with $\epsilon = 10^{-3}$ and use stratified sampling (*low-discrepancy / antithetic sampling*) across the batch to keep gradients smooth.

## 5. Training procedure and comparison with BERT MLM

One Masked Diffusion training step takes just five core steps:

1. Sample 1 batch of clean sequences $x_0$ of shape $[B, L]$.
2. For each row $b \in \{1, \dots, B\}$, draw 1 stratified value $t_b \sim \mathcal{U}(\epsilon, 1)$.
3. Draw a binary mask $M \in \{0, 1\}^{B \times L}$ with $P(M_{b,i} = 1) = t_b$. Build $x_t$ by replacing positions where $M_{b,i} = 1$ with the `[MASK]` ID.
4. Run the bidirectional Transformer to produce `logits` of shape $[B, L, V + 1]$.
5. Compute per-token cross-entropy between `logits` and $x_0$, zero out unmasked positions, multiply each row by $1/t_b$, and average over $B \times L$.

At a glance, this looks very similar to **BERT Masked Language Modeling (MLM)**. Yet a few technical differences decide whether the model can generate text from scratch:

| Aspect | AR GPT (Module 7) | BERT MLM | Masked Diffusion LM |
|---|---|---|---|
| Mask ratio | None (shift by 1 token) | Fixed 15% | Uniform random $t \in (0, 1]$ |
| Attention | Causal (left only) | Bidirectional | Bidirectional |
| Generate from scratch? | Yes | No (never trained at 100% mask) | Yes (starts at $t = 1$, 100% mask) |
| Probabilistic objective | Exact log-likelihood | Pseudo-likelihood | Valid ELBO on $\log p_\theta(x_0)$ |
| Pass `t` into model? | No | No | Optional (in MDLM/LLaDA not required; model infers $t$ from `[MASK]` share) |

One handy finding from MDLM and LLaDA is that you do not even need a separate time-embedding input for $t$. Because bidirectional attention sees the fraction of `[MASK]` tokens directly in the input sequence, the Transformer infers the noise level on its own (Literature, Sahoo et al. 2024; Nie et al. 2025).

!!! warning "Common pitfall"
    Never compute cross-entropy on **unmasked** tokens. At unmasked positions, the answer is already sitting in the input. Including them in the loss wastes model capacity on identity copying and breaks the ELBO upper bound.

## 6. Inference, remasking strategies, and Block Diffusion

At inference time, we start from a sequence of length $L$ filled with `[MASK]` (leaving any prompt tokens intact and never masked). We pick a step count $S$ and step backward from $t = 1$ to $t = 0$ with step size $\Delta t = 1/S$.

At each step from time $t$ to $s = t - \Delta t$:

1. Run the model once on $x_t$ to get distributions $p_\theta(x_0^{(i)} \mid x_t)$ for every `[MASK]` position.
2. Sample candidate tokens $\hat{x}_0^{(i)}$ for each `[MASK]` position (with temperature or greedy decoding).
3. Decide which positions to **commit (unmask)** and which to **remask** (set back to `[MASK]`) so the remaining `[MASK]` count matches schedule $s$.

### Why is remasking needed?

When several tokens are sampled independently in parallel during one step, neighboring positions can clash grammatically, producing awkward or inconsistent phrases. **Remasking** filters uncertain guesses before moving on:

- **Random remasking:** each newly predicted `[MASK]` position is reverted to `[MASK]` at random with probability $s / t$. Simple and faithful to the theoretical reverse process, but it often locks in uncertain tokens too early.
- **Low-confidence remasking (used in LLaDA):** for each `[MASK]` position, check the confidence score of the sampled token, $c_i = p_\theta(\hat{x}_0^{(i)} \mid x_t)$. Lock in only the top $k$ positions with highest $c_i$, and remask the rest. Uncertain slots are re-predicted in later steps once surrounding context becomes clearer (Literature).

### Worked example: 2-step inference with low-confidence remasking

Suppose the prompt `"Jakarta adalah"` is followed by 4 `[MASK]` slots ($L_{\text{gen}} = 4$), and we run $S = 2$ steps so 2 tokens are unmasked per step (Formula):

- **Step 1 ($t = 1.0 \to 0.5$):** input is `["Jakarta", "adalah", "[MASK]", "[MASK]", "[MASK]", "[MASK]"]`. Parallel guesses and confidence scores: position 3 `"ibu"` (0.82), position 4 `"kota"` (0.79), position 5 `"dari"` (0.31), and position 6 `"Indonesia"` (0.45). The top two scores are positions 3 and 4, so both are locked in while positions 5 and 6 are remasked.
- **Step 2 ($t = 0.5 \to 0.0$):** input is now `["Jakarta", "adalah", "ibu", "kota", "[MASK]", "[MASK]"]`. Positions 5 and 6 now see `"ibu kota"` to their left, strengthening predictions to position 5 `"negara"` (0.74) and position 6 `"Indonesia"` (0.88). Every token is unmasked and generation finishes.

<div class="viz" data-viz="ar-vs-diffusion"></div>

### Speed-quality trade-off and Block Diffusion

Using fewer steps $S$ (such as 8 steps) cuts forward passes and speeds up generation, but guessing more tokens simultaneously without seeing each other lowers grammatical quality. Raising $S$ (such as 64 or 128 steps) brings quality closer to AR, while shrinking the speed advantage.

Global diffusion also carries two practical drawbacks: output length $L$ must be fixed upfront, and the whole context is recomputed at every step because there is **no KV cache**.

**Semi-autoregressive / Block Diffusion (BD3-LM, Arriola et al., ICLR 2025)** combines both worlds (Literature):

1. Split the sequence into fixed-size blocks, such as $L' = 32$ tokens per block.
2. **Across blocks**, run autoregressively left to right, so finished blocks are stored in a **KV cache** and generation can stop as soon as `<eot>` appears.
3. **Inside 1 block**, run masked diffusion in parallel with local bidirectional attention.

When $L' = 1$, Block Diffusion reduces to standard autoregressive GPT. When $L' = L$, it reduces to global Masked Diffusion.

!!! warning "Common pitfall"
    Do not assume $S = 16$ global diffusion steps is automatically 16× faster than AR at length 256 tokens. An AR model with a KV cache computes attention for just 1 new token per step ($O(T)$), whereas global diffusion computes full bidirectional attention over all $L$ tokens at every step ($O(L^2)$). At long contexts and batch 1, strong real-world speedups rely on Block Diffusion or very small step counts $S$.

## Summary

| Dimension | Autoregressive GPT | Masked Diffusion LM | Block Diffusion (BD3-LM) |
|---|---|---|---|
| Attention direction | Causal (left only) | Full bidirectional | Causal across blocks, bidirectional inside blocks |
| Parallel generation | No (1 token/step) | Yes ($S$ parallel steps) | Yes (parallel inside each block) |
| KV cache support | Yes | No | Yes (for earlier blocks) |
| Variable output length | Yes | No (fixed length $L$) | Yes |
| Native infilling | Weak | Natural | Natural inside a block |

## Exercises

??? question "1. A model needs to generate 512 tokens. Compare the forward pass count of AR GPT vs Masked Diffusion with S = 32 steps, and find the average tokens unmasked per step."
    AR GPT needs 512 forward passes (1 token per step), while Masked Diffusion needs 32 forward passes. Forward passes drop by $512 / 32 = 16\times$, with an average of $512 / 32 = 16$ tokens unmasked per step.

??? question "2. On one Masked Diffusion training step with a linear schedule, sequence length is L = 8 and t = 0.4. 3 tokens are masked with -ln p values of 0.60, 0.40, and 1.00 nat. Compute the sequence and per-token NLL upper-bound estimates."
    The sum of $-\ln p$ on `[MASK]` tokens is $0.60 + 0.40 + 1.00 = 2.00$ nat. The weight is $1/t = 1 / 0.4 = 2.5$. Sequence NLL estimate $= 2.5 \times 2.00 = 5.00$ nat. Per-token NLL $= 5.00 / 8 = 0.6250$ nat/token.

??? question "3. Why can BERT MLM not directly generate paragraphs from a 100% [MASK] sequence?"
    BERT is trained only at a fixed mask rate around 15%, so it never sees inputs that are 80% or 100% `[MASK]`. Masked Diffusion trains uniformly across $t \in (0, 1]$, making the reverse trajectory from 100% `[MASK]` to 0% `[MASK]` well-defined under the ELBO.

??? question "4. During Masked Diffusion inference with 6 [MASK] tokens left and a target to unmask 2 tokens on this step, confidence scores for positions 1 to 6 are [0.42; 0.85; 0.33; 0.77; 0.51; 0.68]. Which positions are locked in under low-confidence remasking?"
    The top two scores are position 2 (0.85) and position 4 (0.77). Both are locked in, while positions 1, 3, 5, and 6 are remasked so they can be predicted again with stronger context on the next step.

??? question "5. How does Block Diffusion with block size L' = 32 fix the two main limits of global Masked Diffusion?"
    First, completed blocks are stored in a KV cache so they are not recomputed in later steps. Second, generating block by block autoregressively removes the fixed output-length limit and lets generation stop as soon as `<eot>` appears.

## References

- Stanford CME295, [course site](https://cme295.stanford.edu/), Lecture 8: *Diffusion LLMs* ([lecture video](https://youtu.be/rkByitBwAQo)).
- Lou, Meng, and Ermon (2024). [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834). ICML.
- Sahoo et al. (2024). [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524). NeurIPS.
- Nie et al. (2025). [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992).
- Arriola et al. (2025). [Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models](https://arxiv.org/abs/2503.09573). ICLR.
- Inception Labs (2025). [Mercury: Ultra-Fast Language Models Based on Diffusion](https://www.inceptionlabs.ai/).
- Google DeepMind (2025). *Gemini Diffusion*.
