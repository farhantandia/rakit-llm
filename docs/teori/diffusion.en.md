---
icon: lucide/sparkles
---

# Diffusion LLMs

!!! info "Source"
    Summarized from [Stanford CME295](https://cme295.stanford.edu/) Lecture 8 (Diffusion LLMs) and its cited papers (see [References](#references)).

Across [Module 0](../lab/modul0.md) through [Module 7](../lab/modul7.md), we build **autoregressive (AR)** language models from scratch. The final Module 7 model has 10.98 million parameters (`ckpt/modul7_modern.pt`) with a 4,000-token vocabulary. Every one of those models works 1 way: writing text 1 token at a time from left to right.

This page introduces a different approach from Stanford CME295 Lecture 8: **Diffusion LLMs**. Instead of typing word by word like a typewriter, a diffusion model works like filling in a crossword puzzle. It starts from a row of `[MASK]` blanks, then guesses and fills in many words at once over several rounds.

!!! note "Companion Mini-Lab"
    This page focuses on the ideas and worked calculations. To run the hands-on lab on your own machine (training a Masked Diffusion LM on the same dataset as Module 7, comparing speed, and testing middle-of-sentence infilling), open [Module 9 · Diffusion LLMs](../lab/modul9.md).

## Quick glossary

Before diving in, here are 8 key terms used throughout this page in plain English:

| Term | Plain-language meaning |
|---|---|
| **Autoregressive (AR)** | How standard AI models (like GPT) write text: 1 token after another, left to right. |
| **`[MASK]` token** | A blank placeholder used to hide a word that the AI must guess. |
| **Forward pass** | 1 full calculation trip from the input text to the model's predictions. |
| **KV cache** | Short-term scratchpad memory so an AR model does not recompute old words. |
| **Bidirectional attention** | Two-way reading: the AI can look at words on both the left and the right. |
| **ELBO** | The estimated training error (*loss*) formula used to train a diffusion model. |
| **Remasking** | Hiding low-confidence guesses back into `[MASK]` so they can be fixed in the next round. |
| **Block Diffusion** | A mix of AR and diffusion: text is generated block by block (like AR), while words inside 1 block are filled in parallel (like diffusion). |

Select any section below to jump directly to its explanation:

| Section | Question answered |
|---|---|
| [1. Autoregressive (AR) limits](#1-limits-of-the-autoregressive-ar-paradigm) | Why does writing 1 token per step make AI slow and rigid? |
| [2. Image vs text diffusion](#2-image-diffusion-continuous-vs-text-diffusion-discrete) | Why does image AI use random noise while text AI uses `[MASK]`? |
| [3. Masked Diffusion LMs](#3-masked-diffusion-language-models) | How do hiding words and guessing them back work? |
| [4. ELBO objective and 1/t weight](#4-the-elbo-training-objective-and-1t-weight) | Why does the diffusion training loss multiply by $1/t$? |
| [5. Diffusion training vs BERT](#5-training-masked-diffusion-vs-bert) | Why can Masked Diffusion write text from scratch while BERT cannot? |
| [6. Inference, remasking, & Block Diffusion](#6-inference-remasking-strategies-and-block-diffusion) | How do we lock in words and combine diffusion with a KV cache? |

## 1. Limits of the autoregressive (AR) paradigm

A GPT model computes the probability of a sentence $x = (x_1, x_2, \dots, x_T)$ step by step from left to right:

$$p_\theta(x_1, \dots, x_T) = \prod_{i=1}^{T} p_\theta(x_i \mid x_1, \dots, x_{i-1})$$

That setup is clean and very stable to train. Behind its success, however, sit 4 built-in limits:

1. **One-by-one queue ($O(T)$):** writing 256 tokens requires 256 sequential steps. Token 100 cannot even start until token 99 is finished.
2. **Stuck waiting on memory (*memory-bound*):** for 1 user (`batch_size=1`), each step handles only 1 new token. Yet the GPU still has to read every model weight and the entire KV cache from memory. In Module 7, AR Modern GPT runs at only 254.4 `tok/s` on `batch=1`, far below 3,665 `tok/s` on `batch=16` (Measured).
3. **Left-to-right rigidity:** once an early word is printed, an AR model cannot go back to fix it. It also struggles to fill a blank in the middle of a sentence (*infilling*) because it cannot read words on the right.
4. **Reversal curse:** because information only flows 1 way, an AR model that learns "A is B" often fails when asked "B is A" (Literature).

### Worked example: forward passes for 256 tokens

Suppose we want to write $T = 256$ tokens (Formula):

| Method | Forward passes | Average tokens unmasked per step |
|---|---:|---:|
| AR GPT (Module 7) | 256 | 1 |
| Masked Diffusion ($S = 64$ steps) | 64 | 4 |
| Masked Diffusion ($S = 32$ steps) | 32 | 8 |
| Masked Diffusion ($S = 16$ steps) | 16 | 16 |

With $S = 32$ steps, forward passes drop 8× compared to AR. Keep in mind that each global diffusion step processes the full text without a KV cache. Real-world speed still depends on text length, batch size, and GPU compute power.

!!! warning "Common pitfall"
    Many beginners think a **KV cache** lets an AR model write many words at once. It does not. A KV cache only avoids recomputing past words. The AR model still has to finish 1 token before starting the next.

## 2. Image diffusion (continuous) vs text diffusion (discrete)

In image AI (like Stable Diffusion), diffusion runs smoothly on decimal numbers (continuous space). Pixel colors can shift slightly up or down. Adding random noise (*Gaussian noise*) makes a photo blurry, then turns it into pure random noise. The AI then learns to remove the noise.

Random noise fits text poorly for 3 reasons:

1. **Tokens are separate whole numbers (discrete):** in our BPE vocabulary, tokens are IDs `0` to `4,000`. IDs `120` and `121` do not have nearby meanings the way pixel values `120` and `121` have nearby colors.
2. **Rounding errors:** if you add random noise to word vectors and round to the nearest word at the end, a tiny nudge can jump to a completely unrelated word.
3. **Language does not blur:** an undecided word makes far more sense as an empty blank than as a blurry blend of words.

The fix is **Discrete Diffusion**, especially **Masked Diffusion**. Here, adding noise means randomly replacing some tokens with 1 special `[MASK]` token. Once a token turns into `[MASK]` during the forward pass, it stays `[MASK]` until the end (an *absorbing state*).

| Aspect | Continuous diffusion (images) | Masked Diffusion (text) |
|---|---|---|
| Data type | Continuous numbers ($\mathbb{R}^d$) | Discrete token IDs (vocab size $V + 1$) |
| Corruption method | Add Gaussian noise $\mathcal{N}(0, I)$ | Replace tokens with `[MASK]` |
| End state ($t = 1$) | Pure random noise | Every slot holds `[MASK]` |
| AI's job | Predict noise $\epsilon_\theta$ or clean image $x_0$ | Predict original tokens $p_\theta(x_0 \mid x_t)$ |

!!! warning "Common pitfall"
    Do not confuse Masked Diffusion with adding noise to word vectors. Modern Masked Diffusion (MDLM, LLaDA) uses zero Gaussian noise. All corruption happens purely by swapping token IDs to `[MASK]`.

## 3. Masked Diffusion Language Models

Masked Diffusion uses 2 opposite processes controlled by a time value $t \in [0, 1]$. Here $t$ tells us how much of the text is hidden:

```mermaid
flowchart LR
    X0["Clean text (t = 0)\nJakarta adalah ibu kota Indonesia"] -->|"Forward process q(x_t | x_0)\nmask each token with prob t"| XT["Partially masked (t = 0.5)\nJakarta [MASK] ibu [MASK] Indonesia"]
    XT -->|"Continue to t = 1"| X1["Fully masked (t = 1)\n[MASK] [MASK] [MASK] [MASK] [MASK]"]
    X1 -.->|"Reverse process p_theta(x_0 | x_t)\nbidirectional Transformer, S steps"| X0
```

### Forward process: hiding words at random

Take a clean sentence $x_0 = (x_0^{(1)}, \dots, x_0^{(L)})$ and pick a mask level $t \in [0, 1]$. Each slot $i$ stays intact with probability $\alpha(t)$, or becomes `[MASK]` with probability $1 - \alpha(t)$:

$$q(x_t^{(i)} \mid x_0^{(i)}) = \begin{cases} \alpha(t) & \text{if } x_t^{(i)} = x_0^{(i)} \\ 1 - \alpha(t) & \text{if } x_t^{(i)} = \text{[MASK]} \end{cases}$$

The simplest and most popular schedule is linear: $\alpha(t) = 1 - t$. At time $t$, every word has exact probability $t$ of being hidden:

- At $t = 0$: 0% hidden, the sentence is intact.
- At $t = 0.5$: on average 50% of words become `[MASK]`.
- At $t = 1$: 100% hidden, every slot is `[MASK]`.

### Reverse process: guessing all blanks from both sides

To undo the masking, we train a Transformer $p_\theta(x_0 \mid x_t)$. The model reads the sentence full of `[MASK]` blanks and guesses all missing words at once in 1 forward pass.

Turning the Module 7 GPT code into Masked Diffusion takes 1 tiny edit: **turn off the causal mask**. In PyTorch, you just change `is_causal=True` to `is_causal=False` in `scaled_dot_product_attention`. With **bidirectional attention** (two-way reading), every `[MASK]` can read context on both its left and right.

This approach has scaled well in research and real products (Literature):

- **SEDD** (Lou et al., ICML 2024): proved discrete diffusion can rival GPT-2 text quality.
- **MDLM** (Sahoo et al., NeurIPS 2024): simplified the training formula into clean, stable weighted cross-entropy.
- **LLaDA** (Nie et al., 2025): trained an 8 billion parameter Masked Diffusion model from scratch. It matched 8B Llama 3 class AR models and beat them on the reversal curse.
- **Mercury** (Inception Labs, 2025) and **Gemini Diffusion** (Google DeepMind, 2025): showed modern diffusion systems generating text much faster than similar AR models.

!!! warning "Common pitfall"
    When turning Module 7 GPT code into Masked Diffusion, the worst bug is forgetting to turn off `is_causal=True`. If it stays on, the model cannot see words to the right of `[MASK]`, losing its two-way reading advantage.

## 4. The ELBO training objective and 1/t weight

In an AR model, we can compute the exact error (*loss*) $-\log p_\theta(x_0)$ in 1 step. In a diffusion model, 1 sentence could be unmasked in millions of different orders. Summing every possible order directly is impossible.

Instead, we train with **ELBO** (*Evidence Lower Bound*). Simply put, ELBO is a safe upper bound on error: pushing this number down guarantees the model gets better at modeling text.

### From ELBO to $1/t$-weighted cross-entropy

In continuous-time masked diffusion (Sahoo et al., 2024; Nie et al., 2025), the ELBO simplifies into average guessing error on `[MASK]` slots only (Formula):

$$-\log p_\theta(x_0) \le \mathcal{L}_{\text{ELBO}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_t \sim q(\cdot \mid x_0)} \left[ -\frac{\alpha'(t)}{1 - \alpha(t)} \sum_{i=1}^{L} \mathbf{1}\big[x_t^{(i)} = \text{[MASK]}\big] \log p_\theta\big(x_0^{(i)} \mid x_t\big) \right]$$

With the linear schedule $\alpha(t) = 1 - t$, the derivative is $\alpha'(t) = -1$ and $1 - \alpha(t) = t$. The factor in front of the sum simplifies to $\frac{1}{t}$:

$$-\log p_\theta(x_0) \le \mathbb{E}_{t \sim \mathcal{U}(0,1),\, x_t \sim q(\cdot \mid x_0)} \left[ -\frac{1}{t} \sum_{i=1}^{L} \mathbf{1}\big[x_t^{(i)} = \text{[MASK]}\big] \log p_\theta\big(x_0^{(i)} \mid x_t\big) \right]$$

### Why multiply by $1/t$?

Picture 2 different training steps:

- At $t = 0.8$, about 80% of words are `[MASK]`. Many words enter the error sum, so the weight $1 / 0.8 = 1.25$ stays small.
- At $t = 0.1$, only 10% of words are `[MASK]`. Very few words enter the sum, so the weight $1 / 0.1 = 10$ scales them up to keep every mask level $t$ fair.

In math terms, each slot $i$ enters the sum with probability $t$. Multiplying by $1/t$ makes the average weight per slot equal to $t \times \frac{1}{t} = 1$.

### Worked example: 6-token sentence at $t = 0.5$ and $t = 0.25$

Take a sentence $x_0$ of length $L = 6$ tokens:

`["Jakarta", "adalah", "ibu", "kota", "negara", "Indonesia"]`

Suppose on 1 training step we draw $t = 0.5$, giving weight $1 / t = 2$. With probability 0.5, slots 2, 4, and 6 turn into `[MASK]`:

`x_t = ["Jakarta", "[MASK]", "ibu", "[MASK]", "negara", "[MASK]"]`

The model reads `x_t` and predicts probabilities for the true word at each slot (Formula):

| Slot $i$ | True word $x_0^{(i)}$ | Input $x_t^{(i)}$ | In loss? | $p_\theta(x_0^{(i)} \mid x_t)$ | $-\ln p_\theta$ (nat) |
|---:|---|---|---|---:|---:|
| 1 | Jakarta | Jakarta | No | 0.99 (ignored) | 0 |
| 2 | adalah | `[MASK]` | Yes | 0.50 | 0.6931 |
| 3 | ibu | ibu | No | 0.98 (ignored) | 0 |
| 4 | kota | `[MASK]` | Yes | 0.80 | 0.2231 |
| 5 | negara | negara | No | 0.97 (ignored) | 0 |
| 6 | Indonesia | `[MASK]` | Yes | 0.40 | 0.9163 |

Computing the ELBO takes just 3 steps:

1. Add up the errors ($-\ln p_\theta$) on `[MASK]` slots only: $0.6931 + 0.2231 + 0.9163 = 1.8325$ nat.
2. Multiply by $1 / t = 1 / 0.5 = 2$: sequence error estimate $= 2 \times 1.8325 = 3.6650$ nat.
3. Divide by sentence length $L = 6$: per-token error $\hat{\mathcal{L}}_{\text{tok}} = 3.6650 / 6 = 0.6108$ nat/token.

Compare that with another step where $t = 0.25$ and only 1 token is masked with error $-\ln p_\theta = 0.50$ nat. The weight becomes $1 / t = 4$, sequence error $= 4 \times 0.50 = 2.00$ nat, and per-token error $= 2.00 / 6 = 0.3333$ nat/token (Formula).

!!! warning "Common pitfall"
    When $t$ is too close to 0 (like $t = 0.0001$), the weight $1/t = 10,000$ makes gradients explode if even 1 token is masked. In practice, we clip $t \sim \mathcal{U}(\epsilon, 1)$ with $\epsilon = 10^{-3}$ and spread $t$ evenly across each batch (*stratified sampling*) so training stays smooth.

## 5. Training Masked Diffusion vs BERT

One Masked Diffusion training step needs just 5 simple steps:

1. Sample 1 batch of clean sentences $x_0$ of shape $[B, L]$.
2. For each sentence $b \in \{1, \dots, B\}$, pick 1 evenly spaced random $t_b \sim \mathcal{U}(\epsilon, 1)$.
3. Hide each word with probability $t_b$ (using mask $M \in \{0, 1\}^{B \times L}$ with $P(M_{b,i} = 1) = t_b$) to build input $x_t$ containing `[MASK]`.
4. Run the two-way Transformer to produce prediction scores `logits` of shape $[B, L, V + 1]$.
5. Compute cross-entropy against $x_0$, zero out unmasked slots, multiply each row by $1/t_b$, and average over $B \times L$.

At first glance, this looks like the older **BERT** model (*Masked Language Modeling* / MLM). The difference is that BERT cannot write text from scratch, while Masked Diffusion can:

| Aspect | AR GPT (Module 7) | BERT MLM | Masked Diffusion LM |
|---|---|---|---|
| Masked share | None (shift 1 token) | Always 15% | Evenly random $t \in (0, 1]$ |
| Reading direction | Left only (*causal*) | Two-way (*bidirectional*) | Two-way (*bidirectional*) |
| Write from scratch? | Yes | No (never trained at 100% mask) | Yes (starts at $t = 1$, 100% mask) |
| Probability basis | Exact log-likelihood | Pseudo-likelihood | Valid ELBO on $\log p_\theta(x_0)$ |
| Need `t` as input? | No | No | Optional (not needed in MDLM/LLaDA; model reads $t$ from `[MASK]` count) |

A useful finding from MDLM and LLaDA is that you do not even need to feed the number $t$ into the model. Because two-way attention sees the whole sentence, the Transformer can infer on its own how many `[MASK]` blanks are present (Literature, Sahoo et al. 2024; Nie et al. 2025).

!!! warning "Common pitfall"
    Never compute loss on **unmasked** words. Those answers are already sitting in plain sight in the input. Scoring them wastes model capacity on copying and breaks the ELBO formula.

## 6. Inference, remasking strategies, and Block Diffusion

When generating text (inference), we start from a row of `[MASK]` tokens of length $L$ (leaving any prompt words visible). We choose a step count $S$ and walk backward from $t = 1$ to $t = 0$ in steps of $\Delta t = 1/S$.

On each step from $t$ to $s = t - \Delta t$:

1. Run the model once on $x_t$ to get word probabilities $p_\theta(x_0^{(i)} \mid x_t)$ for every `[MASK]` slot.
2. Pick 1 candidate word $\hat{x}_0^{(i)}$ for each `[MASK]` slot.
3. Decide which slots to **lock in (unmask)** and which to **remask** (hide back into `[MASK]`) so the remaining blanks match schedule $s$.

### Why is remasking needed?

When many words are guessed at the same time in 1 round, two neighboring words can clash because neither saw the other's choice. **Remasking** filters out uncertain guesses so they can be revised in the next round:

- **Random remasking:** some guesses are hidden again at random with probability $s / t$. This is simple, but it often locks in uncertain words too early.
- **Low-confidence remasking (used in LLaDA):** for each `[MASK]`, check how confident the model is via its probability score $c_i = p_\theta(\hat{x}_0^{(i)} \mid x_t)$. Lock in only the top $k$ highest-confidence words, and hide the rest again. Uncertain slots are predicted again once nearby words are visible (Literature).

### Worked example: 2 steps with low-confidence remasking

Suppose the prompt `"Jakarta adalah"` is followed by 4 `[MASK]` slots ($L_{\text{gen}} = 4$). We run $S = 2$ steps, unmasking 2 words per step (Formula):

- **Step 1 ($t = 1.0 \to 0.5$):** input is `["Jakarta", "adalah", "[MASK]", "[MASK]", "[MASK]", "[MASK]"]`. Parallel guesses and confidence scores: slot 3 `"ibu"` (0.82), slot 4 `"kota"` (0.79), slot 5 `"dari"` (0.31), and slot 6 `"Indonesia"` (0.45). The top two scores are slots 3 and 4, so both are locked in. Slots 5 and 6 go back to `[MASK]`.
- **Step 2 ($t = 0.5 \to 0.0$):** input is now `["Jakarta", "adalah", "ibu", "kota", "[MASK]", "[MASK]"]`. Now slots 5 and 6 see `"ibu kota"` on their left. Predictions sharpen to slot 5 `"negara"` (0.74) and slot 6 `"Indonesia"` (0.88). All blanks are filled and generation finishes.

<div class="viz" data-viz="ar-vs-diffusion"></div>

### Speed vs quality trade-off and Block Diffusion

Using fewer steps $S$ (like 8 steps) makes generation very fast, but text quality drops because too many words are guessed blindly together. Using more steps $S$ (like 64 or 128 steps) makes text as smooth as AR, but shrinks the speed gain.

Full diffusion also has 2 practical limits: output length $L$ must be fixed upfront, and the whole text is recomputed every step because there is **no KV cache**.

**Block Diffusion (BD3-LM, Arriola et al., ICLR 2025)** combines the best of AR and diffusion (Literature):

1. Split the text into fixed-size blocks, such as $L' = 32$ tokens per block.
2. **Across blocks**, move left to right like AR. Finished blocks go into a **KV cache**, and generation can stop anytime once the end token `<eot>` appears.
3. **Inside 1 block**, fill all tokens in parallel using two-way Masked Diffusion.

When $L' = 1$, Block Diffusion is identical to regular GPT. When $L' = L$, it is identical to full Masked Diffusion.

!!! warning "Common pitfall"
    Do not assume $S = 16$ full diffusion steps is automatically 16× faster than AR for 256 tokens. An AR model uses a KV cache so each step computes just 1 new token ($O(T)$), whereas full diffusion recomputes all $L$ tokens every step ($O(L^2)$). On long texts and batch 1, big speedups come from Block Diffusion or very small step counts $S$.

## Summary

| Dimension | Autoregressive GPT | Masked Diffusion LM | Block Diffusion (BD3-LM) |
|---|---|---|---|
| Reading direction | Left only (*causal*) | Full two-way | Left to right across blocks, two-way inside blocks |
| Parallel writing | No (1 token/step) | Yes ($S$ parallel steps) | Yes (parallel inside each block) |
| KV cache support | Yes | No | Yes (for earlier blocks) |
| Flexible output length | Yes | No (fixed length $L$) | Yes |
| Middle infilling | Weak | Very natural | Natural inside a block |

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
