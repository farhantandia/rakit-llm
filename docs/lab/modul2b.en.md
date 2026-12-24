# Module 2B · Positional encoding

## Goal & position

Attention on its own does not know word order. Without position information, "the dog bites the man" and "the man bites the dog" look the same to the model. In [Module 2A](modul2a.md) we used the simplest method: a learned position table, which gave a val loss of 2.993.

In this module we try three other methods with exactly the same setting: a 12.3-million-parameter model, the same data, 3,000 steps, seed 42. Only `GPTConfig(pos=...)` changes.

Questions this module answers:

1. At the same context length (256 tokens), is any method clearly better?
2. The model is trained on 256 tokens, then given 512 or 1,024. Which methods keep working?
3. If a method does not break, does the model actually **use** the distant context?

## Theory

### 1. Four ways to give position

| Method | Where position enters | Learned? | Used in |
|---|---|---|---|
| **learned** | added to the token embedding, once at the start | yes, a `[256, 384]` table | GPT-2, BERT |
| **sinusoidal** | added to the token embedding, once at the start | no, a sin/cos formula | the original Transformer (2017) |
| **RoPE** | **rotates** q and k in every layer | no, a rotation formula | Llama, Qwen, Mistral, DeepSeek, nearly every modern LLM |
| **ALiBi** | **subtracts** from the attention score by distance, in every layer | no, fixed slopes | BLOOM, MPT |

```mermaid
flowchart LR
  E[token embedding] --> X["x"]
  P1[learned / sinusoidal<br/>added to x] -.-> X
  X --> Q[q, k, v]
  P2[RoPE<br/>rotates q and k] -.-> Q
  Q --> S["score = q·k / √d"]
  P3[ALiBi<br/>score − slope × distance] -.-> S
  S --> SM[softmax] --> O[attention output]
```

Learned and sinusoidal are **absolute**: each position has its own vector. RoPE and ALiBi are **relative**: only the **distance** between tokens reaches the attention score.

### 2. Sinusoidal: clock hands at different speeds

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

Each pair of dimensions is a "clock hand" turning at its own speed. Dimension 0 repeats every 6.3 tokens, dimension 382 every 59,888.9 tokens (Formula). Fast hands tell nearby positions apart; slow hands tell distant positions apart.

A key property, measured in the lab: `pe[p] · pe[p+5]` = 142.116 for p = 0, 50, 200, and 1,000. The product of two position vectors depends only on their distance, not their location. The similarity of position 0 to position k falls slowly: 0.973 (k = 1), 0.740 (k = 5), 0.512 (k = 50), 0.277 (k = 500).

!!! warning "Common pitfall: scale"
    GPT-2 token embeddings start small (std 0.02), while sinusoidal values run from −1 to 1 (std 0.638), ±32 times larger. Add them as they are and the input vector is almost all position. In the lab the original formula got stuck at val loss 6.918 after 600 steps, the same as a unigram model (6.901) that uses no context at all. Multiplied by 0.031 so the scales match, it reached 4.054 in the same steps. No error appears; the loss curve is the only sign.

### 3. RoPE: rotate q and k, and only the distance is left

Learned and sinusoidal add position to `x` once at the start. After multiplying by Wq and Wk, content and position mix in every term of the score, and the position signal has to "survive" every layer.

RoPE adds nothing to `x`. In **every** layer, just before the score, q at position m is rotated by m × θ and k at position n by n × θ. The dot product of two rotated vectors depends only on the difference of their angles:

$$\text{score}(m, n) = (R_{m\theta}\, q) \cdot (R_{n\theta}\, k) = q \cdot R_{(n-m)\theta}\, k$$

Numerical proof from the lab (Measured):

| q at position | k at position | Distance | RoPE score |
|---|---|---|---|
| 5 | 3 | 2 | +1.3035 |
| 10 | 8 | 2 | +1.3035 |
| 100 | 98 | 2 | +1.3035 |
| 7 | 3 | 4 | −2.8484 |

In 64 dimensions, with distance 2 at locations 5, 50, 200, and 1,000, the RoPE score stays at −4.9559. If position is added as in sinusoidal, the score wanders between 29.5 and 40.2 even though the distance is the same.

Details that matter:

- The 64-dimensional vector is split into 32 pairs, each turning at its own speed: pair 0 makes a full turn every 6 tokens, pair 31 every 47,117 tokens (Formula).
- Only q and k are rotated, not v. Position decides **who gets attention**, not **what content is carried**.
- Shift test: running the same model with positions 0..255 and then 100..355 gives logits that differ by only 2.9 × 10⁻⁶, while the logits themselves have a scale of 0.39. Shifting every position does not change the output.
- RoPE adds no parameters: 12,158,208, the same as sinusoidal (learned has 12,256,512; the difference is the 98,304-entry position table).

<div class="viz" data-viz="rope"></div>

### 4. ALiBi: the farther away, the bigger the penalty

ALiBi has no position vectors and rotates nothing. The attention score is simply reduced in proportion to distance:

$$\text{score}(i, j) = \frac{q_i \cdot k_j}{\sqrt{64}} - m_h \times (i - j)$$

The slope *m<sub>h</sub>* differs per head and is not learned. The table below is for 6 heads, computed from the bias alone with content scores set to 0, for the token at position 255 (Formula):

| Head | Slope | Penalty reaches 1 at distance | Weight on the last 10 tokens | Average distance attended |
|---|---|---|---|---|
| 4 | 0.5 | 2 tokens | 99.3% | 1.5 |
| 0 | 0.25 | 4 tokens | 91.8% | 3.5 |
| 5 | 0.125 | 8 tokens | 71.3% | 7.5 |
| 1 | 0.0625 | 16 tokens | 46.5% | 15.5 |
| 2 | 0.01562 | 64 tokens | 14.7% | 58.7 |
| 3 | 0.00391 | 256 tokens | 6.1% | 106.5 |

Heads with a large slope only see the last few tokens. Heads with a small slope can still look far back. The bias toward nearby tokens is there from the start, so the model does not have to learn it.

### 5. YaRN: stretching RoPE without retraining

RoPE breaks beyond the training length because the slow pairs produce angles the model has never seen. **YaRN** changes only the angle formula and touches no weights. With a factor s = 1,024 / 256 = 4:

| Pair | During 256 training tokens | YaRN treatment |
|---|---|---|
| fast (short period) | turns dozens of times; every angle already seen | unchanged |
| slow (period > 256) | not even one full turn | frequency divided by 4 |
| middle | | a gradual blend |

The attention score is also scaled up slightly (×1.2965 for s = 4, Formula) so softmax does not flatten out over long contexts. In real models YaRN is switched on through `rope_scaling` in the config, and vLLM supports it.

## Lab results

**Four methods at 256 tokens (Measured)**

| | learned | sinusoidal | RoPE | ALiBi |
|---|---|---|---|---|
| val loss | 2.993 | 3.000 | 2.903 | **2.895** |
| bpb | 1.303 | 1.306 | 1.264 | **1.260** |
| val loss at step 1,000 (20 batches) | 3.832 | 3.724 | 3.587 | **3.470** |
| parameters | 12,256,512 | 12,158,208 | 12,158,208 | 12,158,208 |
| tokens/second in training | 114,247 | 134,002 | 105,562 | 132,025 |
| peak memory | 1,313 MB | 1,286 MB | 1,491 MB | 1,483 MB |

![Val loss per position method](../assets/charts/modul2_val_loss.svg)

There are two clear groups. Absolute (learned, sinusoidal) sit at ±3.00, relative (RoPE, ALiBi) at ±2.90. The gap between groups (±0.09) is far larger than the gap inside each group (0.007 and 0.008). Each method ran with one seed only, so the gaps inside a group count as ties.

Speed was measured again side by side in one session, because the tokens/second above depend on GPU conditions during each run (Measured):

| | ms per step | tokens/second | extra peak memory |
|---|---|---|---|
| RoPE | 73.0 | 112,221 | 1,178 MB |
| ALiBi | 57.5 | 142,524 | 1,071 MB |

The initial guess was that ALiBi would be slower, because it cannot use the flash kernel with the built-in causal mask. The measurement disproved it: at this size ALiBi is faster, while RoPE's float32 rotation in 6 layers costs real time. Having no parameters does not mean having no cost.

**Given a longer context than in training (Measured)**

Learned cannot be tested beyond 256: its position table has only 256 rows, and on the GPU reading row 256 kills the kernel.

| | T = 256 | T = 512 | T = 1,024 | positions ≥ 256 at T = 1,024 |
|---|---|---|---|---|
| sinusoidal | 3.000 | 3.828 | 4.458 | 4.955 |
| RoPE | 2.903 | 3.300 | 3.926 | 4.277 |
| ALiBi | 2.895 | **2.828** | **2.790** | **2.766** |

![Val loss when evaluated longer than the training length](../assets/charts/modul2_panjang.svg)

Average loss per position range at T = 1,024 (Measured):

| Position range | 0–15 | 128–255 | 256–319 | 320–511 | 512–767 | 768–1,023 |
|---|---|---|---|---|---|---|
| sinusoidal | 3.584 | 2.877 | 4.274 | 4.802 | 5.059 | 5.135 |
| RoPE | 3.534 | 2.779 | 2.934 | 3.924 | 4.478 | 4.677 |
| ALiBi | 3.509 | 2.773 | 2.774 | 2.727 | 2.788 | 2.770 |

Sinusoidal breaks right after position 256. RoPE holds for ±64 tokens, then breaks fast. ALiBi stays flat up to position 1,023.

!!! warning "Common pitfall: lower val loss is not always a better model"
    ALiBi's val loss drops from 2.895 (T = 256) to 2.790 (T = 1,024), which looks like long context helps. The real cause: tokens at the start of a piece are always hard to guess because they have little context. Positions 0–15 are 6.2% of the tokens at T = 256 but only 1.6% at T = 1,024. Drop positions 0–15 and the losses are nearly equal: 2.852 vs 2.821.

**Is the long context used? (Measured)**

Compare tokens at positions 192–255 in a 256-token piece with tokens at positions 768–1,023 in a 1,024-token piece. If the model uses the extra context, the second group should be lower.

| | positions 192–255 (T = 256) | positions 768–1,023 (T = 1,024) | difference |
|---|---|---|---|
| sinusoidal | 2.871 | 5.135 | +2.264 |
| RoPE | 2.771 | 4.677 | +1.906 |
| ALiBi | 2.763 | 2.770 | +0.007 |

ALiBi does not break, but it does not benefit either. It is stable because it practically ignores distant tokens: at distance 500 only head 3 keeps a meaningful weight (0.14 relative to the nearest token, Formula).

**RoPE + YaRN, same checkpoint, no retraining (Measured)**

| | T = 256 | T = 1,024 | positions ≥ 256 | positions 768–1,023 |
|---|---|---|---|---|
| plain RoPE | **2.903** | 3.926 | 4.277 | 4.677 |
| RoPE + YaRN (s = 4) | 2.959 | 2.866 | 2.844 | 2.845 |
| ALiBi | 2.895 | 2.790 | 2.766 | 2.770 |

YaRN improves positions ≥ 256 from 4.277 to 2.844 without changing a single weight. The price: at T = 256 val loss rises a little (2.903 → 2.959), because the slow pairs' angles now differ from training.

**Copy test: can the model fetch information D tokens back? (Measured)**

The test sequence: 100 tokens of text, then unrelated filler, then the same 100 tokens again. The distance between copy and original is D. A model that can "look back" D tokens predicts the copy with a loss far below the loss on the original text.

| | loss on original text | copy loss, D = 150 | D = 500 | D = 900 |
|---|---|---|---|---|
| learned | 3.089 | 1.982 | – | – |
| sinusoidal | 3.076 | 2.055 | 5.218 | 5.282 |
| plain RoPE | 2.957 | 1.869 | 4.137 | 4.819 |
| **RoPE + YaRN** | 3.017 | **1.788** | **2.211** | **2.651** |
| ALiBi | 2.953 | 1.799 | 2.694 | 2.955 |

![Copy test: copy loss vs distance D](../assets/charts/modul2_copy.svg)

At D = 150 (still inside 256) every model can copy. At D = 900, ALiBi's copy loss (2.955) equals its loss on the original text (2.953): ALiBi cannot fetch information that far at all, even though its val loss is stable. Only RoPE + YaRN still copies at D = 500 and D = 900.

## Conclusion

1. **Relative beats absolute** at the training length: RoPE and ALiBi are ±0.09 val loss lower (bpb 1.26 vs 1.30) and learn faster. RoPE vs ALiBi is a tie (one seed).
2. **Position does not have to be learned.** The sinusoidal formula matches the learned table, as long as its scale matches the token embedding.
3. **Without extra techniques, no method uses context longer than in training.** ALiBi does not break because it ignores distant tokens. Val loss alone cannot tell "stable" from "able to read far"; you need an explicit test such as the copy test.
4. **For a model you build yourself, RoPE makes the most sense:** it is the Llama and Qwen standard, vLLM and FlashAttention support it, and its weakness beyond the training length has known fixes (a larger RoPE base, continued training on long documents, or YaRN). [Module 3](modul3.md) and the modules after it use RoPE.
5. **Having no parameters does not mean having no cost.** In the lab implementation RoPE is the slowest because of float32 rotation in every layer. Always measure; don't guess.

Limitations: one seed per method, a small model (12.3 million parameters, ±0.3 epoch), a training length of 256 tokens (real models use 2,048–8,192), and Wikipedia data only.

## Download

- [Module 2B notebook (.ipynb)](../downloads/modul2b.ipynb), in Indonesian, without outputs.
- Prerequisite: run [Module 2A](modul2a.md) first. This notebook uses `data/*.bin`, `tokenizer/bpe_idwiki_4000.json`, and `ckpt/modul2_learned.pt` from there.
- Packages: `torch` (with CUDA), `numpy`, `pandas`, `regex`, `matplotlib`. Three full training runs of ±3–4 minutes each on a 6 GB laptop GPU.
- The notebook saves `ckpt/modul2_rope.pt`, which Module 3 uses.

Author: M Farhan Tandia · Licence CC BY 4.0
