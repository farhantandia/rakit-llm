# Staged training

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) [Lecture 3: LLM Training](https://www.youtube.com/watch?v=S3bCDcJhz4s), plus the papers it cites (listed under [References](#references)). The text is written in our own words.

In the Lab section ([Module 2A](../lab/modul2a.md) through [Module 7](../lab/modul7.md)), we trained a miniature language model in a single stage: predicting the next token on Wikipedia text. The result can continue sentences, but it cannot answer questions like an assistant. This page explains how a base model like that is shaped across seven sequential training stages, from pre-training on trillions of tokens to fine-tuning and alignment.

| Part | Question |
|---|---|
| 1. Seven training stages | Why is LLM training split into pre-training and post-training? |
| 2. Pre-training & BPB | How does teacher forcing work, and where do cross-entropy and BPB come from? |
| 3. Data, packing & collapse | What data choices matter most, and what is the risk of training on AI-generated text? |
| 4. Mid-training & long context | How do you sharpen capabilities and extend the context window? |
| 5. SFT and LoRA | How do you turn a text completer into an assistant by training under 1% of parameters? |
| 6. Preference tuning | How do you teach a model what not to do using RLHF and DPO? |
| 7. GLM-5 case study | What does a full seven-stage recipe look like in a real model? |

## 1. The big picture: seven stages of LLM training

In earlier NLP, every task required its own model: one for spam, one for sentiment, one for translation. Each was trained from scratch, which was expensive and prevented knowledge sharing.

Modern LLMs rely on *transfer learning*. A model learns language patterns once during **pre-training** on massive text corpora, then its behaviour is shaped during **post-training** with far less but much cleaner data.

```mermaid
flowchart LR
  A["1. Pre-training<br>trillions of tokens"] --> B["2. Mid-training<br>code & reasoning"] --> C["3. Long-context<br>4K → 128K+"] --> D["4. SFT<br>instruction → answer"] --> E["5. Preference<br>RLHF / DPO"] --> F["6. RL Reasoning<br>verifiable reward"] --> G["7. On-policy<br>distillation"]
```

| Stage | Goal | Data type | Data scale (Literature) | Objective |
|---|---|---|---|---|
| 1. Pre-training | Learn language and code patterns | Web, code, books, papers | Trillions to tens of trillions of tokens | Next-token prediction, all tokens |
| 2. Mid-training | Sharpen target capabilities | High-quality code, math, reasoning | Hundreds of billions to ±1 trillion tokens | Next-token prediction |
| 3. Long-context | Use distant information | Full long documents and synthetic data | Hundreds of billions of tokens | Next-token prediction + RoPE scaling |
| 4. SFT | Act like an assistant | Instruction and answer pairs | Hundreds to millions of examples | Next-token prediction, answer tokens only |
| 5. Preference tuning | Align with human preferences | Winning vs losing answer pairs | Tens to hundreds of thousands of pairs | Reward model + RL, or DPO |
| 6. RL reasoning | Solve problems step by step | Problems with verifiable answers | Tens of thousands of verified problems | Automated rule rewards (e.g. GRPO) |
| 7. On-policy distillation | Transfer teacher skill, prevent forgetting | Model's own rollouts | Diverse cross-domain prompts | Per-token teacher-student probability gap |

The last two stages (RL reasoning and on-policy distillation) are covered in detail on the [Reinforcement learning for LLMs](rl.md) page.

## 2. Pre-training: teacher forcing, cross-entropy, and BPB

The pre-training objective is *next-token prediction*: given a prefix of text, the model predicts the next token at every position.

### Teacher forcing and exposure bias

During training, the input for the next position is always the ground-truth token from the text, never the model's own previous guess. This is called **teacher forcing**. Because every target token is known upfront, predictions for all positions run in parallel in one large matrix multiplication on the GPU. The causal mask ([Module 2A](../lab/modul2a.md)) keeps each token looking only to the left so it cannot peek ahead.

The downside shows up at *inference* time. When answering a user, there is no ground-truth text: each token the model generates becomes the input for the next step. If the model slips on one token, errors can compound. This train-test gap is called *exposure bias*, and it is only addressed by *on-policy* methods in stages 5 through 7.

### Cross-entropy loss and bits-per-byte (BPB)

Cross-entropy loss comes from one simple goal: find parameters \(\theta\) that make the training text as likely as possible under the model. The probability of a sentence is the product of each token's probability. For numerical stability, taking logs turns products into sums, multiplying by minus 1 turns it into a loss to minimize, and dividing by sequence length \(T\) normalizes by length:

$$L_\text{CE}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Worked example (Formula): if the model assigns probability 0.5 to the true token, its loss contribution is \(-\ln(0.5) = 0.69\). If probability rises to 0.9, loss drops to 0.11. Loss also connects directly to perplexity: \(\text{perplexity} = e^{L_\text{CE}}\). A loss of 2.0 means a perplexity of about 7.4, meaning the model is on average choosing among roughly ±7 tokens.

Per-token loss has a catch: it depends on the tokenizer. A word-level tokenizer produces fewer tokens than a character-level one, so each token is harder to guess and per-token loss looks larger.

To compare models with different tokenizers fairly, we use **bits-per-byte (BPB)**:

$$\text{BPB} = L_\text{CE} \times \frac{1}{\ln 2} \times \frac{T}{B}$$

where \(T\) is the token count and \(B\) is the UTF-8 byte count. Worked example (Formula): a 1,000-byte text split into 250 tokens with loss 5.10 gives \(\text{BPB} = 5.10 \times 1.443 \times 0.25 = 1.84\) bits per byte. This is the primary metric used across all Lab pages ([Module 1](../lab/modul1.md) through [Module 7](../lab/modul7.md)).

## 3. Data mixture, document packing, and model collapse

Model size is not the only driver of quality. At scale, data composition and filtering often make a bigger difference than tweaking architectural details.

### Data mixture and repetition limits

Modern pre-training corpora usually combine three source groups (Literature, CME295 L3):

| Source | Main contents | Curation approach |
|---|---|---|
| Web | Web archives such as Common Crawl | Filtered with heuristics and quality classifiers; often only ±1% of raw data survives |
| Code | Public repositories such as GitHub | Special attention to low-resource programming languages; code underpins reasoning and agents |
| Reasoning | Books, scientific papers, math and science forums | Structured texts with long logical chains are prioritized |

To isolate data quality from architecture, the **DataComp-LM** framework fixes the exact model recipe, swaps only the dataset, and evaluates across 53 tasks (Literature, Li et al. 2024). To pick mixture ratios, teams typically train many small models on different blends before committing to a large run.

What if data is limited? Muennighoff et al. (2023) found that repeating data up to ±4 epochs still improves quality without sharp degradation (Literature). On large corpora, general data is usually seen about 1 time, while high-scoring slices identified by classifiers can be repeated more often.

### Document packing

A model takes fixed-length input blocks, such as 4,096 tokens. How documents are arranged into those blocks changes by stage:

```mermaid
flowchart TB
  subgraph P1["Pre-training: chunk-and-concatenate"]
    A1["Doc A (full)"] --- A2["Doc B (part 1)"]
    A3["Doc B (part 2)"] --- A4["Doc C (full)"]
  end
  subgraph P2["Mid-training: best-fit packing"]
    B1["Doc A (whole)"] --- B2["Doc D (whole)"] --- B3["padding"]
  end
```

In **pre-training**, documents are concatenated and sliced to the exact context window (*chunk-and-concatenate*). Slots are 100% full with no padding, even if documents get split mid-way. In **mid-training**, **best-fit packing** places whole documents into slots where they fit and fills any small remainder with padding so long reasoning chains stay intact.

### Model collapse

**Model collapse** is the loss of diversity and quality when models are trained repeatedly on text generated by earlier models. Think of photocopying a photocopy over and over: rare details vanish first, and outputs collapse onto repetitive phrasing.

Three causes drive it: finite samples drop rare *long-tail* cases, imperfect models drift from the true distribution, and stylistic quirks of the source model get amplified. Countermeasures include layered filtering (heuristics and classifiers), *quality bucketing* (grouping documents by quality score and controlling each bucket's share), and mixing in human-written data.

## 4. Mid-training, long-context, and knowledge cutoff

### Mid-training

Mid-training still uses next-token prediction over all tokens, but ramps up the share of high-quality data (code, math, and long texts). It differs from SFT in both data format and goal:

| Aspect | Mid-training | SFT |
|---|---|---|
| Data format | Whole text documents | Instruction and answer pairs |
| Loss computed on | All tokens | Answer tokens only |
| What changes | Domain knowledge and skills | How the model responds |

### Long-context training

Pre-training usually uses a relatively short context (such as 4,096 tokens) to save compute, because attention scales quadratically with sequence length ([Module 3](../lab/modul3.md)). Yet at inference time, users may pass an entire codebase or a long book.

If a RoPE model suddenly sees text longer than its training length, rotation angles fall outside its familiar range and quality collapses. As shown in [Module 2B](../lab/modul2b.md), **YaRN** compresses RoPE rotation frequencies so long distances stay inside familiar angles. After adjusting RoPE, context length is raised in stages (*curriculum learning*), such as 4K → 32K → 128K, using naturally long documents (whole books or linked *issues* and *pull requests*) plus synthetic data that plants facts to be recalled far downstream.

### Knowledge cutoff

Knowledge baked into model weights freezes at the last date of its training data (**knowledge cutoff**). Moreover, a model right out of pre-training and mid-training does not yet know how to answer questions. Asked *"Can I put my teddy bear in the washer?"*, it tends to keep writing like an encyclopedia (*"Teddy bears are often made of materials like polyester..."*) instead of answering directly.

## 5. Supervised fine-tuning (SFT) and LoRA

**SFT** turns a text completer into an assistant. Its data consists of instruction \(x\) and ideal answer \(y\) pairs, ranging from hundreds of examples for a narrow task to millions for a general assistant.

The objective is still next-token prediction, but **loss is computed only on answer tokens** (*loss masking*). The prompt acts purely as context:

$$L_\text{SFT}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})$$

The reason is practical: we want the model to learn how to write answers, not how to rewrite user prompts. Small example (Formula): for a 5-token prompt and a 4-token answer, only the last 4 tokens contribute gradients; the 5 prompt tokens are masked out.

### LoRA and QLoRA

Updating every weight in a multi-billion-parameter model takes heavy memory and risks overwriting prior knowledge. **LoRA (Low-Rank Adaptation)** freezes the base weights \(W_0\) (size \(d \times k\)) and trains only two thin matrices \(B\) (\(d \times r\)) and \(A\) (\(r \times k\)) with rank \(r \ll \min(d, k)\):

$$W = W_0 + \frac{\alpha}{r} B A$$

Trainable parameters drop from \(d \cdot k\) to \(r \cdot (d + k)\).

Worked example (Formula): a single \(4,096 \times 4,096\) weight matrix holds 16,777,216 parameters. With \(r = 16\), LoRA trains only \(16 \times (4,096 + 4,096) = 131,072\) parameters, or **0.78%** of the original size. One shared base weight \(W_0\) can also serve many tasks simply by swapping tiny \(B, A\) adapters.

The original LoRA paper attached adapters only to attention projections. Recent guidance (*LoRA Without Regret*, Thinking Machines 2025) recommends attaching LoRA to FFN layers as well, where most parameters live, to match full fine-tuning more closely (Literature). On memory-constrained GPUs, **QLoRA** quantizes \(W_0\) to 4-bit and trains LoRA adapters on top.

<div class="viz" data-viz="packing-lora"></div>

!!! warning "Common pitfalls"
    Do not use SFT to inject fast-changing facts (such as schedules, prices, or regularly revised operating procedures). SFT is for shaping format, tone, and workflow; volatile facts belong in external retrieval (RAG).

## 6. Preference tuning: RLHF and DPO

SFT only supplies positive examples ("answer like this") and never negative signals ("do not answer like this"). An SFT model can produce polite, well-formatted replies that are still unhelpful or needlessly evasive.

**Preference tuning** closes this gap with preference data. Three collection formats exist:

| Format | How it is labelled | Notes |
|---|---|---|
| Pointwise | Each answer gets an absolute score (e.g. 1 to 5) | Hard to keep consistent across human raters |
| Pairwise | Compare two answers and pick the better one | Most widely used because comparison is much easier |
| Listwise | Rank several answers from best to worst | Richer signal, but more expensive to label |

### RLHF: two stages with a Reward Model

**RLHF (Reinforcement Learning from Human Feedback)** runs in two stages:

1. **Train a Reward Model (RM)**: a scorer that takes \((x, y)\) and outputs a single scalar \(r_\theta(x, y)\). It uses the **Bradley-Terry** model, where the probability that winning answer \(y_w\) beats losing answer \(y_l\) depends on their score gap through the sigmoid \(\sigma\):

$$L_\text{RM}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right) \right]$$

Worked example (Formula): if \(r(x, y_w) - r(x, y_l) = +2\), the loss is only 0.13 because the scorer is already right. If the gap is 0, the loss is 0.69 (uncertain). If the gap is \(-2\) (reversed), the loss jumps to 2.13 and strongly corrects the scorer.

2. **RL stage**: the LLM being trained (policy \(\pi_\theta\)) generates its own answers (*on-policy*), the frozen Reward Model scores them, and \(\pi_\theta\) updates while anchored by a **KL penalty** to a frozen reference model \(\pi_\text{ref}\) (the SFT checkpoint):

$$\max_\theta \; \mathbb{E}_{x, \hat{y} \sim \pi_\theta}\!\left[r(x, \hat{y})\right] - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref})$$

The KL penalty curbs **reward hacking**, where a model exploits quirks of the Reward Model (for instance writing bloated answers just because the scorer favours length).

### DPO: aligning without an RL loop

RLHF is complex because it requires a separate Reward Model and a sensitive RL loop. **DPO (Direct Preference Optimization)** replaces the explicit reward with an implicit one built from the policy-to-reference log-ratio, \(r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_\text{ref}(y \mid x)}\), and plugs it directly into the Bradley-Terry loss:

$$L_\text{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_\text{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_\text{ref}(y_l \mid x)}\right) \right]$$

Training then reduces to standard supervised learning. The full mathematical derivation from RLHF to DPO is covered on the [RL page](rl.md).

| Aspect | RLHF (PPO) | DPO |
|---|---|---|
| Training setup | Two stages (RM then RL) | Single stage (supervised learning) |
| Extra models in memory | Reward model, value model, reference | Reference model only |
| Answer source | Generated by the model itself (*on-policy*) | Fixed dataset (*off-policy*) |
| Cost and stability | Heavy, many hyperparameters | Lightweight and stable |

## 7. Full recipe case study: GLM-5

To see all stages working together, CME295 walks through the technical report of the open-weight model **GLM-5** (Literature, CME295 L3):

| Stage | Recipe summary | Key scale |
|---|---|---|
| Pre-training | Web (Common Crawl, ±1% kept), Wikipedia + rare facts, GitHub code, books/papers; chunk-and-concatenate | 18 trillion general tokens → 9 trillion code & reasoning tokens (27 trillion total, 4K context) |
| Mid-training | Long context (pull requests + issues, full books, synthetic data against context rot); best-fit packing | 1 trillion tokens @ 32K → 500 billion / 50 billion tokens @ 128K / 200K |
| SFT | General helpfulness, coding, and reasoning (wrapped in `<think>` tags before tool calls); loss on answers only | Far fewer tokens than pre-training |
| RL | Three tracks: Reasoning RL (verified math), Agentic RL (fixing failing code tests), and General RL | Multi-stage |
| Cross-stage distillation | Distillation against earlier checkpoints (after SFT and early RL) so prior skills are not forgotten | Preserves balance across capabilities |

One critical note from the lecture: even detailed technical reports rarely reveal every raw data filtering recipe. Small controlled experiments remain necessary when curating your own dataset.

## Summary

| Stage / concept | Core mechanism | Problem it solves |
|---|---|---|
| Pre-training + BPB | Teacher forcing & byte-normalized cross-entropy | Parallel language learning & fair comparison across tokenizers |
| Packing & data curation | Best-fit packing, quality classifiers, quality bucketing | Context efficiency & preventing model collapse |
| Mid-training & YaRN | High-value domain data + staged RoPE frequency scaling | Sharpening reasoning & extending the context window |
| SFT + LoRA | Answer-only loss masking + low-rank \(BA\) matrices | Turning a completer into an assistant at low cost |
| RLHF & DPO | Pairwise win-lose data + \(\pi_\text{ref}\) anchor | Adding negative signals & curbing unwanted replies |

## Exercises

??? question "1. A 2,000-byte text is tokenized into 500 tokens with cross-entropy loss 4.00. What is its BPB?"
    \(\text{BPB} = 4.00 \times (1 / \ln 2) \times (500 / 2,000) \approx 4.00 \times 1.443 \times 0.25 = 1.44\) bits per byte (Formula).

??? question "2. Why is SFT loss not computed on prompt tokens?"
    Because the goal is to teach the model to produce good answers given an instruction, not to imitate or rewrite user questions.

??? question "3. A 2,048 × 2,048 weight matrix uses LoRA with rank r = 8. What percentage of parameters are trained compared to the full matrix?"
    The full matrix has \(2,048 \times 2,048 = 4,194,304\) parameters. LoRA trains \(8 \times (2,048 + 2,048) = 32,768\) parameters, or about 0.78% (Formula).

??? question "4. What is the main difference between RLHF and DPO regarding where training answers come from?"
    RLHF is *on-policy* (the model generates its own answers during training and the Reward Model scores them), whereas DPO is *off-policy* (it learns only from fixed winning-losing pairs already stored in a dataset).

## References

- Stanford CME295, [course site](https://cme295.stanford.edu/), [Lecture 3: LLM Training](https://www.youtube.com/watch?v=S3bCDcJhz4s).
- Muennighoff et al. (2023). [Scaling Data-Constrained Language Models](https://arxiv.org/abs/2305.16264).
- Li et al. (2024). [DataComp-LM: In search of the next generation of training sets for language models](https://arxiv.org/abs/2406.11794).
- Peng et al. (2023). [YaRN: Efficient Context Window Extension of Large Language Models](https://arxiv.org/abs/2309.00071).
- Hu et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- Dettmers et al. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314).
- Ouyang et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155).
- Rafailov et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
- DeepSeek-AI (2025). [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948).
