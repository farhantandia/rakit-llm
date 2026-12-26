---
icon: lucide/layers
---

# Staged training

!!! info "Source"
    Material is based on [Stanford CME295](https://cme295.stanford.edu/) [Lecture 3: LLM Training](https://www.youtube.com/watch?v=S3bCDcJhz4s) and its cited papers (see [References](#references)).

In the Lab section ([Module 2A](../lab/modul2a.md) through [Module 7](../lab/modul7.md)), we trained a miniature language model on one job: predicting the next word on Wikipedia text. A model like that can continue sentences. However, it still cannot answer questions like an assistant.

This page explains how a base text-completion model becomes a working assistant. The process runs across seven sequential stages. We start by reading trillions of words, then teach the model how to answer, and finally align its behaviour.

Select any section below to jump directly to its explanation:

| Section | Question answered |
|---|---|
| [1. Seven training stages](#1-the-big-picture-seven-stages-of-llm-training) | Why is LLM training split into pre-training and post-training? |
| [2. Pre-training & BPB](#2-pre-training-teacher-forcing-cross-entropy-and-bpb) | How do we train next-word prediction, and what are cross-entropy and BPB for? |
| [3. Data, packing & collapse](#3-data-mixture-document-packing-and-model-collapse) | What data choices matter most, and what is the danger of AI-generated text? |
| [4. Mid-training & long context](#4-mid-training-long-context-and-knowledge-cutoff) | How do you sharpen skills and extend the context window? |
| [5. SFT and LoRA](#5-supervised-fine-tuning-sft-and-lora) | How do you train an assistant while updating under 1% of its weights? |
| [6. Preference tuning](#6-preference-tuning-rlhf-and-dpo) | How do you teach a model what not to say using RLHF and DPO? |
| [7. GLM-5 case study](#7-full-recipe-case-study-glm-5) | What does a full seven-stage recipe look like in a real model? |

## Quick glossary

The table below summarizes the key terms used on this page.

| Term | Plain-English meaning |
|---|---|
| **Pre-training** | The early stage where a model reads huge amounts of text to learn language and code patterns. |
| **Post-training** | The later stage using smaller, cleaner data so the model behaves like an assistant. |
| **Loss & BPB (Bits-per-Byte)** | A score for model mistakes; lower is better. BPB keeps scores fair across different tokenizers. |
| **Teacher forcing** | Training where the model always sees the true previous word, like a tutor fixing each wrong word right away. |
| **Document packing** | Arranging documents of different lengths into one fixed input block so little space is wasted. |
| **SFT (Supervised Fine-Tuning)** | Training on good question-and-answer examples so the model learns how to reply. |
| **LoRA (Low-Rank Adaptation)** | A memory-saving method that freezes old weights and trains tiny side notes instead. |
| **RLHF & DPO** | Two ways to align behaviour (Reinforcement Learning from Human Feedback and Direct Preference Optimization) using good-versus-bad answer comparisons. |

## 1. The big picture: seven stages of LLM training

In earlier NLP, every language task needed its own model. Teams built one model for spam, another for sentiment, and another for translation. Each was trained from scratch, which was costly and wasted shared knowledge.

Modern LLMs rely on *transfer learning*, carrying knowledge from one training run to many tasks. Think of a person who learns to read and write once in school. Once they can read, they only need brief training for a specific job.

This process splits into two broad phases. First is **pre-training**, where the model learns language patterns from massive text corpora. Second is **post-training**, where its behaviour is shaped using far less but much cleaner data.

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

During pre-training, the model has just one job: read a piece of text and guess the next token. This simple task repeats at every position across trillions of tokens.

### Teacher forcing and exposure bias

Picture a tutor who corrects every wrong word right away before the student reads the next one. In pre-training, this method is called **teacher forcing**. The input for the next position always comes from the true text, never from the model's own previous guess.

The payoff is huge. Because the entire true text is already known, the GPU computes guesses for all positions at once in one big step. The causal mask ([Module 2A](../lab/modul2a.md)) keeps each position looking only to its left so it cannot cheat.

The catch appears when real users talk to the model (*inference*). In live use, there is no answer key. Every word the model guesses becomes the input for the next word.

If the model slips on one word, that mistake can snowball into the rest of the sentence. This mismatch between training and live use is called *exposure bias*. It only gets fixed in stages 5 through 7 by *on-policy* methods.

### Cross-entropy loss and bits-per-byte (BPB)

How do we measure how good the model's guesses are? The goal is simple: we want the model to put the highest possible probability on the right word.

The probability of a sentence is the product of each word's probability. Multiplying many numbers below 1 quickly shrinks toward zero and breaks floating-point precision. So we take logarithms to turn multiplication into addition.

Next, we multiply by minus 1 so a smaller number means a better score. Finally, we divide by the token count \(T\) so longer texts do not look worse just for being long:

$$L_\text{CE}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Worked example (Formula): if the model gives probability 0.5 to the true token, the loss is \(-\ln(0.5) = 0.69\). When the model grows more confident at 0.9, the loss drops to 0.11.

This loss also maps straight to *perplexity*, defined as \(\text{perplexity} = e^{L_\text{CE}}\). A loss of 2.0 means a perplexity around 7.4. That means the model is effectively torn among roughly ±7 word choices at each step.

However, per-token loss has a trap. Its value depends heavily on how text is split (the tokenizer). A word-level tokenizer produces fewer pieces than a character-level one, so each piece is harder to guess and its loss looks higher.

To compare different tokenizers fairly, we use **bits-per-byte (BPB)**. We divide total loss by the raw UTF-8 byte count (\(B\)) and convert the units into bits:

$$\text{BPB} = L_\text{CE} \times \frac{1}{\ln 2} \times \frac{T}{B}$$

Worked example (Formula): a 1,000-byte text is split into 250 tokens with loss 5.10. Its BPB is \(5.10 \times 1.443 \times 0.25 = 1.84\) bits per byte. This is the core metric used across all Lab pages ([Module 1](../lab/modul1.md) through [Module 7](../lab/modul7.md)).

## 3. Data mixture, document packing, and model collapse

A bigger model is not automatically smarter. At scale, data choice and filtering often matter more than tweaking architecture details.

### Data mixture and repetition limits

Modern pre-training corpora usually blend three main sources (Literature, CME295 Lecture 3):

| Source | Main contents | Curation approach |
|---|---|---|
| Web | Web archives such as Common Crawl | Filtered with simple rules and quality classifiers; often only ±1% of raw data survives |
| Code | Public repositories such as GitHub | Rare programming languages get extra care; code builds logical thinking and agent skills |
| Reasoning | Books, scientific papers, math and science forums | Clean texts with long logical chains are prioritized |

How do teams know which data blend works best? The **DataComp-LM** framework keeps the exact same model recipe and swaps only the dataset. It then scores the result on 53 evaluation tasks (Literature, Li et al. 2024). In practice, teams train many small models on different ratios before scaling up the winner.

What if data is scarce? Muennighoff et al. (2023) found that repeating data up to ±4 epochs still improves model quality (Literature). On massive corpora, general text is usually seen about 1 time. High-scoring slices picked by classifiers can be repeated more often.

### Document packing

Models take fixed-length input blocks, such as 4,096 tokens. Yet documents come in all lengths. There are two ways to pack documents into those blocks:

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

In **pre-training**, documents are joined end-to-end and sliced to the exact context window (*chunk-and-concatenate*). Every slot stays 100% full with zero empty space (*padding*), even if a document gets cut in half.

In **mid-training**, teams switch to **best-fit packing**. Whole documents are placed into slots where they fit, and any small leftover gap gets padded. That keeps long reasoning chains intact from start to finish.

### Model collapse

Imagine photocopying a photocopy over and over. Soon the image blurs and fine details vanish. In LLMs, the same decay is called **model collapse**.

It happens when new models are trained repeatedly on text written by older models. Rare real-world cases disappear first. Over time, the model's vocabulary narrows and keeps repeating the same tired phrases.

Three things drive it: finite samples always miss rare cases, models always have small flaws, and quirks from the source model get copied forward. To prevent it, teams apply strict filtering, group documents by quality score (*quality bucketing*), and always mix in human-written text.

## 4. Mid-training, long-context, and knowledge cutoff

### Mid-training

In mid-training, the model still predicts the next token at every position. The difference is that the share of high-quality data (code, math, and long reading) jumps sharply.

This stage differs from SFT, which comes next:

| Aspect | Mid-training | SFT |
|---|---|---|
| Data format | Whole text documents | Instruction and answer pairs |
| Loss computed on | All tokens | Answer tokens only |
| What changes | Domain knowledge and skills | How the model responds |

### Long-context training

Pre-training deliberately uses short contexts, such as 4,096 tokens. The reason is cost: attention grows quadratically as text gets longer ([Module 3](../lab/modul3.md)). Yet in real use, people often want to feed in an entire codebase or a whole book.

If a RoPE model suddenly sees text far longer than its training length, it encounters rotation angles it has never seen. Quality drops right away.

We already tested the fix in [Module 2B](../lab/modul2b.md): **YaRN** compresses RoPE rotation frequencies so long distances land inside familiar angles. Next, context length is raised step by step (*curriculum learning*), such as 4K to 32K and then 128K. Training uses naturally long documents (whole books or linked code threads) plus synthetic data that plants facts early to be recalled much later.

### Knowledge cutoff

Everything stored inside model weights stops at the final date of its training data. That boundary is called the **knowledge cutoff**.

On top of that, a model right out of pre-training and mid-training does not yet know how to answer questions. Asked *"Can I put my teddy bear in the washer?"*, it will not simply say yes or no. It will continue like an encyclopedia article: *"Teddy bears are often made of materials like polyester..."*.

## 5. Supervised fine-tuning (SFT) and LoRA

The **SFT** stage turns a base model into a helpful assistant. Its data consists of instruction \(x\) and good answer \(y\) pairs. The dataset is much smaller than pre-training: hundreds of examples for a narrow task, or millions for a general assistant.

Training still predicts the next token. However, there is one key rule: **loss is computed only on answer tokens**. The question part is ignored in the error calculation (*loss masking*).

Small example (Formula): suppose we have a 5-token question and a 4-token answer. Only the 4 answer tokens send updates to the weights. Those five question tokens act purely as context, because we want the model to learn answering, not repeating questions.

$$L_\text{SFT}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})$$

### LoRA and QLoRA

Updating every weight in a multi-billion-parameter model takes huge GPU memory. It can also damage prior knowledge.

**LoRA (Low-Rank Adaptation)** takes a more efficient approach. The original weights \(W_0\) (size \(d \times k\)) stay completely frozen. Instead, we attach two thin matrices \(B\) (\(d \times r\)) and \(A\) (\(r \times k\)) with a very small width \(r\). As an analogy, instead of reprinting an entire book, we add revision notes only to the pages that need changes.

$$W = W_0 + \frac{\alpha}{r} B A$$

Trainable parameters drop from \(d \cdot k\) down to \(r \cdot (d + k)\).

Worked example (Formula): one \(4,096 \times 4,096\) weight matrix holds 16,777,216 numbers. With \(r = 16\), LoRA trains only \(16 \times (4,096 + 4,096) = 131,072\) numbers, or just **0.78%**. In addition, one shared base model \(W_0\) can serve many tasks by swapping tiny \(B, A\) adapter files.

The original LoRA paper attached adapters only to attention layers. Recent work (*LoRA Without Regret*, Thinking Machines 2025) shows stronger results when LoRA is also placed on FFN layers, where most parameters live (Literature). If GPU memory is still tight, **QLoRA** shrinks \(W_0\) to 4-bit and trains LoRA on top.

<div class="viz" data-viz="packing-lora"></div>

!!! warning "Common pitfalls"
    Do not use SFT to memorize fast-changing facts, such as schedules, prices, or regularly revised rules. Use SFT to shape tone, format, and workflow. Volatile facts belong in external document search (RAG).

## 6. Preference tuning: RLHF and DPO

SFT has one big blind spot. It only shows examples of good replies, never examples of bad ones. As a result, an SFT model can reply politely while still giving unhelpful or evasive answers.

**Preference tuning** fixes this by adding negative signals. Preference data comes in three formats:

| Format | How it is labelled | Notes |
|---|---|---|
| Pointwise | Each answer gets an absolute score (e.g. 1 to 5) | Hard to keep consistent across human raters |
| Pairwise | Compare two answers and pick the better one | Most widely used because comparison is much easier |
| Listwise | Rank several answers from best to worst | Richer signal, but labelling costs more |

### RLHF: two stages with a Reward Model

**RLHF (Reinforcement Learning from Human Feedback)** trains the model in two stages.

**Stage 1: Train a Reward Model (RM).** Humans cannot grade millions of model replies. So we train a scoring model of our own. It reads a prompt \(x\) and an answer \(y\), then outputs one number \(r_\theta(x, y)\).

Training uses the **Bradley-Terry** formula. The idea is simple: the wider the score gap between the winning answer (\(y_w\)) and losing answer (\(y_l\)), the more sure the scorer is that \(y_w\) is better.

$$L_\text{RM}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right) \right]$$

Worked example (Formula): if the score gap is \(+2\), the loss is just 0.13 because the scorer is already right. If the gap is 0, the loss is 0.69 (uncertain). If the gap is \(-2\) (backwards), the loss jumps to 2.13 and strongly corrects the weights.

**Stage 2: The RL stage.** Now our LLM (\(\pi_\theta\)) takes its turn to practice. It writes its own answers (*on-policy*), and the frozen Reward Model grades them.

One danger lurks here: the model can game the scorer (**reward hacking**). For instance, it might write bloated replies just because the Reward Model favours long text, even when the content goes in circles. To stop that, we add a **KL penalty** anchor so the model stays close to its original SFT copy (\(\pi_\text{ref}\)):

$$\max_\theta \; \mathbb{E}_{x, \hat{y} \sim \pi_\theta}\!\left[r(x, \hat{y})\right] - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref})$$

### DPO: aligning without an RL loop

RLHF is famously complex and costly because it needs a separate Reward Model and sensitive tuning. **DPO (Direct Preference Optimization)** takes a direct route.

Instead of training a separate Reward Model, DPO defines the score straight from how much more the current model prefers an answer over its original SFT copy: \(r_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_\text{ref}(y \mid x)}\). That score plugs right into the Bradley-Terry loss:

$$L_\text{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_\text{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_\text{ref}(y_l \mid x)}\right) \right]$$

Training then runs like plain supervised learning, with no RL loop. The full mathematical derivation from RLHF to DPO is on the [RL page](rl.md).

| Aspect | RLHF (PPO) | DPO |
|---|---|---|
| Training setup | Two stages (RM then RL) | Single stage (supervised learning) |
| Extra models in memory | Reward model, value model, reference | Reference model only |
| Answer source | Generated by the model itself (*on-policy*) | Fixed dataset (*off-policy*) |
| Cost and stability | Heavy, many hyperparameters | Lightweight and stable |

## 7. Full recipe case study: GLM-5

How do all seven stages fit together in one real model? CME295 walks through the technical report of the open-weight model **GLM-5** as a concrete example (Literature, CME295 Lecture 3):

| Stage | Recipe summary | Key scale |
|---|---|---|
| Pre-training | Web (Common Crawl, ±1% kept), Wikipedia + rare facts, GitHub code, books/papers; chunk-and-concatenate | 18 trillion general tokens → 9 trillion code & reasoning tokens (27 trillion total, 4K context) |
| Mid-training | Long context (pull requests + issues, full books, synthetic data against context rot); best-fit packing | 1 trillion tokens @ 32K → 500 billion / 50 billion tokens @ 128K / 200K |
| SFT | General helpfulness, coding, and reasoning (wrapped in `<think>` tags before tool calls); loss on answers only | Far fewer tokens than pre-training |
| RL | Three tracks: Reasoning RL (verified math), Agentic RL (fixing failing code tests), and General RL | Multi-stage |
| Cross-stage distillation | Distillation against earlier checkpoints (after SFT and early RL) so prior skills are not forgotten | Preserves balance across capabilities |

One key reminder from the lecture: even detailed technical reports never share every raw data filtering secret. When building your own dataset, small controlled experiments are still essential.

## Summary

| Stage / concept | Core mechanism | Problem it solves |
|---|---|---|
| Pre-training + BPB | Teacher forcing & byte-normalized cross-entropy | Parallel language learning & fair comparison across tokenizers |
| Packing & data curation | Best-fit packing, quality classifiers, quality bucketing | Context efficiency & preventing model collapse |
| Mid-training & YaRN | High-value domain data + staged RoPE frequency scaling | Sharpening reasoning & extending the context window |
| SFT + LoRA | Answer-only loss masking + low-rank \(BA\) matrices | Turning a base model into an assistant at low cost |
| RLHF & DPO | Pairwise win-lose data + \(\pi_\text{ref}\) anchor | Adding negative signals & curbing unwanted replies |

## Exercises

??? question "1. A 2,000-byte text is tokenized into 500 tokens with cross-entropy loss 4.00. What is its BPB?"
    \(\text{BPB} = 4.00 \times (1 / \ln 2) \times (500 / 2,000) \approx 4.00 \times 1.443 \times 0.25 = 1.44\) bits per byte (Formula).

??? question "2. Why is SFT loss not computed on prompt tokens?"
    Because we want the model to learn how to write answers from an instruction, not how to imitate or rewrite user questions.

??? question "3. A 2,048 × 2,048 weight matrix uses LoRA with rank r = 8. What percentage of parameters are trained compared to the full matrix?"
    The full matrix has \(2,048 \times 2,048 = 4,194,304\) parameters. LoRA trains \(8 \times (2,048 + 2,048) = 32,768\) parameters, or about 0.78% (Formula).

??? question "4. What is the main difference between RLHF and DPO regarding where training answers come from?"
    RLHF is *on-policy* (the model writes its own answers and the Reward Model grades them). By contrast, DPO is *off-policy* (the model only learns from fixed winning-losing pairs already stored in a dataset).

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
