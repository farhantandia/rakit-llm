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
| [7. GLM-5 case study](#7-full-training-pipeline-case-study-glm-5) | What does a full seven-stage training configuration look like in a real model? |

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

**Staged training** builds an LLM step by step, moving from raw text reading to assistant behaviour. It saves cost because one shared base model can be reused across many tasks (*transfer learning*).

In earlier NLP, every language task needed its own model: one for spam, one for sentiment, and one for translation. Today, the lifecycle splits into two broad phases across 3 main steps:

1. **Learn general language (pre-training):** the model reads trillions of tokens from web pages, code, and books to learn grammar and world knowledge.
2. **Strengthen domain skills and long context (mid-training & long-context):** the model reads high-value code, math, and full documents so it can handle long inputs.
3. **Shape assistant behaviour (post-training):** the model learns to answer instructions, match human preferences, and reason step by step.

```mermaid
flowchart LR
  A["1. Pre-training<br>trillions of tokens"] --> B["2. Mid-training<br>code & reasoning"] --> C["3. Long-context<br>4K → 128K+"] --> D["4. SFT<br>instruction → answer"] --> E["5. Preference<br>RLHF / DPO"] --> F["6. RL Reasoning<br>verifiable reward"] --> G["7. On-policy<br>distillation"]
```

| Stage | Goal | Data type | Data scale (Literature) | Objective |
|---|---|---|---|---|
| 1. Pre-training | Learn language and code patterns | Web, code, books, papers | Trillions to tens of trillions of tokens | Next-token prediction, all tokens |
| 2. Mid-training | Strengthen target domain skills | High-quality code, math, reasoning | Hundreds of billions to ±1 trillion tokens | Next-token prediction |
| 3. Long-context | Use distant information | Full long documents and synthetic data | Hundreds of billions of tokens | Next-token prediction + RoPE scaling |
| 4. SFT | Act like an assistant | Instruction and answer pairs | Hundreds to millions of examples | Next-token prediction, answer tokens only |
| 5. Preference tuning | Align with human preferences | Preferred vs less-preferred answer pairs | Tens to hundreds of thousands of pairs | Reward model + RL, or DPO |
| 6. RL reasoning | Solve problems step by step | Problems with verifiable answers | Tens of thousands of verified problems | Automated rule rewards (e.g. GRPO) |
| 7. On-policy distillation | Transfer teacher skill, prevent forgetting | Model's own rollouts | Diverse cross-domain prompts | Per-token teacher-student probability gap |

The last two stages (RL reasoning and on-policy distillation) are covered in detail on the [Reinforcement learning for LLMs](rl.md) page.

## 2. Pre-training: teacher forcing, cross-entropy, and BPB

Following the seven-stage map in Section 1, Section 2 enters the first stage: how a model learns next-token prediction during pre-training and how its errors are measured. **Pre-training** is the first training phase where the model performs one task: read a prefix of text and predict the next token. Repeating this task at every position across trillions of tokens teaches the model language patterns.

### Teacher forcing and exposure bias

**Teacher forcing** is a training method where the input for the next position always comes from the true text, not from the model's previous guess. This lets GPUs train every position in parallel, making training far faster.

Take a 5-word sentence: *"Indonesia's capital city is Jakarta"*. Here is how training runs step by step:

1. At position 1, the model reads *"Indonesia's"* and tries to guess *"capital"*.
2. At position 2, even if its previous guess was wrong, the model still receives the true text *"Indonesia's capital"* to guess *"city"*.
3. At positions 3 and 4, the same pattern holds: *"Indonesia's capital city"* predicts *"is"*, and *"Indonesia's capital city is"* predicts *"Jakarta"*.
4. Because the entire true sentence is known upfront, the GPU computes all four positions at once in one pass, while the *causal mask* ([Module 2A](../lab/modul2a.md)) keeps each position looking only to its left.

The catch appears during live use (*inference*). When answering a user, there is no ground-truth text. Every word the model predicts becomes the input for the next word.

If the model slips on one word, errors can snowball into the rest of the sentence. This mismatch between training and live use is called **exposure bias**. It is addressed later in stages 5 through 7 by *on-policy* methods (learning directly from answers the model generates itself).

### Cross-entropy loss and bits-per-byte (BPB)

**Cross-entropy loss** measures how far the model's guesses are from the true words. **Bits-per-byte (BPB)** normalizes that loss so models with different tokenizers can be compared fairly.

Here is how predicted probabilities become a loss score in 4 steps:

1. The model assigns a probability to the true word at each position, such as 0.5 or 0.9.
2. Sentence probability is the product of each word's probability. To prevent numbers from shrinking to zero and breaking floating-point precision, we take logs to turn products into sums.
3. We multiply by minus 1 so smaller numbers mean better guesses.
4. We divide by the token count \(T\) so longer texts do not automatically look worse.

$$L_\text{CE}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t})$$

Worked example (Formula): if the model gives probability 0.5 to the true token, its loss is \(-\ln(0.5) = 0.69\). When probability rises to 0.9, loss drops to 0.11. This connects directly to *perplexity* (\(\text{perplexity} = e^{L_\text{CE}}\)): a loss of 2.0 means a perplexity around 7.4, meaning the model is effectively torn among roughly ±7 word choices at each step.

However, per-token loss depends on the tokenizer. A word-level tokenizer produces fewer pieces than a character-level one, so each piece is harder to guess and its loss looks higher. To compare fairly, we divide total loss by the raw UTF-8 byte count (\(B\)) and convert to bits:

$$\text{BPB} = L_\text{CE} \times \frac{1}{\ln 2} \times \frac{T}{B}$$

Worked example (Formula): a 1,000-byte text split into 250 tokens with loss 5.10 gives \(\text{BPB} = 5.10 \times 1.443 \times 0.25 = 1.84\) bits per byte. This is the core metric used across all Lab pages ([Module 1](../lab/modul1.md) through [Module 7](../lab/modul7.md)).

## 3. Data mixture, document packing, and model collapse

Section 2 covered how per-token loss is computed. Section 3 moves on to the largest quality driver at scale: the composition and cleanliness of data fed into the model. **Data curation** is the process of selecting, filtering, and arranging text before training. At scale, data quality and composition often matter more than tweaking architecture details.

### Data mixture and repetition limits

**Data mixture** is the ratio of text sources (web, code, and books/science) inside a pre-training dataset. The right blend balances language fluency, reasoning, and coding ability.

Here is the step-by-step workflow for building a measured mixture:

1. Collect raw text from three main sources: web archives (Common Crawl), code repositories (GitHub), and reasoning texts (books, scientific papers).
2. Remove low-quality text with simple rules and quality *classifiers*; on web crawls, often only ±1% of raw data survives (Literature, CME295 Lecture 3).
3. Test several blend ratios on small models with an identical architecture and training setup, then measure their scores. The **DataComp-LM** framework uses this approach across 53 evaluation tasks (Literature, Li et al. 2024).
4. Once the best ratio is found, scale it up to the full model.

| Source | Main contents | Curation approach |
|---|---|---|
| Web | Web archives such as Common Crawl | Filtered with simple rules and quality classifiers; often only ±1% of raw data survives |
| Code | Public repositories such as GitHub | Rare programming languages get extra care; code builds logical thinking and agent skills |
| Reasoning | Books, scientific papers, math and science forums | Clean texts with long logical chains are prioritized |

When data is scarce, Muennighoff et al. (2023) found that repeating data up to ±4 epochs (1 epoch means 1 full pass through the dataset) still improves quality (Literature). On large corpora, general text is usually seen about 1 time, while top-scoring slices can be repeated more often.

### Document packing

**Document packing** arranges documents of varying lengths into fixed-size input blocks, such as 512 or 4,096 tokens. The goal is to avoid wasting GPU compute on empty filler (*padding*).

Suppose we have 3 articles of lengths 300, 400, and 200 tokens that must fit into 512-token blocks:

1. **Chunk-and-concatenate (pre-training):** join all three articles into 900 tokens, then slice at position 512. Block one holds all of Article 1 plus the first 212 tokens of Article 2; the rest of Article 2 continues in the next block alongside Article 3. Blocks stay 100% full with zero padding, even though Article 2 gets split mid-way.
2. **Best-fit packing (mid-training):** pair Article 1 (300 tokens) and Article 3 (200 tokens) into one block (500 tokens total, plus 12 tokens of padding). Article 2 (400 tokens) takes its own block. No document is cut mid-thought.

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

### Model collapse

**Model collapse** is the loss of language diversity and quality when new models are trained repeatedly on text generated by older models. As an analogy, photocopying a photocopy over and over erases fine details.

Here is how the decay unfolds step by step:

1. **Generation 0:** human datasets cover both common topics and rare edge cases (*long tail*).
2. **Generation 1:** a model trained on a finite sample under-represents rare cases and introduces its own stylistic quirks.
3. **Generation 2 and beyond:** when Generation 1 outputs become training data for the next model, rare cases vanish completely and phrasing collapses into repetition.

Countermeasures include layered filtering, *quality bucketing* (grouping documents by quality score and controlling each bucket's share), and always mixing in human-written text.

## 4. Mid-training, long-context, and knowledge cutoff

With pre-training data curated in Section 3, the model becomes fluent but still has two limits: specialized domain skills remain weak and the context window is short. Section 4 continues to mid-training and long-context training to address both limits before instruction tuning.

### Mid-training

**Mid-training** continues pre-training while sharply increasing the share of high-quality code, math, and long documents. Its goal is to strengthen specialized skills before shaping reply style in SFT.

The mechanics stay identical to pre-training (next-token prediction on every position); only the data blend shifts toward denser, cleaner material.

| Aspect | Mid-training | SFT |
|---|---|---|
| Data format | Whole text documents | Instruction and answer pairs |
| Loss computed on | All tokens | Answer tokens only |
| What changes | Domain knowledge and skills | How the model responds |

### Long-context training

**Long-context training** expands how much text the model can read at once, such as from 4,096 tokens to 128,000 tokens. Early pre-training stays short because attention cost grows quadratically with sequence length ([Module 3](../lab/modul3.md)).

Here is the step-by-step extension process:

1. Start from the short-context pre-trained model (such as 4K tokens).
2. Adjust RoPE rotation frequencies using **YaRN** ([Module 2B](../lab/modul2b.md)) so long distances fall inside rotation angles the model already recognizes.
3. Raise context length in stages (*curriculum learning*), such as 4K → 32K → 128K.
4. Train on naturally long documents (whole books or linked code threads) plus synthetic data that plants facts early so the model practices recalling them much later.

### Knowledge cutoff

**Knowledge cutoff** is the final date of the data included during training. Events after that date do not exist inside the model's weights.

Moreover, a model right out of pre-training and mid-training does not yet act like an assistant. Given *"Can I put my teddy bear in the washer?"*, it tends to continue like an encyclopedia (*"Teddy bears are often made of materials like polyester..."*) rather than answering yes or no.

## 5. Supervised fine-tuning (SFT) and LoRA

Section 4 produces a model that handles long text, yet it still cannot answer questions like an assistant. Section 5 continues to the stage that shapes assistant behaviour without heavy memory overhead. **Supervised fine-tuning (SFT)** trains a base model on pairs of instructions and good answers so it behaves like an assistant. Dataset size is much smaller than pre-training: hundreds of examples for a narrow task, or millions for a general assistant.

Here is how SFT works on one example with a 5-token question and a 4-token answer:

1. Concatenate the prompt \(x\) and ideal answer \(y\) into one 9-token sequence.
2. The model predicts the next token across all positions as usual.
3. Apply **loss masking**: the 5 question tokens are ignored in the error calculation, and only the 4 answer tokens send weight updates.
4. This teaches the model to write answers from instructions, not to rewrite user questions.

$$L_\text{SFT}(\theta) = -\frac{1}{|y|} \sum_{t=1}^{|y|} \log p_\theta(y_t \mid x, y_{<t})$$

### LoRA and QLoRA

**LoRA (Low-Rank Adaptation)** is a memory-saving fine-tuning method that freezes the model's original weights and trains only two small side matrices. It cuts GPU memory needs and protects prior knowledge.

Here is how it works in 3 steps:

1. Freeze the original weight matrix \(W_0\) (size \(d \times k\)) so neither gradients nor *optimizer states* (extra bookkeeping arrays kept by the weight-update algorithm that consume large memory) need to be stored for it.
2. Attach two thin matrices \(B\) (\(d \times r\)) and \(A\) (\(r \times k\)) with a very small width \(r\). As an analogy, instead of reprinting an entire book, we add revision notes only to the pages that need changes.
3. At forward pass, add the output of the frozen weights and the two thin matrices together, scaled by \(\alpha / r\) (where \(\alpha\) controls adapter strength).

$$W = W_0 + \frac{\alpha}{r} B A$$

Trainable parameters drop from \(d \cdot k\) to \(r \cdot (d + k)\). Worked example (Formula): one \(4,096 \times 4,096\) matrix holds 16,777,216 numbers. With \(r = 16\), LoRA trains only \(16 \times (4,096 + 4,096) = 131,072\) numbers, or **0.78%**. In addition, one shared base model \(W_0\) can serve many tasks by swapping tiny \(B, A\) adapter files.

The original LoRA paper attached adapters only to attention layers. Recent work (*LoRA Without Regret*, Thinking Machines 2025) shows stronger results when LoRA is also placed on FFN layers, where most parameters live (Literature). If GPU memory is still tight, **QLoRA** shrinks \(W_0\) to 4-bit and trains LoRA on top.

<div class="viz" data-viz="packing-lora"></div>

!!! warning "Common pitfalls"
    Do not use SFT to memorize fast-changing facts, such as schedules, prices, or regularly revised rules. Use SFT to shape tone, format, and workflow. Volatile facts belong in external document search (RAG).

## 6. Preference tuning: RLHF and DPO

Section 5 (SFT) shows the model examples of good replies, but never tells it which replies are bad. Section 6 fixes that gap through preference alignment. **Preference tuning** aligns model behaviour using comparisons of preferred and less-preferred answers. SFT only gives positive examples ("answer like this"), whereas this stage adds negative signals ("do not answer like this").

Preference data is collected in three formats:

| Format | How it is labelled | Notes |
|---|---|---|
| Pointwise | Each answer gets an absolute score (e.g. 1 to 5) | Hard to keep consistent across human raters |
| Pairwise | Compare two answers and pick the better one | Most widely used because comparison is much easier |
| Listwise | Rank several answers from best to worst | Richer signal, but labelling costs more |

### RLHF: two stages with a Reward Model

**RLHF (Reinforcement Learning from Human Feedback)** aligns a model by first training a scoring model, then using its scores to train the LLM. This automates human judgement across millions of generated replies.

Here is the process in 4 steps:

1. Collect pairs of a better answer (\(y_w\)) and a worse answer (\(y_l\)) for the same prompt \(x\).
2. Train a **Reward Model (RM)** with the **Bradley-Terry** formula so it scores \(r_\theta(x, y_w)\) higher than \(r_\theta(x, y_l)\).
3. Let the LLM being trained (\(\pi_\theta\)) write its own answers (*on-policy*), and grade them with the frozen Reward Model.
4. Update \(\pi_\theta\) to raise its scores while anchoring it with a **KL penalty** to its frozen SFT copy (\(\pi_\text{ref}\)).

The Reward Model training loss, where \(\sigma\) is the *sigmoid* function mapping a score gap to a probability between 0 and 1:

$$L_\text{RM}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(r_\theta(x, y_w) - r_\theta(x, y_l)\right) \right]$$

Worked example (Formula): if the score gap is \(+2\), the loss is just 0.13 because the scorer is already right. If the gap is 0, the loss is 0.69 (uncertain). If the gap is \(-2\) (reversed), the loss jumps to 2.13 and strongly corrects the weights.

The RL stage objective, where \(D_\text{KL}\) measures how far the new model's word choices drift from the initial SFT model and \(\beta\) controls how strictly that penalty is enforced:

$$\max_\theta \; \mathbb{E}_{x, \hat{y} \sim \pi_\theta}\!\left[r(x, \hat{y})\right] - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref})$$

The KL penalty curbs **reward hacking**, such as writing bloated replies just because the Reward Model favours long text even when the content goes in circles.

### DPO: aligning without an RL loop

**DPO (Direct Preference Optimization)** aligns a model directly from answer-comparison pairs without training a separate Reward Model or running an RL loop. It is much lighter and more stable than RLHF.

Here is how it works on one pair \((x, y_w, y_l)\):

1. Compute how much more the current model (\(\pi_\theta\)) prefers the better answer \(y_w\) over its original SFT copy (\(\pi_\text{ref}\)).
2. Compute the same probability ratio for the worse answer \(y_l\).
3. Update \(\pi_\theta\) to raise the ratio for \(y_w\) and lower the ratio for \(y_l\), plugged straight into the Bradley-Terry loss.

$$L_\text{DPO}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_\text{ref}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_\text{ref}(y_l \mid x)}\right) \right]$$

The full mathematical derivation from RLHF to DPO is on the [RL page](rl.md).

| Aspect | RLHF (PPO) | DPO |
|---|---|---|
| Training setup | Two stages (RM then RL) | Single stage (supervised learning) |
| Extra models in memory | Reward model, value model, reference | Reference model only |
| Answer source | Generated by the model itself (*on-policy*) | Fixed dataset (*off-policy*) |
| Cost and stability | Heavy, many hyperparameters | Lightweight and stable |

## 7. Full training pipeline case study: GLM-5

After covering each stage separately from Section 2 through Section 6, Section 7 connects all of them in one real open-weight model, **GLM-5** (Literature, CME295 Lecture 3). Training progresses sequentially from a 4K-token general corpus, extends to 200K tokens in mid-training, adds SFT and three RL tracks, and stabilizes prior skills via cross-stage distillation.

| Stage | Configuration summary | Key scale |
|---|---|---|
| Pre-training | Web (Common Crawl, ±1% kept), Wikipedia + rare facts, GitHub code, books/papers; chunk-and-concatenate | 18 trillion general tokens → 9 trillion code & reasoning tokens (27 trillion total, 4K context) |
| Mid-training | Long context (pull requests + issues, full books, synthetic data against context rot); best-fit packing | 1 trillion tokens @ 32K → 500 billion / 50 billion tokens @ 128K / 200K |
| SFT | General helpfulness, coding, and reasoning (wrapped in `<think>` tags before tool calls); loss on answers only | Far fewer tokens than pre-training |
| RL | Three tracks: Reasoning RL (verified math), Agentic RL (fixing failing code tests), and General RL | Multi-stage |
| Cross-stage distillation | Distillation against earlier checkpoints (after SFT and early RL) so prior skills are not forgotten | Preserves balance across capabilities |

Note that even detailed technical reports rarely reveal every raw data filtering detail. When curating your own dataset, small controlled experiments remain necessary.

## Summary

| Stage / concept | Core mechanism | Problem it solves |
|---|---|---|
| Pre-training + BPB | Teacher forcing & byte-normalized cross-entropy | Parallel language learning & fair comparison across tokenizers |
| Packing & data curation | Best-fit packing, quality classifiers, quality bucketing | Context efficiency & preventing model collapse |
| Mid-training & YaRN | High-value domain data + staged RoPE frequency scaling | Strengthening reasoning & extending the context window |
| SFT + LoRA | Answer-only loss masking + low-rank \(BA\) matrices | Turning a base model into an assistant at low cost |
| RLHF & DPO | Pairwise answer comparisons + \(\pi_\text{ref}\) anchor | Adding negative signals & curbing unwanted replies |

## Exercises

??? question "1. A 2,000-byte text is tokenized into 500 tokens with cross-entropy loss 4.00. What is its BPB?"
    \(\text{BPB} = 4.00 \times (1 / \ln 2) \times (500 / 2,000) \approx 4.00 \times 1.443 \times 0.25 = 1.44\) bits per byte (Formula).

??? question "2. Why is SFT loss not computed on prompt tokens?"
    Because we want the model to learn how to write answers from an instruction, not how to imitate or rewrite user questions.

??? question "3. A 2,048 × 2,048 weight matrix uses LoRA with rank r = 8. What percentage of parameters are trained compared to the full matrix?"
    The full matrix has \(2,048 \times 2,048 = 4,194,304\) parameters. LoRA trains \(8 \times (2,048 + 2,048) = 32,768\) parameters, or about 0.78% (Formula).

??? question "4. What is the main difference between RLHF and DPO regarding where training answers come from?"
    RLHF is *on-policy* (the model writes its own answers and the Reward Model grades them). By contrast, DPO is *off-policy* (the model only learns from fixed answer-comparison pairs already stored in a dataset).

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
