# Transformer & LLM foundations

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) [Lecture 1: Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds) and [Lecture 2: Large Language Models](https://www.youtube.com/watch?v=GaIeu3npx04), plus the papers they cite (listed under [References](#references)). All material is written independently without slide screenshots.

Why did the transformer replace nearly every earlier language processing method? What has changed since the transformer was first introduced in *Attention Is All You Need* (2017) through to modern LLMs? This page answers both from first principles. Topics with dedicated experiments are summarized here and linked to their lab modules.

## Quick glossary

These nine terms appear throughout this page:

| Term | Plain meaning |
|---|---|
| **NLP** (*Natural Language Processing*) | the field focused on training computers to understand and generate human language |
| **Token** | a text unit (word, word fragment, or punctuation) assigned an integer ID |
| **Vector / Embedding** | a list of numbers, like map coordinates, representing a token's meaning |
| **Self-attention** | the mechanism letting each word reference other words in a sentence to capture context |
| **Transformer** | the attention-based neural architecture behind nearly all modern LLMs |
| **Encoder & Decoder** | an *encoder* reads text as a whole; a *decoder* generates text one word at a time |
| **Parameters** | millions to billions of learned weight values stored inside the model |
| **Loss & Perplexity** | measures of prediction error; lower values indicate a stronger model |
| **Decoding** | how the model selects 1 next word from vocabulary probabilities |

Select any section below to jump directly to its explanation:

| Section | Question answered |
|---|---|
| [0. Starting from scratch](#0-starting-from-scratch-tokens-vectors-and-the-llm-flow) | What are tokens and vectors, and how does an LLM operate end to end? |
| [1. What is NLP](#1-what-is-nlp-and-how-do-we-measure-it) | What is NLP, what task types exist, and how are they measured? |
| [2. Before the transformer](#2-before-the-transformer-the-journey-from-words-to-vectors) | Why did earlier methods like one-hot, word2vec, and RNNs have limits? |
| [3. Self-attention](#3-self-attention-and-the-encoder-decoder-transformer) | How does a transformer connect every word simultaneously? |
| [4. Three model families](#4-three-model-families-encoder-decoder-encoder-only-decoder-only) | How do BERT and GPT differ, and why did GPT's design prevail? |
| [5. Scaling](#5-scaling-when-is-a-larger-model-worth-it) | When is a larger model worth its cost? |
| [6. Mixture of Experts](#6-mixture-of-experts-moe) | How can a model hold more parameters without raising compute per token? |
| [7. Modern components](#7-components-replaced-in-modern-llms) | Which components of the Transformer (2017) architecture have been updated? |
| [8. Decoding](#8-decoding-how-the-model-selects-the-next-word) | How does the model select one next word? |
| [9. Prompting](#9-prompting-and-the-context-window) | How much context actually improves output? |

## 0. Starting from scratch: tokens, vectors, and the LLM flow

Before covering history and equations, we establish three foundational concepts used across Rakit LLM: **tokens**, **vectors**, and the **LLM flow**.

### What is a token?

Computers cannot read letters directly. They process numbers only. Before processing, text is split into small units called **tokens**.

A token may be a whole word, part of a word, or punctuation. Each token receives an integer ID from the model's vocabulary. For example, `"machine learning"` may split into 3 tokens `["mach", "ine", " learning"]` with IDs `[142, 871, 305]`.

Why use word fragments (*subwords*)? Subwords keep the vocabulary compact while still allowing the model to process unfamiliar words. Building a tokenizer is covered in full in [Module 1 · Tokenizer](../lab/modul1.md).

### What is a vector (embedding)?

An integer ID alone carries no meaning. ID 871 is neither "greater" nor "closer" than ID 142. To represent word meaning, each ID is mapped to a **vector** (*embedding*).

A vector acts like coordinates on a meaning map. Below is a simplified 3-dimensional example (Estimate, illustrative example):

| Word | Living thing | Furry | Furniture |
|---|---:|---:|---:|
| cat | 0.95 | 0.90 | 0.02 |
| dog | 0.94 | 0.88 | 0.03 |
| table | 0.01 | 0.02 | 0.96 |

On this map, *cat* and *dog* lie close together because their coordinates align. Meanwhile, *table* sits in a distant region.

In a real LLM, each vector contains far more than 3 numbers. Typical sizes span hundreds to thousands of numbers (384 in our lab; 4,096 or more in large models). None of these values are hand-coded; the model learns them automatically during training.

### End-to-end LLM flow from input text to generated answer

```mermaid
flowchart TB
  subgraph S1[" "]
    direction LR
    A["1. Input text<br>(prompt)"] --> B["2. Tokenization<br>(integer IDs)"] --> C["3. Embedding<br>+ position (vectors)"]
  end
  subgraph S2[" "]
    direction LR
    D["4. Transformer blocks ×N<br>(Attention + FFN)"] --> E["5. Softmax<br>(vocab probabilities)"] --> F["6. Pick 1 token<br>then repeat"]
  end
  C --> D
  F -. "append to input" .-> A
```

Each time a prompt is submitted, the text moves through these 6 steps:

1. **Input text:** the user enters a prompt, such as `"The capital of Indonesia is"`.
2. **Tokenization:** the prompt is split into tokens and converted into integer IDs.
3. **Embedding + position:** each ID retrieves its meaning vector and receives a position marker.
4. **Transformer blocks (×N layers):** *attention* lets words exchange context. Next, *FFN* processes each word's vector further.
5. **Linear + Softmax:** the final word's vector becomes probabilities across the vocabulary (such as `"Jakarta"` 85%, `"Surabaya"` 3%).
6. **Decoding and loop:** the model selects 1 next word and appends it to the input. Steps 2 through 6 repeat until a stop token (`<eot>`) is produced.

With this end-to-end map established, parts 1 through 9 examine each component in sequence.

## 1. What is NLP and how do we measure it?

Everyday tools such as Google Translate, mobile spell-check, email spam filters, and AI assistants all belong to **NLP** (*Natural Language Processing*). In short, NLP is the field of training computers to understand and generate human language.

Most NLP tasks fall into three categories based on their output format:

| Category | Input → output | Everyday examples | Common metrics |
|---|---|---|---|
| Classification | text → 1 label | spam filter, sentiment analysis, language detection | accuracy, precision, recall, F1 |
| Per-token classification | text → a label per token | tagging names/cities (NER), parts of speech (POS) | precision/recall/F1 per token |
| Generation | text → text | translation, Q&A, summaries, writing code | BLEU, ROUGE, perplexity |

How is NLP model quality measured? Consider an **email spam filter**. Suppose 100 emails arrive, and 10 of them are actual spam.

The filter flags 8 emails as spam. Out of those, 6 are truly spam, while 2 are normal emails misclassified as spam. This yields two core metrics:

- **Precision:** out of 8 flagged emails, 6 were actual spam. Precision is 6/8 (75%).
- **Recall:** out of 10 actual spam emails, 6 were caught. Recall is 6/10 (60%).
- **F1:** the harmonic mean of both, preventing a model from scoring well by optimizing only one metric.

Why is *accuracy* alone insufficient? Suppose 99% of emails are normal and only 1% are spam. A filter that always predicts "not spam" achieves 99% accuracy while catching zero spam (Formula). Checking recall on the spam class immediately reveals the failure: 0%.

For text generation tasks such as translation, grading is harder because multiple outputs can be valid. BLEU and ROUGE compare model outputs against human references, which requires costly labeling. Full coverage is provided in [Evaluating LLMs and agents](evaluasi.md).

**Perplexity**, in contrast, requires no reference text. It measures the model's uncertainty on a text using its own predicted probabilities. Lower values are better. In the labs, we track its close counterparts: *loss* and *bits-per-byte* ([Module 2A](../lab/modul2a.md)).

## 2. Before the transformer: the journey from words to vectors

```mermaid
flowchart TB
  subgraph R1[" "]
    direction LR
    A["One-hot<br>no meaning links"] --> B["Word2vec 2013<br>no context"] --> C["RNN / LSTM<br>sequential read"]
  end
  subgraph R2[" "]
    direction LR
    D["Attention 2014<br>direct context access"] --> E["Transformer 2017<br>attention only"] --> F["LLM<br>transformer + scale"]
  end
  C --> D
```

Before the transformer appeared in 2017, researchers developed several generations of word representations. Understanding their limitations clarifies why the transformer was introduced.

### One-hot: every word sits at equal distance

The earliest approach was straightforward. For a vocabulary of V words, each word receives a length-V vector of 0 values with a single 1 at its index. With `[teddy, bear, soft, book]`, three example words become:

- `"teddy"` = `[1, 0, 0, 0]`
- `"bear"` = `[0, 1, 0, 0]`
- `"book"` = `[0, 0, 0, 1]`

The limitation appears as soon as a computer measures similarity between two words. The standard method multiplies matching positions and sums the products (*dot product*, the basis of *cosine similarity*). For any two distinct one-hot words, the 1 sits in different columns, so the sum is always `1×0 + 0×1 + 0×0 + 0×0 = 0` (Formula).

Geometrically, vectors whose dot product is 0 are orthogonal (forming a 90 degree angle). As a result, `"bear"` has 0 similarity to `"teddy"`, the exact same as its similarity to `"book"`. This representation encodes no meaning at all.

### Word2vec: learning word meaning

In 2013, Word2vec addressed this limitation by training a small neural network on a word-prediction task. Take the sentence `"The cat sleeps on the mat"`. Word2vec offers two training setups:

- **CBOW (*Continuous Bag of Words*):** given the surrounding words (`"The"`, `"cat"`, `"on"`, `"the"`, `"mat"`), the model predicts the missing middle word (`"sleeps"`).
- **Skip-gram:** the reverse setup. Given one center word (`"sleeps"`), the model predicts the surrounding context words (`"The"`, `"cat"`, `"on"`, `"the"`, `"mat"`).

Once training finishes, the hidden layer weights are kept rather than the predictions. Because words like `"cat"` and `"dog"` frequently appear in similar contexts (such as `"The ___ sleeps on the mat"`), the network automatically learns nearby weight vectors for both. Those weights become word *embeddings* of dimension d much smaller than the vocabulary size V.

The resulting vectors captured semantic relationships: `"king" − "man" + "woman"` lands closest to `"queen"` (Literature, Mikolov et al. 2013). Still, Word2vec retained two limits. Word order is ignored, and each word has only one fixed vector. `"bank"` of a river and a financial `"bank"` share the exact same vector.

### RNNs and LSTMs: order enters, but memory fades

To model word order, researchers used RNNs. An RNN reads one token at a time while updating a running summary (*hidden state*). LSTMs added a *cell state* so important signals persist longer.

On long sequences, gradients encounter numerical instability. During *backpropagation* across many steps, gradients are multiplied repeatedly. Multiplying 0.9 by itself 50 times shrinks it to ±0.005 (*vanishing gradient*), causing the model to lose early context. Multiplying 1.1 by itself 50 times grows to ±117 (*exploding gradient*) (Formula).

RNNs are also slow because execution is sequential. Each step waits for the prior step, preventing parallel execution on GPUs. **Attention** (Bahdanau et al. 2014) was added to give the decoder direct access to relevant input words.

## 3. Self-attention and the encoder-decoder transformer

Recall Word2vec's limitation: the vector for `"bank"` stays fixed regardless of whether the sentence discusses a river or finance. To disambiguate its meaning, `"bank"` must inspect the other words in the same sentence and update its vector from context. This mechanism of words exchanging context within one sentence is **self-attention**.

In 2017, *Attention Is All You Need* (Vaswani et al. 2017) removed recurrence entirely and built the **Transformer** purely from attention. To let each word exchange the right information, input embeddings X are projected into three roles via learned weight matrices (\(Q = XW_q\), \(K = XW_k\), and \(V = XW_v\)):

| Projection | Role | Search analogy |
|---|---|---|
| Query (Q) | belongs to the current word | "what context am I looking for?" |
| Key (K) | label on each word in the sentence | "what information do I offer?" |
| Value (V) | content carried by each word | "here is the information to retrieve if matched" |

Self-attention runs in three straightforward steps:

1. **Compute compatibility (\(QK^\top\)):** compare the current word's *Query* against every word's *Key*, forming an n × n score matrix. In *"walk by the river bank"*, the *Query* for `"bank"` matches strongly with the *Key* for `"river"`.
2. **Convert scores to percentage weights (softmax):** divide scores by \(\sqrt{d_k}\) so values stay well-scaled at large vector dimensions (preventing vanishing gradients), then apply softmax so weights sum to 1.
3. **Combine the information (\(\times V\)):** the updated vector for `"bank"` is a weighted sum of every word's *Value*, shifting its meaning toward *"river edge"*.

All three steps are summarized in a single equation:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

In practice, the Transformer runs this in parallel across h viewpoints (*multi-head attention*). One *head* can track subject-verb agreement while another tracks pronouns or modifiers. All *head* outputs are concatenated and projected back to `d_model`. A full worked example with 6 tokens is in [Module 2A](../lab/modul2a.md). Because the entire step is large matrix multiplication, GPUs process all words simultaneously rather than one by one as in an RNN.

<div class="viz" data-viz="attention"></div>

### The encoder-decoder architecture

The Transformer (2017) was originally designed to translate a sentence from one language to another. Like a human translator, it splits the job into two main parts:

- **Encoder (the reader):** reads the entire source sentence at once, left and right, to build a full contextual representation.
- **Decoder (the writer):** generates the translation one word at a time. It uses *masked self-attention* (attending only to already-written words on the left) and *cross-attention* (consulting the Encoder's output to focus on the most relevant source words).

```mermaid
flowchart LR
  subgraph ENC["Encoder ×N"]
    E1["Self-attention<br>both directions"] --> E2[FFN]
  end
  subgraph DEC["Decoder ×N"]
    D1["Masked self-attention<br>left only"] --> D2["Cross-attention<br>Q from decoder, K/V from encoder"] --> D3[FFN]
  end
  IN["Source sentence<br>+ position"] --> ENC
  OUT["Tokens generated so far<br>+ position"] --> DEC
  ENC -- "K, V" --> D2
  DEC --> L["Linear + softmax<br>next-token probabilities"]
```

| Component | Function |
|---|---|
| Encoder self-attention | all input tokens attend to each other, left and right |
| Decoder masked self-attention | each token attends only to itself and earlier tokens |
| Cross-attention | the decoder identifies relevant source tokens for the word being generated |
| FFN | per-token layer with a hidden width larger than `d_model` |
| Positional encoding | injects word order, as attention itself is order-agnostic |
| Linear + softmax | maps the final vector to probabilities over the vocabulary |

Translating `"A cute teddy bear is reading."` proceeds in six steps:

1. Tokenize the sentence and add start and end markers (`[BOS]`, `[EOS]`).
2. Convert each token to an embedding and add position (an n × `d_model` matrix).
3. The encoder (N layers) builds context-aware representations of the source sentence.
4. The decoder begins from `[BOS]`. It runs masked self-attention, cross-attention to the encoder, then FFN.
5. Linear + softmax produces probabilities for the first word. The selected word is fed back into the decoder.
6. Repeat steps 4–5 until the model emits `[EOS]`.

### Label smoothing

A sentence often admits several valid continuations, such as *"what a great day"*, *"lecture"*, or *"book"*. **Label smoothing** softens rigid one-hot targets. The target word receives \(1 - \varepsilon\), while \(\varepsilon / (V - 1)\) is distributed across the remaining words.

With 4 words and ε = 0.1, `[1, 0, 0, 0]` becomes `[0.9, 0.033, 0.033, 0.033]` (Formula). The model becomes less overconfident, and the transformer paper reports improved BLEU scores (Literature, Vaswani et al. 2017).

## 4. Three model families: encoder-decoder, encoder-only, decoder-only

From the 2017 architecture, language models branched into three families:

| Family | Parts used | How it works | Examples |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | text to text; input read in both directions | T5, mT5 |
| Encoder-only | encoder only | sentence vector mapped to a label | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder without cross-attention | all tasks framed as next-word prediction | GPT series, nearly all modern LLMs |

### BERT: reading context from both directions

BERT (Devlin et al. 2018) uses only the encoder. Because it attends left and right simultaneously, its representations are *bidirectional*. BERT uses a WordPiece tokenizer with ±30,000 tokens (Literature, BERT paper) and three special tokens:

| Token | Function |
|---|---|
| `[CLS]` | placed at the start; its final vector summarizes the sentence for classification |
| `[SEP]` | separates sentence A and B, and terminates the input |
| `[MASK]` | masks a token to be predicted during MLM training |

BERT's input embedding sums token, position, and segment (sentence A or B) embeddings. It trains on two self-supervised tasks derived automatically from raw text:

| Task | How it works |
|---|---|
| MLM (masked language modeling) | 15% of tokens selected: 80% set to `[MASK]`, 10% random word, 10% unchanged; model predicts the original |
| NSP (next sentence prediction) | two sentences (50% consecutive, 50% random); model predicts from `[CLS]` whether B follows A |

These figures come from the BERT paper (Literature). The 80/10/10 split prevents over-reliance on `[MASK]`, which never appears during fine-tuning. Standard sizes are BERT-base (12 layers, hidden 768, 12 heads, ±110 million parameters) and BERT-large (24 layers, hidden 1024, 16 heads, ±340 million parameters) (Literature, BERT paper).

BERT excels at understanding tasks such as sentiment classification. However, each task requires separate fine-tuning, and BERT is not designed to generate long text from scratch.

### GPT: unifying all tasks as next-word prediction

GPT adopts a simpler design: use only the decoder. All tasks are framed as text to text. Sentiment classification, for example, can be prompted as *"Is this sentence positive or negative? …"*. Fine-tuning remains useful, though no longer mandatory.

| Aspect | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention on input | both directions | causal (left only) |
| Attention on output | causal | causal |
| Input handling | via a separate encoder | one sequence shared with output |
| Suited for | source → target pairs | all tasks, including dialogue |

Decoder-only prevailed because of its simplicity. One sequence, one loss function, and clean scaling. Every lab in Rakit LLM uses decoder-only from [Module 2A](../lab/modul2a.md) onward.

## 5. Scaling: when is a larger model worth it?

In 2020, Kaplan et al. observed a consistent pattern. Loss decreases smoothly as parameters, data, and compute increase. Larger models also require fewer tokens to reach the same loss. This finding drove the expansion of large models during 2020–2022.

!!! note "FLOPs vs FLOPS"
    The difference lies in the case of the final letter. **FLOPs** (lowercase s) measures total floating-point operations. **FLOPS** (or FLOP/s) measures GPU speed in operations per second. Training a large LLM requires roughly \(10^{25}\) FLOPs (Literature, CME295 Lecture 2). Our lab GPU speed is measured in [Module 0](../lab/modul0.md).

Two years later, Hoffmann et al. (2022) examined a follow-up question. Under a fixed compute budget, is it better to enlarge the model or add more data? The findings showed both must scale together near **20 training tokens per parameter**.

The evidence was clear: Chinchilla (70B parameters, 1.4 trillion tokens) outperformed Gopher (280B parameters) at equal compute (Literature, Chinchilla paper). Many 2022 models were oversized relative to their data (*undertrained*).

Training compute can be estimated with:

$$C \approx 6 \times N \times D \text{ FLOPs}$$

Here N is parameters and D is tokens. A 1 billion parameter model at the Chinchilla point needs ±20 billion tokens. This costs roughly \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1.2 \times 10^{20}\) FLOPs (Formula).

One key caveat: Chinchilla optimizes **training** cost only. Smaller models are far more economical when serving millions of users. Many teams therefore train small models well beyond 20 tokens per parameter. This mini Chinchilla experiment is run directly in [Module 6](../lab/modul6.md).

## 6. Mixture of Experts (MoE)

For a mathematics question, consulting a math specialist is more efficient than consulting the entire faculty. **Mixture of Experts (MoE)** applies this principle: only a small subset of the network activates for each token. Total parameters can scale large while compute per token stays low.

| Type | How it works | Output |
|---|---|---|
| Dense MoE | all experts run; router only weights them | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | router selects top-k experts, skips the rest | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

Modern LLMs use *sparse MoE*. FFN layers are partitioned into experts, while attention remains shared. A router assigns each token's path and learns via backpropagation.

```mermaid
flowchart LR
  T[token] --> R{router}
  R -- "highest score" --> E2[expert 2]
  R -- "second score" --> E5[expert 5]
  R -. skipped .-> E1[expert 1]
  R -. skipped .-> E3[expert 3]
  S["shared expert<br>always on"]
  T --> S
  E2 --> SUM((Σ))
  E5 --> SUM
  S --> SUM
```

### Routing collapse and load-balancing loss

MoE carries one primary risk. An expert selected frequently early on receives more weight updates, improves faster, and gets selected even more. Most tokens then pile onto a single expert while others sit unused. This is **routing collapse**.

The remedy is a *load-balancing loss* that encourages the router to distribute tokens evenly (Literature, Switch Transformer):

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

N is the number of experts, \(f_i\) is the fraction of tokens routed to expert i, and \(P_i\) is the router's average probability for expert i. Below is the comparison for 4 experts (Formula):

| Condition | \(f\) and \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| even | 0.25 for every expert | 4 × (4 × 0.25 × 0.25) = 1 |
| collapsed onto one expert | 1 for expert 1, 0 for the rest | 4 × 1 = 4 |

Under collapse, the loss increases fourfold, pushing the router to rebalance traffic. Because top-k selection is discrete and non-differentiable, \(f_i\) is treated as a constant while gradients flow through \(P_i\). Routing collapse with and without this loss is measured in [Module 5](../lab/modul5.md).

### MoE design trends

- **Shared experts:** one or a few experts remain active on every token for general knowledge, allowing specialist experts to focus on specific patterns.
- **Fine-grained experts:** using many small experts rather than 8 or 16 large ones. DeepSeek-V3 uses 256 routed experts + 1 shared with 8 active per token (671B total parameters, 37B active) (Literature, DeepSeek-V3 paper). Kimi K2 uses 384 experts, ±1T total parameters with 32B active (Literature, Kimi K2 paper).
- Earlier designs such as Mixtral 8x7B used 8 experts with top-2 routing (Literature, Mixtral paper).

Because Chinchilla laws were derived for dense models, teams designing MoE architectures typically run small pilot sweeps to select expert counts.

## 7. Components replaced in modern LLMs

Compared to the 2017 transformer, four core components are almost always updated in modern LLMs:

| Component | Transformer 2017 | LLMs today | Covered in |
|---|---|---|---|
| Position | sinusoidal, added to embedding | RoPE, rotating Q and K in attention | [Module 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Module 3](../lab/modul3.md) |
| Normalization | post-norm + LayerNorm | pre-norm + RMSNorm | [Module 4](../lab/modul4.md) |
| FFN | dense | dense or MoE | [Module 5](../lab/modul5.md) |

**Position.** Self-attention has no inherent notion of order, so position must be injected. The older approach added position at the input layer, carrying it into FFNs that do not require it. **RoPE** operates directly inside attention so scores depend on token distance. Four position methods and YaRN context extension are evaluated in [Module 2B](../lab/modul2b.md).

**Attention.** *Sliding window* restricts each token to the last w tokens only. Cost drops from O(n²) to O(n·w), while effective reach stays wide across stacked layers. Mistral 7B (32 layers, 4,096 window) theoretically reaches 32 × 4,096 = 131,072 tokens (Literature and Formula, Mistral 7B paper). Gemma 2 alternates local (window 4,096) and global layers (Literature, Gemma 2 paper). GQA and MQA shrink the KV cache by sharing keys/values across heads. All are measured in [Module 3](../lab/modul3.md).

**Normalization.** Two primary choices apply: placement within the block and the normalization formula.

| | Post-norm (2017) | Pre-norm (today) |
|---|---|---|
| Formula | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Residual path | normalized | passes cleanly |
| Effect | gradients stall; deep models are hard to stabilize | gradients flow smoothly; training is more stable |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

LayerNorm computes the mean and uses two parameters (γ and β). RMSNorm omits the mean and uses only γ, making it lighter with comparable quality. Full tests of pre-norm, post-norm, and RMSNorm are in [Module 4](../lab/modul4.md).

## 8. Decoding: how the model selects the next word

At the top of the decoder, the final vector is projected into raw scores (*logits*) for each word in the vocabulary. Softmax converts them into probabilities. A **decoding** strategy determines how 1 word is chosen from those probabilities:

| Strategy | How it works | Behaviour |
|---|---|---|
| Greedy | always selects the highest probability | deterministic; optimal per step, not always best for the full sentence |
| Beam search | tracks the k best paths simultaneously | deterministic, higher compute cost |
| Top-k sampling | samples randomly from the top k candidates | varied |
| Top-p (nucleus) sampling | keeps the smallest set with cumulative probability ≥ p | varied; candidate count adapts to distribution shape |

Consider probabilities `[0.5, 0.2, 0.15, 0.1, 0.05]` (Formula). Top-k with k = 2 always selects from the top 2 words. Top-p with p = 0.8 keeps 3 words, as 0.5 + 0.2 + 0.15 = 0.85 is the first sum exceeding 0.8. When the distribution is flatter, top-p automatically includes more candidates.

### Temperature

The sharpness of the probability distribution can also be controlled with **temperature (T)**:

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

Below is its effect on three logits `[2, 1, 0]` (Formula):

| T | Probabilities | Behaviour |
|---|---|---|
| 0.5 | 0.867 · 0.117 · 0.016 | sharp, close to greedy |
| 1 | 0.665 · 0.245 · 0.090 | standard softmax |
| 2 | 0.506 · 0.307 · 0.186 | flat, more random |

Use the Greedy, Top-k, Top-p controls and Temperature slider below to inspect which candidates are kept and which are filtered out:

<div class="viz" data-viz="decoding"></div>

Tasks requiring consistent output (such as summarization) use a low T. In our lab, the mini GPT uses T = 0.8 and top-k 50 ([Module 2A](../lab/modul2a.md)).

### Why T = 0 is not always deterministic

In theory, identical input with T = 0 should always yield identical output. On production servers, however, requests are batched together with other users.

Computer floating-point addition is not associative. In float64, \((10^{20} + 1) - 10^{20} = 0\), although the exact value is 1 (Formula). Varying batch sizes change the summation order on the GPU, which can tip close scores. Thinking Machines Lab (2025) identifies non-*batch-invariant* GPU kernels as the root cause.

### Guided decoding

Prompting *"reply in JSON"* usually works, but does not guarantee 100% validity. **Guided decoding** restricts legal tokens at each step according to a format grammar. For example, locking the first character to `{` ensures valid output structure.

## 9. Prompting and the context window

The *context window* includes every token the model reads when predicting the next word. It covers both the prompt and the output generated so far. Large models today accept roughly 1 million input tokens and generate around 100 thousand output tokens (Literature, CME295 Lecture 2).

Quick rules of thumb for English text (Estimate, CME295 Lecture 2):

| Rule of thumb | Value |
|---|---|
| 1 token | ±0.75 words |
| 1 page | ±400 words ≈ 500 tokens |
| 10,000 tokens | one technical report |
| 100,000 tokens | one book |

Indonesian text generally requires more tokens per word. Exact comparisons across tokenizers are measured in [Module 1](../lab/modul1.md).

**Context rot.** Longer context does not automatically improve quality. As context fills, locating a single specific fact becomes harder. In *needle in a haystack* tests, recall drops at long contexts, especially when the fact sits near the middle (Literature, CME295 Lecture 2). Consequently, methods such as [RAG](agents.md) retrieve only the relevant passages.

| Technique | How it works | Note |
|---|---|---|
| Zero-shot | ask directly without examples | lowest token cost |
| Few-shot (in-context learning) | include a few Q&A examples in the prompt | adds tokens; rarely needed when instructions are clear |
| Chain of thought | instruct the model to write reasoning steps first | improves accuracy; leads into [reasoning models](rl.md) |
| Self-consistency | generate multiple reasoning paths and take the majority vote | more stable, higher token cost |

## Summary: the modern LLM recipe

| Layer | Common choice | Reason |
|---|---|---|
| Tokenizer | subword (BPE), large vocabulary | balances unknown words and sequence length |
| Architecture | decoder-only | simple; all tasks become text to text |
| Position | RoPE | operates in attention, distance-aware, no extra parameters |
| Attention | GQA + mix of sliding window and global | smaller KV cache, lower cost |
| Normalization | pre-norm + RMSNorm | stable gradients and light computation |
| FFN | dense or MoE | MoE scales parameters while keeping per-token compute low |
| Training | ±20 tokens per parameter, or more for economical inference | compute-optimal |
| Decoding | sampling (temperature, top-p), guided decoding for strict formats | flexible yet controlled |

This complete modern recipe is assembled and compared against GPT-2 in [Module 7 · Wrap-up](../lab/modul7.md). To explore subsequent stages such as mid-training, SFT, LoRA, and alignment, continue to [Staged training](training.md).

## Self-check

??? question "1. Why is the cosine similarity of two one-hot words always 0?"
    Two distinct one-hot vectors place their 1 in different positions, so their dot product is 0. Cosine similarity divides the dot product by both vector lengths, yielding 0 as well. Every word sits at equal distance.

??? question "2. Without dividing by √d_k, what happens to softmax when the head dimension is large?"
    The dot product of two random vectors grows with dimension, widening the score range. Softmax over overly wide scores approaches one-hot: nearly all weight falls on one token and other gradients approach zero. Dividing by √d_k keeps scores well-scaled.

??? question "3. A 7 billion parameter model: how many training tokens at the Chinchilla point, and how many FLOPs?"
    About 20 × 7 × 10⁹ = 1.4 × 10¹¹ tokens. The cost is 6 × 7 × 10⁹ × 1.4 × 10¹¹ ≈ 5.9 × 10²¹ FLOPs.

??? question "4. In MoE, why does the load-balancing loss send gradients through P_i rather than f_i?"
    \(f_i\) comes from top-k selection, which is discrete and non-differentiable. \(P_i\) is the average router softmax probability, which is differentiable, so gradients flow through \(P_i\).

??? question "5. Token probabilities [0.6, 0.3, 0.1]. How many candidates does top-p with p = 0.8 use?"
    Two candidates: 0.6 does not reach 0.8, while 0.6 + 0.3 = 0.9 exceeds it.

## References

- Stanford CME295, [course site](https://cme295.stanford.edu/); [Lecture 1](https://www.youtube.com/watch?v=Ub3GoFaUcds), [Lecture 2](https://www.youtube.com/watch?v=GaIeu3npx04).
- Mikolov et al. (2013). [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781).
- Bahdanau et al. (2014). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473).
- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
- Devlin et al. (2018). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://arxiv.org/abs/1810.04805).
- Raffel et al. (2019). [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer (T5)](https://arxiv.org/abs/1910.10683).
- Kaplan et al. (2020). [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361).
- Hoffmann et al. (2022). [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556).
- Shazeer et al. (2017). [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538).
- Fedus et al. (2021). [Switch Transformers](https://arxiv.org/abs/2101.03961).
- Jiang et al. (2024). [Mixtral of Experts](https://arxiv.org/abs/2401.04088).
- DeepSeek-AI (2024). [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437).
- Kimi Team (2025). [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534).
- Su et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864).
- Press et al. (2021). [Train Short, Test Long: Attention with Linear Biases (ALiBi)](https://arxiv.org/abs/2108.12409).
- Beltagy et al. (2020). [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150).
- Jiang et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825).
- Gemma Team (2024). [Gemma 2: Improving Open Language Models at a Practical Size](https://arxiv.org/abs/2408.00118).
- Shazeer (2019). [Fast Transformer Decoding: One Write-Head is All You Need (MQA)](https://arxiv.org/abs/1911.02150).
- Ainslie et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245).
- Xiong et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745).
- Zhang & Sennrich (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467).
- Holtzman et al. (2019). [The Curious Case of Neural Text Degeneration (top-p)](https://arxiv.org/abs/1904.09751).
- He, Thinking Machines Lab (2025). [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/).
- Brown et al. (2020). [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165).
- Wei et al. (2022). [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models](https://arxiv.org/abs/2201.11903).
- Wang et al. (2022). [Self-Consistency Improves Chain of Thought Reasoning in Language Models](https://arxiv.org/abs/2203.11171).
