# Transformer & LLM foundations

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) [Lecture 1: Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds) and [Lecture 2: Large Language Models](https://www.youtube.com/watch?v=GaIeu3npx04), plus the papers they cite (listed under [References](#references)). The text is written in our own words.

Why did the transformer replace almost every older language method? And what changed between the 2017 paper and today's LLMs? This page answers both from scratch. Topics that already have a lab are summarized here and linked straight to their module.

## Quick glossary

New to LLMs? Keep these 9 terms in mind before reading on:

| Term | Plain meaning |
|---|---|
| **NLP** (*Natural Language Processing*) | the field of teaching computers to understand and write human language |
| **Token** | a piece of text (word, word part, or punctuation) given an integer ID |
| **Vector / Embedding** | a list of numbers like map coordinates that captures a token's meaning |
| **Self-attention** | how each word "looks at" other words in the sentence to understand context |
| **Transformer** | the attention-based neural network architecture behind almost every modern LLM |
| **Encoder & Decoder** | an *encoder* reads text as a whole; a *decoder* writes text one word at a time |
| **Parameters** | millions to billions of learned weight numbers stored inside the model |
| **Loss & Perplexity** | measures of how often the model guesses wrong; lower is better |
| **Decoding** | how the model picks 1 next word from the vocabulary probabilities |

| Part | Question |
|---|---|
| 0. Starting from scratch | What are tokens and vectors, and how does an LLM work end to end? |
| 1. What is NLP | What is NLP, what tasks does it cover, and how do we measure it? |
| 2. Before the transformer | Why did older methods like one-hot, word2vec, and RNNs hit a wall? |
| 3. Self-attention | How does a transformer connect every word at once? |
| 4. Three model families | How do BERT and GPT differ, and why did GPT win? |
| 5. Scaling | When is a bigger model worth its cost? |
| 6. Mixture of Experts | How can a model grow huge while staying light to run? |
| 7. Modern components | Which pieces of the 2017 transformer have been replaced? |
| 8. Decoding | How does the model pick one next word? |
| 9. Prompting | How much context actually helps? |

## 0. Starting from scratch: tokens, vectors, and the LLM flow

Before we get into history and formulas, let's cover three basic ideas. They show up across this entire site: **tokens**, **vectors**, and the **LLM flow**.

### What is a token?

Computers cannot read letters. They only understand numbers. So before processing text, we slice it into small pieces called **tokens**.

One token can be a whole word, part of a word, or punctuation. Each token then gets an integer ID from the model's vocabulary. For example, `"machine learning"` might split into 3 tokens `["mach", "ine", " learning"]` with IDs `[142, 871, 305]`.

Why use word pieces (*subwords*)? It keeps the vocabulary small while still letting the model read brand-new words. Building a tokenizer is covered in full in [Module 1 · Tokenizer](../lab/modul1.md).

### What is a vector (embedding)?

An integer ID alone has no meaning. ID 871 is not "bigger" or "closer" than ID 142. So the model can understand word meaning, each ID turns into a **vector** (*embedding*).

Think of a vector as coordinates on a meaning map. Here is a tiny 3-dimensional example (Estimate, illustrative example):

| Word | Living thing | Furry | Furniture |
|---|---:|---:|---:|
| cat | 0.95 | 0.90 | 0.02 |
| dog | 0.94 | 0.88 | 0.03 |
| table | 0.01 | 0.02 | 0.96 |

On this map, *cat* and *dog* sit close together because their coordinates match. Meanwhile, *table* sits in a far corner.

In a real LLM, one vector is not just 3 numbers. It has hundreds to thousands of numbers (384 in our lab; 4,096 or more in large models). No human fills these numbers in; the model learns them during training.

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

Every time you send a prompt, the text moves through these 6 steps:

1. **Input text:** you type a prompt, such as `"The capital of Indonesia is"`.
2. **Tokenization:** the prompt is sliced into tokens and turned into integer IDs.
3. **Embedding + position:** each ID swaps for its meaning vector and gets a word-order tag.
4. **Transformer blocks (×N layers):** *attention* lets words share context with each other. Then *FFN* refines each word's vector further.
5. **Linear + Softmax:** the last word's vector turns into probabilities over the whole vocabulary (say `"Jakarta"` 85%, `"Surabaya"` 3%).
6. **Decoding and loop:** the model picks 1 next word and appends it to the input. Steps 2 through 6 then repeat until a stop token (`<eot>`) appears.

With this map in mind, parts 1 through 9 unpack each box one by one.

## 1. What is NLP and how do we measure it?

Ever used Google Translate, phone autocorrect, an email spam filter, or an AI chat? All of those are examples of **NLP** (*Natural Language Processing*). Simply put, NLP is the field of teaching computers to understand and write human language.

Almost every NLP task fits into three buckets based on its output:

| Category | Input → output | Everyday examples | Common metrics |
|---|---|---|---|
| Classification | text → 1 label | spam filter, sentiment check, language detection | accuracy, precision, recall, F1 |
| Per-token classification | text → a label per token | tagging names/cities (NER), parts of speech (POS) | precision/recall/F1 per token |
| Generation | text → text | translation, Q&A, summaries, writing code | BLEU, ROUGE, perplexity |

How do we measure if an NLP model is good? Take an **email spam filter**. Suppose 100 emails arrive, and 10 of them are real spam.

Our filter flags 8 emails as spam. It turns out 6 really are spam, while 2 are normal emails flagged by mistake. That gives us two key scores:

- **Precision:** out of 8 flagged emails, 6 were real spam. So precision is 6/8 (75%).
- **Recall:** out of 10 real spam emails, 6 were caught. So recall is 6/10 (60%).
- **F1:** combines both (harmonic mean) so you cannot cheat by raising only one of them.

Why not look at *accuracy* alone? Imagine 99% of emails are normal and only 1% are spam. A lazy filter that always says "not spam" gets 99% accuracy while catching zero spam (Formula). Check spam recall and it is exposed right away: 0%.

For writing tasks like translation, grading is harder because many answers can be right. BLEU and ROUGE compare model text against human references, which needs pricey labels. Full details are in [Evaluating LLMs and agents](evaluasi.md).

**Perplexity**, on the other hand, needs no reference text. It measures how "surprised" the model is by a sentence using its own probabilities. Lower is better. In the labs, we track its close cousins: *loss* and *bits-per-byte* ([Module 2A](../lab/modul2a.md)).

## 2. Before the transformer: the journey from words to vectors

```mermaid
flowchart TB
  subgraph R1[" "]
    direction LR
    A["One-hot<br>equal distance"] --> B["Word2vec 2013<br>no context"] --> C["RNN / LSTM<br>order, forgets far"]
  end
  subgraph R2[" "]
    direction LR
    D["Attention 2014<br>direct path"] --> E["Transformer 2017<br>attention only"] --> F["LLM<br>transformer + scale"]
  end
  C --> D
```

Before the transformer arrived in 2017, researchers tried several ways to turn words into numbers. Seeing where those older methods hit a wall explains why the transformer was invented.

### One-hot: every word looks like a stranger

The earliest idea was simple. With V words in a vocabulary, each word gets a vector of length V with all zeros and a single 1 at its slot. With `[teddy, bear, soft, book]`, `"bear"` becomes `[0, 1, 0, 0]`.

The catch is that two different one-hot vectors are always perpendicular. Their *cosine similarity* is always 0 (Formula). To the model, `"bear"` is just as far from `"teddy"` as it is from `"book"`.

### Word2vec: starting to learn word meaning

In 2013, Word2vec arrived with a simple word-guessing game. CBOW guesses the middle word from nearby words, while skip-gram does the reverse. We keep the hidden layer weights, not the guesses. Those weights become word vectors with size d much smaller than V.

The results were neat because meaning relationships emerged. The vector `"king" − "man" + "woman"` lands closest to `"queen"` (Literature, Mikolov et al. 2013). Still, Word2vec had two big limits. It ignored word order, and each word got only one fixed vector. So `"bank"` of a river and a savings `"bank"` shared the exact same vector.

### RNNs and LSTMs: order comes in, memory leaks out

To read word order, researchers used RNNs. An RNN reads one word at a time while carrying a short summary (*hidden state*). LSTMs added a *cell state* so key details could last longer.

Sadly, long sentences broke the gradients. During learning (*backpropagation*), gradients get multiplied over and over from back to front. Multiplying 0.9 by itself 50 times shrinks it to ±0.005 (*vanishing gradient*), making the model forget early words. Multiplying 1.1 by itself 50 times blows up to ±117 (*exploding gradient*) (Formula).

RNNs were also slow. Each word had to wait for the previous one, so GPUs could not run them in parallel. **Attention** (Bahdanau et al. 2014) patched this by giving the decoder a shortcut straight to relevant input words.

## 3. Self-attention and the encoder-decoder transformer

In 2017, *Attention Is All You Need* (Vaswani et al. 2017) dropped RNNs completely. They kept only attention. Inside **self-attention**, every word looks at all other words at once using three roles:

| Projection | Role | Analogy |
|---|---|---|
| Query (Q) | belongs to the current token | "what info am I looking for?" |
| Key (K) | belongs to each visible token | "what info do I offer?" |
| Value (V) | the actual content pulled in | "here is the info" |

All three come from multiplying embeddings X by weight matrices: \(Q = XW_q\), \(K = XW_k\), and \(V = XW_v\). Attention then runs in one formula:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

Multiplying \(QK^\top\) makes an n × n score table between all queries and keys. Row-wise softmax turns scores into weights summing to 1. Dividing by \(\sqrt{d_k}\) keeps scores from growing too large; without it, softmax gets too sharp and gradients shrink.

In practice, *multi-head attention* runs this h times in parallel from different angles. The outputs are joined and projected back to `d_model`. A full worked example with 6 tokens is in [Module 2A](../lab/modul2a.md). Because it is all large matrix math, GPUs process every token at once.

<div class="viz" data-viz="attention"></div>

### The encoder-decoder architecture

The 2017 transformer was built for translation. It uses two stacks: an encoder reads the source sentence, and a decoder writes the translation.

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
| Encoder self-attention | all input words see each other, left and right |
| Decoder masked self-attention | each word only sees itself and earlier words |
| Cross-attention | the decoder picks which source words matter for the word being written |
| FFN | per-token layer with a hidden size wider than `d_model` |
| Positional encoding | adds word order, since attention itself ignores order |
| Linear + softmax | turns the last vector into probabilities over the vocabulary |

When translating `"A cute teddy bear is reading."`, the flow runs like this:

1. Slice the sentence into tokens and add start and end tags (`[BOS]`, `[EOS]`).
2. Turn each token into an embedding and add position (an n × `d_model` matrix).
3. The encoder (N layers) turns the source sentence into context-aware vectors.
4. The decoder starts from `[BOS]`. It runs masked self-attention, cross-attention to the encoder, then FFN.
5. Linear + softmax outputs probabilities for the first word. The picked word goes back into the decoder.
6. Repeat steps 4–5 until the model emits `[EOS]`.

### Label smoothing

One sentence often has several valid next words, like *"what a great day"*, *"lecture"*, or *"book"*. **Label smoothing** softens rigid one-hot targets. The true word gets \(1 - \varepsilon\), and the rest splits \(\varepsilon / (V - 1)\) across other words.

With 4 words and ε = 0.1, `[1, 0, 0, 0]` becomes `[0.9, 0.033, 0.033, 0.033]` (Formula). The model gets less rigid, and the transformer paper reports higher BLEU scores (Literature, Vaswani et al. 2017).

## 4. Three model families: encoder-decoder, encoder-only, decoder-only

From the 2017 design, language models split into three families:

| Family | Parts used | How it works | Examples |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | text to text; input read both ways | T5, mT5 |
| Encoder-only | encoder only | sentence vector mapped to a label | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder without cross-attention | every task becomes next-word prediction | GPT series, almost all modern LLMs |

### BERT: reading context from both directions

BERT (Devlin et al. 2018) uses only the encoder. Because it looks left and right at once, it is called *bidirectional*. BERT uses a WordPiece tokenizer with ±30,000 tokens (Literature, BERT paper) and three special tokens:

| Token | Function |
|---|---|
| `[CLS]` | sits at the start; its final vector summarizes the sentence for classification |
| `[SEP]` | separates sentence A and B, and closes the input |
| `[MASK]` | hides a word to be guessed during MLM training |

BERT's input embedding adds token, position, and segment (sentence A or B) together. It trains on two tasks whose labels come automatically from raw text:

| Task | How it works |
|---|---|
| MLM (masked language modeling) | 15% of tokens picked: 80% set to `[MASK]`, 10% random word, 10% kept; model guesses the original |
| NSP (next sentence prediction) | two sentences (50% consecutive, 50% random); model guesses from `[CLS]` if B follows A |

These numbers come from the BERT paper (Literature). The 80/10/10 split stops the model from relying too much on `[MASK]`, which never shows up during fine-tuning. Standard sizes are BERT-base (12 layers, hidden 768, 12 heads, ±110 million parameters) and BERT-large (24 layers, hidden 1024, 16 heads, ±340 million parameters) (Literature, BERT paper).

BERT shines at understanding tasks like sentiment analysis. Still, each task needs its own fine-tuning, and BERT is not built to write long text from scratch.

### GPT: every task becomes "guess the next word"

GPT took a simpler path: use only the decoder. Every task becomes text to text. Want sentiment? Just prompt *"Is this sentence positive or negative? …"*. Fine-tuning still helps, but is no longer required.

| Aspect | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention on input | both directions | causal (left only) |
| Attention on output | causal | causal |
| Input handling | separate encoder | one sequence with output |
| Suited for | clear source → target pairs | every task, chat included |

Decoder-only won because it is the simplest. One sequence, one loss function, and easy to scale. Every lab on this site uses decoder-only from [Module 2A](../lab/modul2a.md) onward.

## 5. Scaling: when is a bigger model worth it?

In 2020, Kaplan et al. found a clean pattern. Loss drops smoothly as parameters, data, and compute grow. Bigger models also need fewer tokens to hit the same loss. That kicked off the race for giant models in 2020–2022.

!!! note "FLOPs vs FLOPS"
    Only the last letter's case differs. **FLOPs** (lowercase s) is total math operations done. **FLOPS** (or FLOP/s) is GPU speed in operations per second. Training a large LLM takes about \(10^{25}\) FLOPs (Literature, L2). Our lab GPU speed is measured in [Module 0](../lab/modul0.md).

Two years later, Hoffmann et al. (2022) asked a sharper question. With a fixed compute budget, should you grow the model or add data? Both must grow together around **20 training tokens per parameter**.

The proof was clear: Chinchilla (70B parameters, 1.4 trillion tokens) beat Gopher (280B parameters) on the same compute budget (Literature, Chinchilla paper). Many 2022 models were simply too big for their data (*undertrained*).

Training cost is roughly:

$$C \approx 6 \times N \times D \text{ FLOPs}$$

Here N is parameters and D is tokens. A 1 billion parameter model at the Chinchilla point needs ±20 billion tokens. That costs \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1.2 \times 10^{20}\) FLOPs (Formula).

One key note: Chinchilla only optimizes **training** cost. Small models are much cheaper when serving millions of users. So many teams train small models well past 20 tokens per parameter. We run this mini Chinchilla test in [Module 6](../lab/modul6.md).

## 6. Mixture of Experts (MoE)

For a math problem, you ask a math teacher. You do not call every teacher in school. **Mixture of Experts (MoE)** uses that same idea: only a small slice of the model wakes up for each token. Total parameters stay huge, yet compute per token stays light.

| Type | How it works | Output |
|---|---|---|
| Dense MoE | all experts run; router only weights them | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | router picks top-k experts, skips the rest | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

LLMs use *sparse MoE*. The FFN layers are split into experts, while attention stays shared. A router picks each token's path and learns via backpropagation.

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

MoE has one trap. An expert picked often early on gets more training, improves faster, and gets picked even more. Soon almost every token piles onto one expert while others sit idle. This is **routing collapse**.

The fix is a *load-balancing loss* that pushes the router to spread tokens evenly (Literature, Switch Transformer):

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

N is the number of experts, \(f_i\) is the share of tokens sent to expert i, and \(P_i\) is the router's average probability for expert i. Look at the gap with 4 experts (Formula):

| Condition | \(f\) and \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| even | 0.25 for every expert | 4 × (4 × 0.25 × 0.25) = 1 |
| collapsed onto one expert | 1 for expert 1, 0 for the rest | 4 × 1 = 4 |

During collapse, the loss jumps four times higher, nudging the router to spread out again. Because top-k selection cannot be differentiated, \(f_i\) acts as a constant and gradients flow through \(P_i\). We measure routing collapse with and without this loss in [Module 5](../lab/modul5.md).

### MoE design trends

- **Shared experts:** one or a few experts always stay on for common knowledge. Specialist experts can then focus on niche skills.
- **Fine-grained experts:** use many small experts instead of 8 or 16 big ones. DeepSeek-V3 uses 256 routed experts + 1 shared with 8 active per token (671B total parameters, 37B active) (Literature, DeepSeek-V3 paper). Kimi K2 uses 384 experts, ±1T total parameters with 32B active (Literature, Kimi K2 paper).
- Early designs like Mixtral 8x7B used 8 experts with top-2 (Literature, Mixtral paper).

Chinchilla laws were made for dense models. Teams building MoE usually run their own small pilot tests.

## 7. Components replaced in modern LLMs

Compared to the 2017 transformer, four core parts are almost always upgraded today:

| Component | Transformer 2017 | LLMs today | Covered in |
|---|---|---|---|
| Position | sinusoidal, added to embedding | RoPE, rotating Q and K in attention | [Module 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Module 3](../lab/modul3.md) |
| Normalization | post-norm + LayerNorm | pre-norm + RMSNorm | [Module 4](../lab/modul4.md) |
| FFN | dense | dense or MoE | [Module 5](../lab/modul5.md) |

**Position.** Self-attention does not know word order, so position must be added. The old way added it at the start, carrying position noise into FFNs that do not need it. **RoPE** works inside attention so scores depend on word distance. Four position methods and YaRN context extension are tested in [Module 2B](../lab/modul2b.md).

**Attention.** *Sliding window* limits each token to the last w tokens only. Cost drops from O(n²) to O(n·w), yet reach stays long as layers stack. Mistral 7B (32 layers, 4,096 window) theoretically reaches 32 × 4,096 = 131,072 tokens (Literature and Formula, Mistral 7B paper). Gemma 2 alternates local (window 4,096) and global layers (Literature, Gemma 2 paper). GQA and MQA shrink the KV cache by sharing keys/values across heads. All are measured in [Module 3](../lab/modul3.md).

**Normalization.** Two choices matter: where it sits, and which formula it uses.

| | Post-norm (2017) | Pre-norm (today) |
|---|---|---|
| Formula | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Residual path | gets normalized | passes clean |
| Effect | gradients stall; deep models are hard to stabilize | gradients flow smoothly; training is more stable |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

LayerNorm computes the mean and uses two parameters (γ and β). RMSNorm skips the mean and uses only γ, making it lighter with matching quality. Full tests of pre-norm, post-norm, and RMSNorm are in [Module 4](../lab/modul4.md).

## 8. Decoding: how the model picks the next word

At the end of the decoder, the last vector turns into raw scores (*logits*) for every word. Softmax turns them into probabilities. A **decoding** strategy decides how 1 word is picked from those probabilities:

| Strategy | How it works | Behaviour |
|---|---|---|
| Greedy | always pick the highest probability | deterministic; good per step, not always the best sentence |
| Beam search | track the k best paths at once | deterministic, pricier |
| Top-k sampling | pick randomly from the top k words | varied |
| Top-p (nucleus) sampling | keep the smallest set with total probability ≥ p | varied; candidate count adapts to the distribution |

Look at probabilities `[0.5, 0.2, 0.15, 0.1, 0.05]` (Formula). Top-k with k = 2 always takes the top 2 words. Top-p with p = 0.8 takes 3 words, because 0.5 + 0.2 + 0.15 = 0.85 is the first sum past 0.8. When the distribution is flat, top-p automatically opens up more choices.

### Temperature

We can also dial how bold or cautious the model sounds using **temperature (T)**:

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

Here is what happens to three logits `[2, 1, 0]` (Formula):

| T | Probabilities | Behaviour |
|---|---|---|
| 0.5 | 0.867 · 0.117 · 0.016 | sharp, close to greedy |
| 1 | 0.665 · 0.245 · 0.090 | plain softmax |
| 2 | 0.506 · 0.307 · 0.186 | flat, more random |

Try clicking Greedy, Top-k, Top-p, and dragging the Temperature slider below. You can watch which words stay in and which get filtered out:

<div class="viz" data-viz="decoding"></div>

Tasks needing steady output (like summaries) use a low T. In our lab, the mini GPT uses T = 0.8 and top-k 50 ([Module 2A](../lab/modul2a.md)).

### Why even T = 0 is not always deterministic

On paper, the same input with T = 0 should always give the same answer. On production servers, though, your request is batched with other users.

The catch is that computer floating-point addition is not associative. In float64, \((10^{20} + 1) - 10^{20} = 0\), even though it should be 1 (Formula). Different batch sizes change the addition order on the GPU, tipping close scores. Thinking Machines Lab (2025) points to GPU kernels that are not *batch-invariant*.

### Guided decoding

Asking *"reply in JSON"* usually works, but is not 100% guaranteed. **Guided decoding** locks legal tokens at each step using a format grammar. For example, the first character must be `{`, so the output is always valid.

## 9. Prompting and the context window

The *context window* is every token the model reads when guessing the next word. It covers both your prompt and the answer written so far. Large models today take roughly 1 million input tokens and output around 100 thousand tokens (Literature, L2).

Quick rules for English text (Estimate, from L2):

| Rule of thumb | Value |
|---|---|
| 1 token | ±0.75 words |
| 1 page | ±400 words ≈ 500 tokens |
| 10,000 tokens | one technical report |
| 100,000 tokens | one book |

Indonesian text usually takes more tokens per word. Exact counts across tokenizers are measured in [Module 1](../lab/modul1.md).

**Context rot.** A longer context is not automatically better. The fuller it gets, the harder it is for the model to spot one small fact inside. In *needle in a haystack* tests, accuracy drops sharply at long contexts, especially when the fact sits in the middle (Literature, L2). That is why methods like [RAG](agents.md) fetch only the relevant pieces.

| Technique | How it works | Note |
|---|---|---|
| Zero-shot | ask directly with no examples | cheapest in tokens |
| Few-shot (in-context learning) | add a few Q&A examples in the prompt | uses more tokens; needed less when instructions are clear |
| Chain of thought | ask the model to write out its steps first | boosts accuracy; leads into [reasoning models](rl.md) |
| Self-consistency | generate several paths and take the majority vote | steadier, but costs more |

## Summary: the modern LLM recipe

| Layer | Common choice | Reason |
|---|---|---|
| Tokenizer | subword (BPE), large vocabulary | balances unknown words and text length |
| Architecture | decoder-only | simple; every task is text to text |
| Position | RoPE | works in attention, distance-aware, no extra parameters |
| Attention | GQA + mix of sliding window and global | small KV cache, lower cost |
| Normalization | pre-norm + RMSNorm | stable gradients and light math |
| FFN | dense or MoE | MoE grows parameters while keeping per-token math small |
| Training | ±20 tokens per parameter, or more for cheap inference | compute-optimal |
| Decoding | sampling (temperature, top-p), guided decoding for strict formats | flexible yet controlled |

We assemble this modern recipe and test it against GPT-2 in [Module 7 · Wrap-up](../lab/modul7.md). To see next stages like mid-training, SFT, LoRA, and alignment, continue to [Staged training](training.md).

## Self-check

??? question "1. Why is the cosine similarity of two one-hot words always 0?"
    Two different one-hot vectors put their 1 in different slots, so their dot product is 0. Cosine similarity divides the dot product by both vector lengths, so it is 0 too. Every word is equally far away.

??? question "2. Without dividing by √d_k, what happens to softmax when the head dimension is large?"
    The dot product of two random vectors grows with dimension, making scores wider. Softmax of wide scores approaches one-hot: almost all weight lands on one token and other gradients near zero. Dividing by √d_k keeps scores sensible.

??? question "3. A 7 billion parameter model: how many training tokens at the Chinchilla point, and how many FLOPs?"
    About 20 × 7 × 10⁹ = 1.4 × 10¹¹ tokens. The cost is 6 × 7 × 10⁹ × 1.4 × 10¹¹ ≈ 5.9 × 10²¹ FLOPs.

??? question "4. In MoE, why does the load-balancing loss send gradients through P_i rather than f_i?"
    \(f_i\) comes from top-k selection, which is discrete and cannot be differentiated. \(P_i\) is the average router softmax probability, which can be differentiated, so gradients flow through \(P_i\).

??? question "5. Token probabilities [0.6, 0.3, 0.1]. How many candidates does top-p with p = 0.8 use?"
    Two candidates: 0.6 does not reach 0.8, while 0.6 + 0.3 = 0.9 passes it.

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
