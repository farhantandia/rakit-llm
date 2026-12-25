# Transformer & LLM foundations

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) [Lecture 1: Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds) and [Lecture 2: Large Language Models](https://www.youtube.com/watch?v=GaIeu3npx04), plus the papers they cite (listed under [References](#references)). The text is written in our own words.

If you have ever wondered why the transformer replaced almost every earlier approach to language modeling, and what has changed between the 2017 paper and today's LLMs, this page walks through the full story from the beginning. Topics that already have their own lab experiment are summarized here and linked straight to the hands-on module.

| Part | Question |
|---|---|
| 0. Starting from scratch | What are tokens and vectors, and how does an LLM flow from input to output? |
| 1. What is NLP | What actually is NLP, what tasks does it cover, and how do we measure it? |
| 2. Before the transformer | Why did one-hot, word2vec, and RNNs hit a wall? |
| 3. Self-attention | How does a transformer let every word connect to every other word at once? |
| 4. Three model families | How do BERT and GPT differ, and why did decoder-only win? |
| 5. Scaling | When is a bigger model worth its cost? |
| 6. Mixture of Experts | How can parameters grow without compute per token growing too? |
| 7. Modern components | Which pieces of the 2017 transformer have been replaced? |
| 8. Decoding | How does the model pick one next word? |
| 9. Prompting | How much context actually helps? |

## 0. Starting from scratch: tokens, vectors, and the LLM flow

Before we get into history and formulas, let's lock in the three basic building blocks that show up across this entire site: **tokens**, **vectors**, and the **end-to-end LLM flow**.

### What is a token?

Computers cannot read letters directly; they only understand numbers. So before a model can process a sentence, the text is sliced into small pieces called **tokens**. A token can be a whole word, part of a word, or punctuation, and each token gets an integer ID from the model's vocabulary.

For example, the phrase `"machine learning"` might split into 3 tokens `["mach", "ine", " learning"]` with integer IDs `[142, 871, 305]`. Why not split by whole words? Because subword pieces keep the vocabulary compact while still letting the model read brand-new words it has never seen before. You can see how this tokenizer is built in [Module 1 · Tokenizer](../lab/modul1.md).

### What is a vector (embedding)?

Turning text into integer IDs creates a new problem: raw IDs carry no meaning. ID 871 is not "bigger" or "closer" than ID 142. So the model can compare meanings, each integer ID is mapped to a **vector** (*embedding*), a list of numbers that acts like coordinates on a meaning map.

Picture this simplified 3-dimensional map (Estimate, illustrative example):

| Word | Living thing | Furry | Furniture |
|---|---:|---:|---:|
| cat | 0.95 | 0.90 | 0.02 |
| dog | 0.94 | 0.88 | 0.03 |
| table | 0.01 | 0.02 | 0.96 |

On this map, *cat* and *dog* naturally sit side by side because their coordinates nearly match, while *table* lands in a far corner. In a real LLM, each vector is not 3 numbers but hundreds to thousands (384 numbers in our lab, and 4,096 or more in large models). Best of all, no human fills in these coordinates by hand; the model learns them automatically during training.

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

Follow a single prompt from start to finish and it always passes through these 6 steps:

1. **Input text:** you type a prompt, such as `"The capital of Indonesia is"`.
2. **Tokenization:** the prompt is sliced into tokens and converted into integer IDs.
3. **Embedding + position:** each ID looks up its meaning vector and receives a position marker.
4. **Transformer blocks (×N layers):** in every layer, *attention* lets tokens share context with one another, and *FFN* refines each token's vector further.
5. **Linear + Softmax:** the last token's vector is turned into probabilities over every word in the vocabulary (say `"Jakarta"` 85%, `"Surabaya"` 3%, and so on).
6. **Decoding and loop:** 1 next word is picked, appended to the input, and steps 2 through 6 repeat until the model emits a stop token (`<eot>`).

With that full picture in mind, parts 1 through 9 below unpack the story behind each box one by one.

## 1. What is NLP and how do we measure it?

Whenever you translate a sentence with Google Translate, rely on autocorrect on your phone, filter spam out of your inbox, or chat with an AI assistant, you are using **NLP** (*Natural Language Processing*). Put simply, NLP is the branch of AI focused on teaching computers to understand, process, and generate human language.

Almost every task in NLP fits neatly into three buckets based on what the model outputs:

| Category | Input → output | Everyday examples | Common metrics |
|---|---|---|---|
| Classification | text → 1 label | spam filter, sentiment analysis, language detection | accuracy, precision, recall, F1 |
| Per-token classification | text → a label per token | tagging names/cities (NER), parts of speech (POS) | precision/recall/F1 per token or entity |
| Generation | text → text | translation, Q&A, summarization, writing code | BLEU, ROUGE, perplexity |

How do we tell whether an NLP model is actually doing a good job? Take a familiar example: an **email spam filter**. Suppose 100 emails arrive and 10 of them are real spam. Our filter flags 8 emails as spam, and 6 of those truly are spam (while 2 normal emails were mistakenly sent to spam). That gives us two complementary lenses:

- **Precision** asks: *"of everything flagged as spam, how much was actually spam?"* Here, 6 out of 8 were right (75%).
- **Recall** asks: *"of all the real spam, how much did we catch?"* Here, 6 out of 10 were caught (60%).
- **F1** blends both via their harmonic mean so you cannot game the score by pushing only one of them up.

Why is accuracy alone not enough? Imagine a dataset with 99% normal emails and 1% spam. A lazy filter that always says "not spam" immediately scores 99% accuracy while catching zero spam (Formula). Checking recall on the spam class exposes it right away: 0%.

For text generation tasks like translation or summarization, grading gets trickier because many different answers can all be valid. Classic metrics like BLEU and ROUGE compare the output against human-written references, which requires costly labels (covered in full alongside `pass@k` and LLM-as-a-Judge in [Evaluating LLMs and agents](evaluasi.md)). **Perplexity**, on the other hand, needs no reference text: it measures how "surprised" the model is by a sentence using the probabilities the model itself outputs. Lower perplexity is better. In the labs, we track its close cousins: *loss* and *bits-per-byte* ([Module 2A](../lab/modul2a.md)).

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

Before the transformer arrived in 2017, researchers went through several generations of turning words into numbers. Seeing where those older methods hit a wall makes the transformer's design click immediately.

### One-hot: when every word looks like a stranger

The earliest idea was dead simple: with a vocabulary of V words, represent each word as a vector of length V filled with zeros except for a single 1 at its index. With `[teddy, bear, soft, book]`, `"bear"` becomes `[0, 1, 0, 0]`. The catch is that any two different one-hot vectors are perpendicular, so their *cosine similarity* is always 0 (Formula). To the model, `"bear"` is just as unrelated to `"teddy"` as it is to `"book"`.

### Word2vec: learning word meaning

In 2013, Word2vec changed things with a clever proxy game. The CBOW variant trains a tiny network to guess a middle word from its neighbors, while skip-gram does the reverse. We do not actually care about the guesses; we keep the hidden layer weights, which become each word's embedding in a dimension d much smaller than V.

The result was striking because semantic relationships showed up naturally: `"king" − "man" + "woman"` lands closest to `"queen"` (Literature, Mikolov et al. 2013). Still, Word2vec stumbled on two fronts: it ignored word order, and each word got only one fixed vector. That forced `"bank"` in *"river bank"* and *"savings bank"* to share the exact same vector.

### RNNs and LSTMs: order comes in, but memory leaks out

To capture word order, researchers turned to RNNs (*Recurrent Neural Networks*), reading one token at a time while carrying a *hidden state* as a running summary. LSTMs later added a *cell state* so important details could survive longer.

As sentences grew longer, however, gradients ran into trouble. During backpropagation across many time steps, gradients get multiplied by the same factor over and over. Multiplying 0.9 by itself 50 times shrinks it to ±0.005, while multiplying 1.1 by itself 50 times blows it up to ±117 (Formula). The first makes the model forget early words (*vanishing gradient*), and the second destabilizes training (*exploding gradient*). Worse, because an RNN must read one token at a time, it cannot be parallelized across a GPU.

**Attention** (Bahdanau et al. 2014) started as a patch for RNNs: instead of forcing the decoder to rely on a single compressed hidden state, it gave the decoder a direct shortcut to inspect the most relevant input words.

## 3. Self-attention and the encoder-decoder transformer

Three years later, *Attention Is All You Need* (Vaswani et al. 2017) took a bold step: throw away recurrence altogether and keep only attention. Inside **self-attention**, every token computes its new representation by looking at all other tokens at once through three projections:

| Projection | Role | Analogy |
|---|---|---|
| Query (Q) | belongs to the token being computed | "what information am I looking for?" |
| Key (K) | belongs to every token that can be seen | "what topic do I offer?" |
| Value (V) | the actual content pulled in | "here is the information" |

All three come from multiplying the embeddings X by learned weight matrices: \(Q = XW_q\), \(K = XW_k\), and \(V = XW_v\). Attention weights then follow one compact formula:

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

Multiplying \(QK^\top\) builds an n × n score table comparing every query against every key. Row-wise softmax turns those scores into weights summing to 1. Dividing by \(\sqrt{d_k}\) stops scores from blowing up as head dimension grows; without it, softmax turns too sharp and gradients vanish. In practice, *multi-head attention* runs this h times in parallel from different perspectives, concatenates the outputs, and projects them back to `d_model`. To trace the exact numbers on 6 tokens, see [Module 2A](../lab/modul2a.md).

Because the whole operation is big matrix multiplication, every token is computed simultaneously on a GPU. That is the main reason transformers train far faster than RNNs.

<div class="viz" data-viz="attention"></div>

### The encoder-decoder architecture

The 2017 transformer was built for translation and uses two stacks of blocks: an encoder to read the source sentence, and a decoder to write the translation.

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
| Encoder self-attention | all input tokens see each other, both left and right |
| Decoder masked self-attention | each token only sees itself and earlier tokens |
| Cross-attention | the decoder asks "which source words matter most for the word I am writing now?" |
| FFN | per-token network with a hidden layer wider than `d_model` |
| Positional encoding | supplies word order, since attention itself ignores position |
| Linear + softmax | turns the last vector into probabilities over the entire vocabulary |

When translating `"A cute teddy bear is reading."`, the flow works like this:

1. Tokenize the sentence and attach start and end markers (`[BOS]`, `[EOS]`).
2. Turn each token into an embedding and add its position (an n × `d_model` matrix).
3. The encoder (N layers) builds context-aware representations of the source sentence.
4. The decoder starts from `[BOS]`: masked self-attention, cross-attention to the encoder, then FFN.
5. Linear + softmax outputs probabilities for the first translated word; the chosen word is fed back into the decoder.
6. Repeat steps 4–5 until the model emits `[EOS]`.

### Label smoothing

In everyday language, one prefix often has several valid continuations, like *"what a great day"*, *"lecture"*, or *"book"*. **Label smoothing** softens rigid one-hot targets by assigning \(1 - \varepsilon\) to the true word and spreading \(\varepsilon / (V - 1)\) across the rest. With a 4-word vocabulary and ε = 0.1, `[1, 0, 0, 0]` becomes `[0.9, 0.033, 0.033, 0.033]` (Formula). The model becomes slightly less overconfident, and the transformer paper reports higher BLEU scores as a result (Literature, Vaswani et al. 2017).

## 4. Three model families: encoder-decoder, encoder-only, decoder-only

From that 2017 blueprint, LLM research branched into three major families:

| Family | Parts used | How it works | Well-known examples |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | text to text; input read in both directions | T5, mT5 |
| Encoder-only | encoder only | sentence embedding projected to a class label | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder without cross-attention | every task becomes next-token prediction | GPT series, almost every modern LLM |

### BERT: strong at reading context both ways

BERT (Devlin et al. 2018) keeps only the encoder. Because encoder self-attention looks left and right simultaneously, its representations are *bidirectional*. BERT uses a WordPiece tokenizer with a vocabulary of ±30,000 tokens (Literature, BERT paper) and three special tokens:

| Token | Function |
|---|---|
| `[CLS]` | placed at the start; its final vector summarizes the whole sentence for classification |
| `[SEP]` | separates sentence A from sentence B, and closes the input |
| `[MASK]` | hides a token to be guessed during MLM training |

BERT's input embedding adds token, position, and segment (sentence A or B) embeddings together. Cleverly, it trains on two tasks whose labels can be generated automatically from raw text:

| Task | How it works |
|---|---|
| MLM (masked language modeling) | 15% of tokens are selected: 80% replaced with `[MASK]`, 10% with a random word, 10% left intact; the model guesses the original |
| NSP (next sentence prediction) | given two sentences (50% truly consecutive, 50% random); the model guesses from `[CLS]` whether B follows A |

These numbers come from the BERT paper (Literature). The 80/10/10 split keeps the model from over-relying on `[MASK]`, which never appears during fine-tuning. Its two standard sizes are BERT-base (12 layers, hidden 768, 12 heads, ±110 million parameters) and BERT-large (24 layers, hidden 1024, 16 heads, ±340 million parameters) (Literature, BERT paper). For tasks like sentiment, you attach one classification head on top of `[CLS]` and fine-tune. The trade-off is that every task needs its own fine-tuning, and BERT is not built to generate long text from scratch.

### GPT: turning every task into "guess the next word"

The GPT family took the opposite route: keep only the decoder and frame every task as text to text. Want sentiment analysis? Just prompt *"Is this sentence positive or negative? …"*. Fine-tuning still sharpens performance, but it is no longer required for every new task.

| Aspect | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention over input | both directions | causal (left only) |
| Attention over output | causal | causal |
| Input handling | separate encoder | one single sequence shared with output |
| Best suited for | clear source → target pairs | any task, including chat |

In the end, decoder-only won out because it is the simplest to scale: one sequence, one loss function, and clean scaling behavior. Every lab on this site uses a decoder-only architecture from [Module 2A](../lab/modul2a.md) onward.

## 5. Scaling: when is a bigger model worth it?

In 2020, Kaplan et al. uncovered a striking pattern: loss drops smoothly along power laws as you increase parameters, training tokens, and compute. Larger models are also more sample-efficient, needing fewer tokens to hit the same loss. That finding sparked the race toward giant models during 2020–2022.

!!! note "FLOPs vs FLOPS"
    These two terms are easy to mix up because only the last letter's case differs. **FLOPs** (lowercase s) counts total floating-point operations performed, while **FLOPS** (or FLOP/s) measures hardware speed in operations per second. Training a frontier LLM burns roughly \(10^{25}\) FLOPs (Literature, L2). In our lab, real GPU speed is measured directly in [Module 0](../lab/modul0.md).

Two years later, Hoffmann et al. (2022) asked a sharper question: on a fixed compute budget, should you grow the model or add more data? It turns out both must scale together, with a sweet spot around **20 training tokens per parameter**. The proof was decisive: Chinchilla (70B parameters, trained on 1.4 trillion tokens) beat Gopher (280B parameters) on the exact same compute budget (Literature, Chinchilla paper). Many 2022 models were simply *undertrained*: too big for their datasets.

Training compute can be estimated quickly as:

$$C \approx 6 \times N \times D \text{ FLOPs}$$

where N is parameters and D is tokens. So a 1 billion parameter model at the Chinchilla point needs ±20 billion tokens, costing \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1.2 \times 10^{20}\) FLOPs (Formula).

One real-world caveat: Chinchilla only optimizes **training** cost. If your model will serve millions of user requests, a smaller model is far cheaper at inference time, so teams today deliberately train small models well past 20 tokens per parameter. You can see our mini iso-FLOP Chinchilla sweep measured directly in [Module 6](../lab/modul6.md).

## 6. Mixture of Experts (MoE)

If you have a calculus problem, it makes more sense to ask one math teacher than to summon the entire faculty. **Mixture of Experts (MoE)** brings that same idea into the transformer: only a small slice of the network activates for each token, so total parameters can grow huge while compute per token stays light.

| Type | How it works | Output |
|---|---|---|
| Dense MoE | every expert runs; the router only weights them | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | the router picks the top-k experts and skips the rest | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

Modern LLMs use *sparse MoE*. The FFN layers are split into experts (where most compute lives), while attention stays shared. The router assigns each token on the fly and learns via backpropagation.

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

MoE comes with a classic pitfall. Early in training, whichever expert gets picked more often receives more gradient updates, gets sharper faster, and gets picked even more. Soon almost every token piles onto one expert while the rest sit idle. That is **routing collapse**. The fix is adding a *load-balancing loss* that nudges tokens to spread evenly (Literature, Switch Transformer):

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

Here N is the number of experts, \(f_i\) is the fraction of tokens actually routed to expert i, and \(P_i\) is the router's average probability for expert i. Look at the difference with 4 experts (Formula):

| Condition | \(f\) and \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| even | 0.25 for every expert | 4 × (4 × 0.25 × 0.25) = 1 |
| collapsed onto one expert | 1 for expert 1, 0 for the rest | 4 × 1 = 4 |

Once collapse hits, the loss jumps four times higher, pushing the router to spread traffic back out. Because top-k selection is discrete and non-differentiable, \(f_i\) is treated as a constant while gradients flow through \(P_i\). Routing collapse with and without load-balancing loss is measured directly in [Module 5](../lab/modul5.md).

### MoE design trends

- **Shared experts:** one or a few experts that stay active on every token for common knowledge, so specialist experts do not waste capacity relearning the same basics.
- **Fine-grained experts:** many small experts instead of 8 or 16 bulky ones. DeepSeek-V3 uses 256 routed experts + 1 shared with 8 active per token (671B total parameters, only 37B active) (Literature, DeepSeek-V3 paper). Kimi K2 uses 384 experts with ±1T total parameters and 32B active (Literature, Kimi K2 paper).
- Earlier designs like Mixtral 8x7B used 8 experts with top-2 routing (Literature, Mixtral paper).

Because Chinchilla scaling laws were fitted on dense models, teams building MoE architectures typically run small pilot sweeps to pick their expert count.

## 7. Components replaced in modern LLMs

Compare the original 2017 transformer against a modern LLM and four core pieces have almost always been upgraded:

| Component | Transformer 2017 | LLMs today | Covered in |
|---|---|---|---|
| Position | sinusoidal, added to the embedding | RoPE, rotating Q and K inside attention | [Module 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Module 3](../lab/modul3.md) |
| Normalization | post-norm + LayerNorm | pre-norm + RMSNorm | [Module 4](../lab/modul4.md) |
| FFN | dense | dense or MoE | [Module 5](../lab/modul5.md) |

**Position.** Self-attention has no built-in sense of word order, so position must be injected. The older approach added position vectors at the bottom layer, dragging position noise through FFNs that do not need it. **RoPE** works strictly inside attention by rotating Q and K so attention scores depend directly on token distance. Four position schemes (learned, sinusoidal, RoPE, ALiBi) plus YaRN context extension are tested in [Module 2B](../lab/modul2b.md).

**Attention.** *Sliding window* limits each token to the last w tokens, cutting cost from O(n²) down to O(n·w). Information still travels far because layers stack: by layer two, a token reads tokens that already read w tokens before them. Mistral 7B with 32 layers and a 4,096 window theoretically reaches 32 × 4,096 = 131,072 tokens (Literature and Formula, Mistral 7B paper). Gemma 2 alternates local (window 4,096) and global layers (Literature, Gemma 2 paper). Meanwhile, GQA and MQA shrink the KV cache by sharing keys and values across query heads. All of these are measured in [Module 3](../lab/modul3.md).

**Normalization.** Two design choices matter here: where normalization sits inside the block, and which formula it uses.

| | Post-norm (2017) | Pre-norm (today) |
|---|---|---|
| Formula | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Residual path | gets normalized | passes through clean |
| Effect | gradients stall; deep models are hard to stabilize | gradients flow freely; training is far more stable |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

LayerNorm computes both mean and variance and keeps two parameters (γ and β), whereas RMSNorm skips the mean and keeps only γ, making it lighter with matching quality. Pre-norm, post-norm, and RMSNorm along with gradient stability tests are measured in full in [Module 4](../lab/modul4.md).

## 8. Decoding: how the model picks the next word

At the top of the decoder, the final token's vector is projected into raw scores (*logits*) for every word in the vocabulary, and softmax turns them into probabilities. The **decoding** strategy decides how one word is picked from that list:

| Strategy | How it works | Behaviour |
|---|---|---|
| Greedy | always pick the highest probability | deterministic; optimal per step, not always best for the whole sentence |
| Beam search | track the k best sentence paths at once | deterministic, but pricier |
| Top-k sampling | sample only from the top k candidates | varied |
| Top-p (nucleus) sampling | keep the smallest candidate set whose cumulative probability is ≥ p | varied; candidate count adapts to the distribution's shape |

Take probabilities `[0.5, 0.2, 0.15, 0.1, 0.05]` (Formula). Top-k with k = 2 always restricts sampling to the top 2 words. Top-p with p = 0.8 keeps 3 candidates because 0.5 + 0.2 + 0.15 = 0.85 is the first point passing 0.8. When the model is uncertain and the distribution flattens out, top-p automatically widens the candidate pool.

### Temperature

Before picking a token, we can dial how "bold" or "cautious" the probability distribution looks using **temperature (T)**:

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

Watch its effect on three logits `[2, 1, 0]` (Formula):

| T | Probabilities | Behaviour |
|---|---|---|
| 0.5 | 0.867 · 0.117 · 0.016 | sharp, close to greedy |
| 1 | 0.665 · 0.245 · 0.090 | standard softmax |
| 2 | 0.506 · 0.307 · 0.186 | flatter, more random and creative |

Try toggling Greedy, Top-k, Top-p, and the Temperature slider below to watch which candidates stay in play and which get filtered out:

<div class="viz" data-viz="decoding"></div>

Tasks that need steady, repeatable output (such as summaries or an LLM judge) typically use a low T. In our lab, the mini GPT generates with T = 0.8 and top-k 50 ([Module 2A](../lab/modul2a.md)).

### Why even T = 0 is not always deterministic

On paper, identical weights, identical input, and T = 0 should guarantee identical output. In production servers, however, your request gets batched alongside other users' requests. Floating-point addition is not associative: in float64, \((10^{20} + 1) - 10^{20} = 0\), even though it should be 1 (Formula). Changing batch sizes shifts the summation order inside GPU kernels, which can tip close token scores. Thinking Machines Lab (2025) traces this directly to kernels that are not *batch-invariant*.

### Guided decoding

Asking a model to *"reply in JSON"* usually works, yet there is always a chance it slips in an intro sentence that breaks your parser. **Guided decoding** masks out illegal tokens at every step according to a grammar (for instance forcing the first token to be `{`), guaranteeing valid structure.

## 9. Prompting and the context window

The *context window* is every token fed into the model when predicting the next word, covering both your prompt and the answer generated so far. Long replies eat into that same budget. Frontier models today accept roughly 1 million input tokens and emit around 100 thousand output tokens (Literature, L2).

Quick rules of thumb for English text (Estimate, from L2):

| Rule of thumb | Value |
|---|---|
| 1 token | ±0.75 words |
| 1 page | ±400 words ≈ 500 tokens |
| 10,000 tokens | one technical report |
| 100,000 tokens | a full book |

Indonesian text uses more tokens per word; exact ratios across tokenizers are measured in [Module 1](../lab/modul1.md).

**Context rot.** A huge context window does not mean you should dump every document into it. The fuller the prompt gets, the easier it is for the model to lose track of a single detail. In *needle in a haystack* tests, recall drops steeply at long contexts, especially when the fact sits in the middle of the document (Literature, L2). That is why techniques like [RAG](agents.md) fetch only the relevant passages.

| Technique | How it works | Practical note |
|---|---|---|
| Zero-shot | ask directly without examples | cheapest in tokens |
| Few-shot (in-context learning) | include a few Q&A examples in the prompt | adds tokens; needed less often when clear instructions already work |
| Chain of thought | ask the model to write out reasoning steps first | boosts accuracy; evolved directly into [reasoning models](rl.md) |
| Self-consistency | sample multiple reasoning paths and take the majority vote | steadier answers, at multiple times the token cost |

## Summary: the modern LLM recipe

| Layer | Common choice | Reason |
|---|---|---|
| Tokenizer | subword (BPE), large vocabulary | balances unknown words against sequence length |
| Architecture | decoder-only | simple; every task becomes text to text |
| Position | RoPE | acts only in attention, distance-aware, no extra parameters |
| Attention | GQA + mix of sliding-window and global layers | small KV cache, lower compute cost |
| Normalization | pre-norm + RMSNorm | stable gradients and light compute |
| FFN | dense or MoE | MoE scales total parameters while keeping per-token compute small |
| Training | ±20 tokens per parameter, or more when inference must be cheap | compute-optimal |
| Decoding | sampling (temperature, top-p), guided decoding for strict formats | flexible yet controlled |

We assemble this full modern recipe and test it head-to-head against the classic GPT-2 recipe in [Module 7 · Wrap-up](../lab/modul7.md). To see how a base model is shaped further through mid-training, SFT, LoRA, and alignment, continue to [Staged training](training.md).

## Self-check

??? question "1. Why is the cosine similarity of two one-hot words always 0?"
    Two different one-hot vectors place their 1 in different slots, so their dot product is always 0. Because cosine similarity divides the dot product by both vector lengths, it is 0 as well. Every word ends up equally distant from every other word.

??? question "2. Without dividing by √d_k, what happens to softmax when the head dimension is large?"
    The dot product of two random vectors grows with dimension, spreading the scores wider. Softmax over overly wide scores approaches one-hot: almost all weight lands on one token while gradients for the rest collapse near zero. Dividing by √d_k brings scores back to a safe scale.

??? question "3. A 7 billion parameter model: how many training tokens at the Chinchilla point, and how many FLOPs?"
    About 20 × 7 × 10⁹ = 1.4 × 10¹¹ tokens. The cost is 6 × 7 × 10⁹ × 1.4 × 10¹¹ ≈ 5.9 × 10²¹ FLOPs.

??? question "4. In MoE, why does the load-balancing loss send gradients through P_i rather than f_i?"
    \(f_i\) comes from top-k selection, a discrete step that cannot be differentiated. \(P_i\) is the smooth average of router softmax probabilities, which can be differentiated, so gradients flow through \(P_i\).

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
