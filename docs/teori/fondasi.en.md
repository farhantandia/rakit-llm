# Transformer & LLM foundations

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) [Lecture 1: Transformer](https://www.youtube.com/watch?v=Ub3GoFaUcds) and [Lecture 2: Large Language Models](https://www.youtube.com/watch?v=GaIeu3npx04), plus the papers they cite (listed under [References](#references)). The text is written in our own words.

This page answers two questions: why the transformer replaced what came before, and what has changed between the 2017 transformer and today's LLMs. Topics that have a lab are only summarized here, with a link to the module.

| Part | Question |
|---|---|
| 1. NLP tasks | What does a language model do, and how is it measured? |
| 2. Before the transformer | Why were one-hot, word2vec and RNNs not enough? |
| 3. Self-attention | How does a transformer connect every token at once? |
| 4. Three model families | How do BERT and GPT differ, and why did decoder-only win? |
| 5. Scaling | When is a bigger model worth its cost? |
| 6. Mixture of Experts | How can parameters grow without compute per token growing too? |
| 7. Modern components | What was replaced from the 2017 transformer? |
| 8. Decoding | How is the next token chosen? |
| 9. Prompting | How much context actually helps? |

## 1. NLP tasks and how to measure them

NLP (natural language processing) means processing text with a computer. Tasks can be grouped by the shape of their output.

| Category | Input → output | Example tasks | Metrics |
|---|---|---|---|
| Classification | text → 1 label | sentiment, intent detection, language detection | accuracy, precision, recall, F1 |
| Per-token classification | text → a label per token | named entity recognition, POS tagging | precision/recall/F1 per token or per entity |
| Generation | text → text | translation, question answering, summarization, code | BLEU, ROUGE, perplexity |

Precision answers "of everything predicted positive, how much was right". Recall answers "of everything that really is positive, how much was caught". F1 is their harmonic mean.

Why is accuracy alone not enough? Picture data with 99% positive and 1% negative examples. A model that always answers "positive" is already 99% accurate, yet it never finds a single negative example (Formula). Recall on the negative class exposes it straight away: 0%.

BLEU and ROUGE compare the output with human-written reference text, so they need expensive labels. Perplexity needs no reference: it measures how "surprised" the model is by a text, using the probabilities the model itself produces. Lower is better. The lab uses the related measures loss and bits per byte ([Module 2A](../lab/modul2a.md)).

## 2. Before the transformer: from words to vectors

```mermaid
flowchart LR
  A["One-hot<br>all words equally far"] --> B["Word2vec 2013<br>meaning, no context"] --> C["RNN / LSTM<br>order, but forgets"] --> D["Attention 2014<br>a direct path"] --> E["Transformer 2017<br>attention only"] --> F["LLM<br>transformer + scale"]
```

A model only understands numbers, so text is first cut into tokens and each token gets an id. How to cut (words, subwords or characters) is covered in full in [Module 1 · Tokenizer](../lab/modul1.md). The next question: what kind of vector does that id become?

### One-hot: every word equally unlike every other

The naive approach: a vocabulary of V words, and each word becomes a vector of length V with a single 1 at its position. With the vocabulary `[teddy, bear, soft, book]`, "bear" becomes `[0, 1, 0, 0]`. The problem is that two different one-hot vectors are always perpendicular, so the cosine similarity between words is always 0 (Formula). "Bear" is as far from "teddy" as it is from "book".

### Word2vec: learned embeddings

Word2vec trains a small network on a proxy task. The CBOW variant guesses the middle word from the words around it; skip-gram does the reverse. The guesses are not the point. The hidden layer weights are: they become each word's embedding, with a dimension d much smaller than V.

The result is famous because it makes sense: the vector "king" − "man" + "woman" lands closest to "queen" (Literature, Mikolov et al. 2013). It has two weaknesses. Word order is ignored, and each word has one vector only: "bank" the riverside and "bank" the institution get the same embedding.

### RNN and LSTM: order comes in, memory leaks out

An RNN reads tokens one at a time while carrying a hidden state that summarizes the sentence so far. An LSTM adds a cell state so important information survives longer.

The main problem is the gradient. When backpropagation passes through many time steps, the gradient becomes a product of many factors. A factor of 0.9 multiplied 50 times leaves ±0.005; a factor of 1.1 multiplied 50 times becomes ±117 (Formula). The first makes the model forget tokens far behind (vanishing gradient); the second makes training blow up (exploding gradient). RNNs are also slow, because each step waits for the previous one, so they cannot be parallelized on a GPU.

Attention (Bahdanau et al. 2014) was introduced to patch this. Instead of relying on one hidden state, the decoder gets a direct path to the relevant parts of the input.

## 3. Self-attention and the encoder-decoder transformer

The transformer (Vaswani et al. 2017) drops recurrence entirely. Each token's representation is computed by looking at all other tokens at once, through three projections:

| Projection | Role | Analogy |
|---|---|---|
| Query (Q) | belongs to the token being computed | "what am I looking for?" |
| Key (K) | belongs to every token that can be seen | "what do I offer?" |
| Value (V) | the content that is taken | "here is the information" |

All three come from the embeddings X through learned matrices: \(Q = XW_q\), \(K = XW_k\), \(V = XW_v\). Then

$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

\(QK^\top\) is an n × n score table: every query against every key. Softmax per row turns the scores into weights that sum to 1. Dividing by \(\sqrt{d_k}\) stops the scores from growing with the dimension; without it softmax becomes too sharp and gradients shrink. Multi-head attention repeats this h times with different projections, concatenates the results, and projects them back to d_model. A full worked example with 6 tokens is in [Module 2A](../lab/modul2a.md).

Because all of this is large matrix multiplication, transformers train fast on a GPU: every token is computed in parallel.

<div class="viz" data-viz="attention"></div>

### The encoder-decoder architecture

The original transformer was built for translation and has two stacks of blocks.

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
| Encoder self-attention | all input tokens see each other, left and right |
| Decoder masked self-attention | a token sees only itself and earlier tokens |
| Cross-attention | the decoder asks "which source words matter for the word I am about to write?" |
| FFN | a per-token projection with a hidden layer wider than d_model |
| Positional encoding | supplies word order, because attention itself ignores order |
| Linear + softmax | turns the last vector into probabilities over the whole vocabulary |

The flow for translating "A cute teddy bear is reading.":

1. Tokenize the sentence and add start and end tokens ([BOS], [EOS]).
2. Turn each token into an embedding and add its position: an n × d_model matrix.
3. The encoder (N layers) produces context-aware representations.
4. The decoder starts from [BOS]: masked self-attention, cross-attention to the encoder, FFN.
5. Linear + softmax gives the probabilities of the first translated token; the chosen token is fed back into the decoder.
6. Repeat until the model produces [EOS].

### Label smoothing

A sentence often has more than one correct continuation: "what a great day", "lecture" or "book". Label smoothing replaces the one-hot target with \(1 - \varepsilon\) for the correct word and \(\varepsilon / (V - 1)\) for the others. With a 4-word vocabulary and ε = 0.1, the target `[1, 0, 0, 0]` becomes `[0.9, 0.033, 0.033, 0.033]` (Formula). The model becomes slightly less confident, and the transformer paper reports a higher BLEU score from it (Literature, Vaswani et al. 2017).

## 4. Three model families: encoder-decoder, encoder-only, decoder-only

| Family | Parts used | How it works | Examples |
|---|---|---|---|
| Encoder-decoder | encoder + decoder | text to text; input read in both directions | T5, mT5 |
| Encoder-only | encoder only | the embedding is projected to a class | BERT, RoBERTa, DistilBERT |
| Decoder-only | decoder without cross-attention | text to text by predicting the next token | the GPT series, almost every LLM today |

### BERT: understanding text from both directions

BERT (Devlin et al. 2018) uses only the encoder. Because encoder self-attention looks left and right, its representations are called bidirectional.

BERT's input uses a WordPiece tokenizer with a vocabulary of ±30,000 tokens (Literature, BERT paper) and three special tokens:

| Token | Function |
|---|---|
| [CLS] | at the start; its final embedding summarizes the whole sentence and is used for classification |
| [SEP] | separates sentence A from sentence B, and also closes the input |
| [MASK] | hides a token for the MLM task |

Input embedding = token embedding + position + segment (sentence A or B). BERT is trained on two tasks whose labels can be made automatically:

| Task | How it works |
|---|---|
| MLM (masked language modeling) | 15% of tokens are chosen: 80% replaced by [MASK], 10% by a random word, 10% left unchanged; the model guesses the original token |
| NSP (next sentence prediction) | two sentences, 50% truly consecutive and 50% random; the model guesses from [CLS] whether B follows A |

The numbers in this table come from the BERT paper (Literature). The 80/10/10 split exists because [MASK] never appears during fine-tuning, so the model must not lean on it too much. The standard sizes are BERT-base (12 layers, hidden 768, 12 heads, ±110 million parameters) and BERT-large (24 layers, hidden 1024, 16 heads, ±340 million parameters) (Literature, BERT paper).

For a specific task such as sentiment, BERT is fine-tuned: a projection layer is added on top of the [CLS] embedding and trained on a little labelled data. Its strength is understanding tasks. Its weaknesses: every task needs its own fine-tuning, and there is no natural way to generate text.

### GPT: every task becomes "guess the next token"

GPT uses only the decoder, and every task is framed as text to text. Sentiment classification needs only a prompt like "Is this sentence positive or negative? …". Fine-tuning can still improve quality, but it is optional.

| Aspect | Encoder-decoder | Decoder-only |
|---|---|---|
| Attention over the input | both directions | causal (leftward) |
| Attention over the output | causal | causal |
| Input handling | through a separate encoder | same as the output: one sequence |
| Suited to | clear source → target pairs | every task, chat included |

Decoder-only won because it is simpler: one sequence, one training objective, easy to scale. The labs on this site use decoder-only from [Module 2A](../lab/modul2a.md) on.

## 5. Scaling: when a bigger model is worth it

Kaplan et al. (2020) showed that loss falls in a regular, almost law-like way as parameters, training tokens and compute increase. Bigger models are also more token-efficient: for the same loss, a bigger model needs fewer tokens. This finding pushed models ever larger in 2020–2022.

!!! note "FLOPs vs FLOPS"
    **FLOPs** (lowercase s) is a count of floating-point operations, a measure of how much computing is done. **FLOPS** (or FLOP/s) is operations per second, a measure of hardware speed. Training a large LLM takes around \(10^{25}\) FLOPs (Literature, L2). The speed of the GPU in this lab is measured in [Module 0](../lab/modul0.md).

Hoffmann et al. (2022) asked: with fixed compute, is it better to grow the model or add data? The answer is to grow both in balance. The optimum is roughly 20 training tokens per parameter. The evidence: Chinchilla, a 70B model trained on 1.4 trillion tokens, beats the 280B Gopher trained with the same compute (Literature, Chinchilla paper). Many 2022 models turned out undertrained: too big for their data.

Training cost is roughly

$$C \approx 6 \times N \times D \text{ FLOPs}$$

with N parameters and D tokens. A 1 billion parameter model at the Chinchilla point needs ±20 billion tokens, so \(C \approx 6 \times 10^9 \times 2 \times 10^{10} = 1.2 \times 10^{20}\) FLOPs (Formula).

One practical note: the Chinchilla point is optimal for training cost only. A model that will serve many requests is cheaper to run when it is small, so many teams deliberately train small models far past 20 tokens per parameter.

## 6. Mixture of Experts (MoE)

For a maths question you ask the maths expert, not the whole class. MoE uses that idea: only part of the model is active for each token, so total parameters can be large while compute per token stays small.

| Type | How it works | Output |
|---|---|---|
| Dense MoE | every expert is computed; the router only weights them | \(\hat y = \sum_{i=1}^{n} G(x)_i\, E_i(x)\) |
| Sparse MoE | the router picks the top-k experts and skips the rest | \(\hat y = \sum_{i \in \text{top-}k} G(x)_i\, E_i(x)\) |

LLMs use sparse MoE. The experts are FFNs, because that is where most of the compute is; attention stays shared. Routing happens per token, and the router is trained by backpropagation like any other weight.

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

### Routing collapse and the load-balancing loss

During training, an expert that happens to be picked often early on gets more updates, so it gets better and is picked even more. Other experts sit idle and the model's effective size shrinks. This is routing collapse. The remedy is an extra loss that pushes tokens to spread evenly (Literature, Switch Transformer):

$$L_\text{balance} = \alpha \cdot N \cdot \sum_{i=1}^{N} f_i \, P_i$$

N is the number of experts, \(f_i\) the fraction of tokens sent to expert i, and \(P_i\) the router's average probability for expert i. An example with 4 experts (Formula):

| Condition | \(f\) and \(P\) | \(N \sum f_i P_i\) |
|---|---|---|
| even | 0.25 for every expert | 4 × (4 × 0.25 × 0.25) = 1 |
| collapsed onto one expert | 1 for expert 1, 0 for the rest | 4 × 1 = 4 |

The loss is four times larger after collapse, so the gradient pushes the router to spread out again. Top-k selection cannot be differentiated, so \(f_i\) is treated as a constant and the gradient flows through \(P_i\).

### MoE design trends

- **Shared expert**: one or a few experts that are always active for general knowledge, so the other experts do not each relearn the same basics.
- **Fine-grained experts**: many small experts instead of 8 or 16 large ones. DeepSeek-V3 uses 256 routed experts + 1 shared with 8 active per token, 671B parameters in total with 37B active (Literature, DeepSeek-V3 paper). Kimi K2 uses 384 experts, ±1T parameters in total with 32B active (Literature, Kimi K2 paper).
- Early designs such as Mixtral 8x7B used 8 experts with top-2 (Literature, Mixtral paper).

The Chinchilla scaling law was derived from dense models, so teams building MoE usually run small experiments of their own for their design.

## 7. Components replaced in modern LLMs

| Component | Transformer 2017 | LLMs today | Covered in |
|---|---|---|---|
| Position | sinusoidal, added to the embedding | RoPE, rotating Q and K inside attention | [Module 2B](../lab/modul2b.md) |
| Attention | full multi-head attention | GQA + sliding window | [Module 3](../lab/modul3.md) |
| Normalization | post-norm + LayerNorm | pre-norm + RMSNorm | this section |
| FFN | dense | dense or MoE | part 6 |

**Position.** Self-attention does not know order, so position has to be injected. A position embedding added at the start is carried through every layer, including FFNs that have no use for it. RoPE works only inside attention and makes the score depend on the distance between tokens. Four methods (learned, sinusoidal, RoPE, ALiBi) and context extension with YaRN are compared in [Module 2B](../lab/modul2b.md).

**Attention.** A sliding window limits each token to the last w tokens, cutting the cost from O(n²) to O(n·w). The reach stays long because layers stack: in the second layer, a token sees tokens that have already seen w tokens before them. Mistral 7B, with 32 layers and a window of 4,096, reaches 32 × 4,096 = 131,072 tokens in theory (Literature and Formula, Mistral 7B paper). Gemma 2 alternates local layers (window 4,096) with global ones (Literature, Gemma 2 paper). GQA and MQA shrink the KV cache by sharing keys/values between heads. All of these are measured in [Module 3](../lab/modul3.md).

**Normalization.** Two questions: where the normalization goes, and which formula it uses.

| | Post-norm (2017) | Pre-norm (today) |
|---|---|---|
| Formula | \(y = \text{Norm}(x + \text{Sublayer}(x))\) | \(y = x + \text{Sublayer}(\text{Norm}(x))\) |
| Residual path | gets normalized | passes through clean |
| Effect | gradients stall; deep models are hard to stabilize | gradients flow freely; training is more stable |

$$\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} + \beta \qquad \text{RMSNorm}(x) = \gamma \cdot \frac{x}{\sqrt{\text{mean}(x^2) + \varepsilon}}$$

LayerNorm subtracts the mean, divides by the deviation, then applies two parameters (γ and β). RMSNorm skips the mean and uses only γ, so it is cheaper with equivalent results. Today's standard combination: pre-norm + RMSNorm. The lab's mini GPT already uses pre-norm ([Module 2A](../lab/modul2a.md)).

## 8. Decoding: choosing the next token

At the end of the decoder, the last token's vector is projected to the vocabulary size as logits, and softmax turns them into probabilities. The decoding strategy decides which token is taken.

| Strategy | How it works | Behaviour |
|---|---|---|
| Greedy | always take the highest probability | deterministic; best per step, not necessarily for the whole sentence |
| Beam search | track the k best paths at once | deterministic, more expensive |
| Top-k sampling | sample from the top k tokens | varied |
| Top-p (nucleus) sampling | sample from the smallest set of tokens whose cumulative probability is ≥ p | varied; the number of candidates follows the shape of the distribution |

An example with probabilities `[0.5, 0.2, 0.15, 0.1, 0.05]` (Formula): top-k with k = 2 always uses 2 candidates. Top-p with p = 0.8 uses 3 candidates, because only 0.5 + 0.2 + 0.15 = 0.85 passes 0.8. With a flatter distribution, top-p automatically uses more candidates.

### Temperature

$$P(w_i \mid C) = \frac{\exp(x_i / T)}{\sum_j \exp(x_j / T)}$$

An example with three logits `[2, 1, 0]` (Formula):

| T | Probabilities | Behaviour |
|---|---|---|
| 0.5 | 0.867 · 0.117 · 0.016 | sharp, close to greedy |
| 1 | 0.665 · 0.245 · 0.090 | plain softmax |
| 2 | 0.506 · 0.307 · 0.186 | flat, more random |

Tasks that need consistent output (summaries, an LLM acting as a judge) use a low T. The lab's mini GPT generates with T = 0.8 and top-k 50 ([Module 2A](../lab/modul2a.md)).

### Why even T = 0 is not always deterministic

In theory the weights and operations are fixed, so the output should be identical. In practice an inference server batches our request together with other people's. Floating-point addition is not associative: in float64, \((10^{20} + 1) - 10^{20} = 0\), when it should be 1 (Formula). The batch size changes the order of additions inside GPU kernels, so results can differ slightly. Thinking Machines Lab (2025) traces the root cause to kernels that are not batch-invariant.

### Guided decoding

Asking for "answer in JSON" usually works, but it is not guaranteed. Guided decoding restricts which tokens may be chosen at each step according to the format's grammar, for example the first token must be `{`, so the output is always valid.

## 9. Prompting and the context window

The context window is every token that serves as input at prediction time: the prompt plus the tokens generated so far. Long outputs eat into the context window too. Large models today accept around 1 million input tokens and around 100 thousand output tokens (Literature, L2).

Rough rules for English text (Estimate, from L2):

| Rule of thumb | Value |
|---|---|
| 1 token | ±0.75 words |
| 1 page | ±400 words ≈ 500 tokens |
| 10,000 tokens | a technical report |
| 100,000 tokens | a book |

Indonesian text takes more tokens per word; the numbers per tokenizer are measured in [Module 1](../lab/modul1.md).

**Context rot.** The longer the context, the harder it is for the model to find one fact inside it. The *needle in a haystack* test plants a fact at a chosen depth of a document and asks the model to retrieve it; at very long contexts accuracy drops, especially when the fact sits in the middle of the document (Literature, L2). So a longer context is not automatically better, and techniques like RAG fetch only the relevant pieces.

| Technique | How it works | Note |
|---|---|---|
| Zero-shot | ask directly, no examples | cheapest |
| Few-shot (in-context learning) | put a few question-answer examples in the prompt | adds tokens; used less now because explicit instructions often suffice |
| Chain of thought | the examples include reasoning steps | improves quality; the idea carries on into reasoning models |
| Self-consistency | generate several reasoning paths, take the majority answer | more stable, at multiple times the cost |

## Summary: the modern LLM recipe

| Layer | Common choice | Reason |
|---|---|---|
| Tokenizer | subword (BPE), large vocabulary | trade-off between unknown words and sequence length |
| Architecture | decoder-only | simple; every task becomes text to text |
| Position | RoPE | only inside attention, distance-based, no parameters |
| Attention | GQA + a mix of sliding-window and global layers | small KV cache, lower cost |
| Normalization | pre-norm + RMSNorm | stable and cheap |
| FFN | dense or MoE | MoE: many parameters, little compute per token |
| Training | ±20 tokens per parameter, or more when inference must be cheap | compute-optimal |
| Decoding | sampling (temperature, top-p), guided decoding for strict formats | varied but controlled |

## Self-check

??? question "1. Why is the cosine similarity of two one-hot words always 0?"
    Two different one-hot vectors have their 1 in different positions, so their dot product is 0. Cosine similarity is the dot product divided by both vector lengths, so it is 0 as well. Every word is equally far away.

??? question "2. Without dividing by √d_k, what happens to softmax when the head dimension is large?"
    The dot product of two random vectors grows with the dimension, so the scores spread wider. Softmax over widely spread scores approaches one-hot: nearly all weight lands on one token and the gradient for the others is close to zero. Dividing by √d_k brings the scores back to a sensible scale.

??? question "3. A 7 billion parameter model: how many training tokens at the Chinchilla point, and how many FLOPs?"
    About 20 × 7 × 10⁹ = 1.4 × 10¹¹ tokens. The cost is 6 × 7 × 10⁹ × 1.4 × 10¹¹ ≈ 5.9 × 10²¹ FLOPs.

??? question "4. In MoE, why does the load-balancing loss send the gradient through P_i rather than f_i?"
    \(f_i\) comes from top-k selection, a discrete operation that cannot be differentiated. \(P_i\) is the average of the router's softmax probabilities, which can be differentiated, so the gradient flows through \(P_i\).

??? question "5. Token probabilities [0.6, 0.3, 0.1]. How many candidates does top-p with p = 0.8 use?"
    Two: 0.6 does not reach 0.8, while 0.6 + 0.3 = 0.9 passes it.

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
