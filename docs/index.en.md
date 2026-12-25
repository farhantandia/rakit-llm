# Rakit LLM

Many people use LLMs every day, yet rarely get a chance to see what actually happens under the hood. This site is built so you can understand transformers and modern LLM systems clearly and without jargon: start with intuition and interactive visuals, then test the ideas yourself through small experiments on a laptop.

In the Lab section, every module follows three connected parts: theory explained plainly, real measured lab results, and a free notebook you can run yourself. The Theory section rounds out the picture with complete notes covering Stanford CME295 Lectures 1 through 8.

## How an LLM works from scratch

If this is your first time peeking inside an LLM, three simple ideas are enough to get started:

- **Token:** computers cannot read letters directly, so text is sliced into small pieces (a whole word, part of a word, or punctuation) and each piece gets an integer ID. For instance, `"cats sleep"` might split into `["cats", " sleep"]` with IDs `[412, 908]`.
- **Vector (embedding):** an integer ID by itself carries no meaning. So the model knows *cat* is closer to *dog* than to *table*, each ID maps to a list of numbers that acts like coordinates on a meaning map. Words with similar meanings cluster in the same neighborhood.
- **End-to-end flow from prompt to answer:** every time you hit send, the model runs these 5 steps in a loop:
  1. **Tokenization:** your prompt is sliced into tokens and converted into integer IDs.
  2. **Vectors + position:** each ID looks up its meaning coordinates (*embedding*) and gets a marker for word order.
  3. **Transformer blocks:** *attention* and *FFN* layers read the surrounding context so every word understands how it relates to the rest.
  4. **Probabilities:** the last token's vector is turned into probabilities across the model's entire vocabulary.
  5. **Pick 1 token, then repeat:** the model chooses 1 next token, appends it to the text, and repeats the loop until the answer is complete.

Inside the Transformer block is where the main idea of this site happens: each token "glances" at other tokens in the sentence to pull in the most relevant context. Try clicking a token below to see where its attention goes.

<div class="viz" data-viz="attention"></div>

## Who this site is for

- You already write Python comfortably and know machine learning basics like tensors, loss, gradients, and a training loop.
- Never built a transformer before? No problem. In Module 2A we assemble a mini GPT completely from scratch.
- No expensive server needed. Every lab result here was measured on a single laptop GPU, an RTX 4050 6 GB.

## Learning map

```mermaid
flowchart TB
  subgraph Theory["Theory (CME295 L1–L8)"]
    direction TB
    subgraph TR1[" "]
      direction LR
      T1[Foundations<br>L1–L2] --> T2[Staged training<br>L3] --> T3[RL for LLMs<br>L4] --> T4[Training & inference systems<br>L5]
    end
    subgraph TR2[" "]
      direction LR
      T5[RAG & Agents<br>L6] --> T6[Evaluation<br>L7] --> T7[Diffusion LLMs<br>L8]
    end
    T4 --> T5
  end
  subgraph Lab["Lab (Modules 0–9)"]
    direction TB
    subgraph LR1[" "]
      direction LR
      M0[Module 0<br>GPU] --> M1[Module 1<br>Tokenizer] --> M2A[Module 2A<br>Mini GPT] --> M2B[Module 2B<br>Position] --> M3[Module 3<br>Attention]
    end
    subgraph LR2[" "]
      direction LR
      M4[Module 4<br>Normalization] --> M5[Module 5<br>FFN] --> M6[Module 6<br>Training] --> M7[Module 7<br>Wrap-up] --> M8[Module 8<br>Evaluation] --> M9[Module 9<br>Diffusion]
    end
    M3 --> M4
  end
  T1 -.-> M2A
  T4 -.-> M3
  T6 -.-> M8
  T7 -.-> M9
```

To keep things easy to follow, the hands-on track is split into four stages:

- **Modules 0–2B:** set up GPU measuring tools, build your own BPE tokenizer, assemble a mini GPT from scratch, and compare positional encodings (RoPE, ALiBi, YaRN).
- **Modules 3–5:** open up the transformer block, from attention costs (FlashAttention, KV cache, GQA, QK-norm) and normalization (Pre/Post-Norm, RMSNorm) to FFNs (SwiGLU and MoE).
- **Modules 6–7:** dial in the training recipe (precision, `torch.compile`, WSD, mini Chinchilla), then pit the classic GPT-2 recipe against a modern one.
- **Modules 8–9:** evaluate model outputs and a local mini-agent, then compare a Masked Diffusion LM head-to-head against AR Modern GPT.

If you prefer the big picture before touching code, visit the [Theory](teori/index.md) section covering Stanford CME295 L1 through L8. The [lab map](lab/index.md) lists the question each experiment answers, or you can jump straight into [Module 0](lab/modul0.md).

## How to use the labs

1. Read each module page from the top so the goal, theory, and measured results click together first.
2. Download the notebook from the **Download** section. Outputs are intentionally stripped so you run it yourself, cell by cell.
3. From Module 1 on, the notebooks need data. Run [prepare_data.py](downloads/prepare_data.py) in the same folder; it downloads Indonesian Wikipedia and Tiny Shakespeare into `Dataset/`.
4. Compare your runs with the tables on the page. A different GPU will give different timings and memory numbers, yet the pattern between methods should hold.

## How to read the number labels

So you always know which numbers came from real runs and which came from pen-and-paper math, every number carries a label:

| Label | Meaning |
|---|---|
| Measured | output from running the lab notebook |
| Formula | worked out from a formula, without running a model |
| Estimate | rough ballpark; its assumptions sit right next to it |
| Literature | cited from a paper or lecture; the source sits right next to it |

## Other sections

- **[Theory](teori/index.md):** 7 full theory pages from transformer foundations to Diffusion LLMs, compiled from Stanford CME295 Lectures 1 through 8 and the papers they cite.
- **[News](news/index.md):** approachable monthly summaries of selected LLM papers.

## Author and licence

Written by M Farhan Tandia. All text and notebooks are licensed CC BY 4.0, so you are free to reuse and adapt them as long as you credit the author. Helper scripts in the repository are MIT licensed.
