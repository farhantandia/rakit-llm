# Rakit LLM

Many people use AI every day, yet rarely see how it works under the hood. This site helps you understand LLMs from scratch. We start with plain intuition and interactive visuals, then test each idea with small laptop experiments.

In the Lab section, every module has three parts. You get clear theory, real measured results, and a free notebook to run yourself. The Theory section complements it with complete notes on Stanford CME295 Lectures 1 through 8.

## Quick glossary

New to AI? Keep these 6 plain meanings in mind first:

| Term | Plain meaning |
|---|---|
| **LLM** (*Large Language Model*) | an AI program that learns to read and write text from massive amounts of reading |
| **Prompt** | the question or instruction you type into the AI |
| **Token** | a small piece of text (a word or word part) given an integer ID |
| **Vector (embedding)** | a list of numbers like map coordinates that represents a token's meaning |
| **Attention** | how the model "looks at" other words in the sentence to grasp context |
| **Training & Inference** | *training* = the learning phase on data; *inference* = answering your prompt |

## How an LLM works from scratch

First time looking inside an LLM? Start with these three basic ideas:

- **Token:** computers only read numbers, not letters. Text is sliced into small pieces called tokens, and each piece gets an integer ID. For example, `"cats sleep"` splits into `["cats", " sleep"]` with IDs `[412, 908]`.
- **Vector (embedding):** an integer ID alone has no meaning. To help the computer see that *cat* is close to *dog* and far from *table*, each ID turns into a list of numbers. These numbers act like map coordinates: words with similar meanings sit close together.
- **End-to-end flow:** every time you send a message, the LLM repeats these 5 steps:
  1. **Tokenization:** your message is sliced into tokens and turned into integer IDs.
  2. **Vectors + position:** each ID looks up its meaning coordinates and gets a word-order marker.
  3. **Transformer blocks:** this is where the model reads context. Words exchange information so each one fits the full sentence.
  4. **Probabilities:** the final result turns into a list of probabilities across the model's vocabulary.
  5. **Pick 1 word, then repeat:** the model picks 1 next token and adds it to the end. Then the whole loop runs again until the answer is done.

Inside the Transformer block is where the core idea of this site happens. Each token "looks at" other tokens to pull in the most relevant context. Click a word below to see where its attention goes.

<div class="viz" data-viz="attention"></div>

## Who this site is for

- **Theory section:** open to anyone, including complete beginners. Every term is explained from scratch.
- **Lab section:** great if you are comfortable with Python and basic machine learning (tensors, loss, training loop). Never built a transformer? In Module 2A we build a mini GPT from scratch.
- **Hardware:** no pricey server needed. Every lab result here was measured on one laptop GPU, an RTX 4050 6 GB.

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

The hands-on path is split into four stages so it is easy to follow:

- **Modules 0–2B:** learn to measure GPU speed, build your own tokenizer, assemble a mini GPT, and add word position (RoPE, ALiBi, YaRN).
- **Modules 3–5:** open up the transformer block. We test attention costs, normalization, and FFN layers (SwiGLU and MoE).
- **Modules 6–7:** tune the training recipe (precision, `torch.compile`, WSD, mini Chinchilla). At the end, we pit classic GPT-2 against a modern recipe.
- **Modules 8–9:** evaluate model outputs and a local mini-agent. Then we compare a Diffusion LLM head-to-head against modern GPT.

Want the big picture before writing code? Read the [Theory](teori/index.md) section covering CME295 L1 through L8. You can also browse every experiment's question in the [lab map](lab/index.md), or start right away with [Module 0](lab/modul0.md).

## How to use the labs

1. Read each module page from the top. Get the goal, theory, and measured results clear first.
2. Download the notebook from the **Download** section. Outputs are stripped on purpose so you run it yourself.
3. From Module 1 on, the notebooks need text data. Run [prepare_data.py](downloads/prepare_data.py) in the notebook folder to download Indonesian Wikipedia and Tiny Shakespeare into `Dataset/`.
4. Compare your numbers with the tables here. Another GPU will give different timings, yet the pattern across methods stays the same.

## How to read the number labels

Every number on this site carries a label showing where it came from:

| Label | Meaning |
|---|---|
| Measured | direct output from running the lab notebook |
| Formula | worked out on paper from a formula, without running a model |
| Estimate | rough ballpark; its assumptions sit next to it |
| Literature | cited from a paper or lecture; the source is listed |

## Other sections

- **[Theory](teori/index.md):** 7 full theory pages from transformer foundations to Diffusion LLMs, compiled from Stanford CME295 Lectures 1 through 8.
- **[News](news/index.md):** approachable monthly summaries of selected LLM papers.

## Author and licence

Written by M Farhan Tandia. Text and notebooks use CC BY 4.0, so you can reuse them as long as you credit the author. Helper scripts in this repo use the MIT licence.
