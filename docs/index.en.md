---
icon: lucide/house
---

# Rakit LLM

Many people use AI every day, yet rarely see how it operates beneath the surface. Rakit LLM explains how LLMs work from first principles. Explanations begin with clear intuition and interactive visuals, then verify each idea through small laptop experiments.

In the Lab section, every module has three parts. Each page provides concise theory, real measured results, and a free notebook to run locally. The Theory section complements it with complete notes on Stanford CME295 Lectures 1 through 8.

## Quick glossary

For readers new to AI, these six terms form the core foundation:

| Term | Plain meaning |
|---|---|
| **LLM** (*Large Language Model*) | an AI model that learns language patterns from large text corpora to understand and write text |
| **Prompt** | the question or instruction given by the user to the model |
| **Token** | a small unit of text (a word or word fragment) assigned an integer ID |
| **Vector (embedding)** | a list of numbers, like map coordinates, that represents a token's meaning |
| **Attention** | the mechanism allowing each word to reference other words in a sentence to capture context |
| **Training & Inference** | *training* is the learning phase on data; *inference* is the phase of generating answers |

## How an LLM works from scratch

Three core concepts summarize how an LLM operates:

- **Token:** computers process numbers rather than letters. Text is split into small units called tokens, and each unit receives an integer ID. For example, `"cats sleep"` may split into `["cats", " sleep"]` with IDs `[412, 908]`.
- **Vector (embedding):** an integer ID alone carries no meaning. To represent that *cat* is closer to *dog* than to *table*, each ID maps to a list of numbers. These numbers act like map coordinates: words with related meanings occupy nearby regions.
- **End-to-end flow:** whenever a prompt is submitted, the LLM repeats these 5 steps:
    1. **Tokenization:** the text is split into tokens and converted into integer IDs.
    2. **Vectors + position:** each ID retrieves its meaning vector and receives a position marker.
    3. **Transformer blocks:** here the model reads context. Tokens exchange information so each representation reflects the full sentence.
    4. **Probabilities:** the final vector is converted into a probability distribution over the model's vocabulary.
    5. **Select 1 token, then repeat:** the model selects 1 next token and appends it to the sequence. The cycle then repeats until the response is complete.

The central mechanism explored in Rakit LLM operates inside the Transformer block. Each token attends to other tokens to gather relevant context. Select a word below to inspect its attention weights.

<div class="viz" data-viz="attention"></div>

## Who this guide is for

- **Theory section:** accessible to anyone, including readers new to AI. Every term is introduced from the ground up.
- **Lab section:** suited for readers comfortable with Python and machine learning fundamentals (tensors, loss, training loops). Prior transformer experience is not required, as a mini GPT is built from scratch in Module 2A.
- **Hardware:** no large server is needed. Every lab result in Rakit LLM was measured on a single laptop GPU, an RTX 4050 6 GB.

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

The hands-on curriculum is organized into four stages:

- **Modules 0–2B:** measure GPU performance, build a custom tokenizer, assemble a mini GPT, and compare positional encodings (RoPE, ALiBi, YaRN).
- **Modules 3–5:** examine transformer block internals. Experiments cover attention cost, normalization, and FFN layers (SwiGLU and MoE).
- **Modules 6–7:** tune the training recipe (precision, `torch.compile`, WSD, mini Chinchilla). The stage concludes by comparing classic GPT-2 directly against a modern recipe.
- **Modules 8–9:** evaluate model outputs and a local mini-agent. The closing module compares a Diffusion LLM directly against modern GPT.

For the full overview before running code, read the [Theory](teori/index.md) section covering Stanford CME295 Lectures 1 through 8. Each experiment's question is listed in the [lab map](lab/index.md), or readers can begin directly with [Module 0](lab/modul0.md).

## How to use the labs

1. Read each module page from the top to follow the goal, theory, and measured results.
2. Download the notebook from the **Download** section. Cell outputs are intentionally cleared so readers execute each step themselves.
3. From Module 1 onward, the notebooks require text data. Run [prepare_data.py](downloads/prepare_data.py) in the notebook folder to download Indonesian Wikipedia and Tiny Shakespeare into `Dataset/`.
4. Compare local results with the tables on the page. Different GPUs yield different timings, while the relative pattern across methods remains consistent.

## How to read the number labels

Every number in this guide carries a label indicating its source:

| Label | Meaning |
|---|---|
| Measured | direct output from running the lab notebook |
| Formula | calculated mathematically from a formula, without running a model |
| Estimate | rough approximation; assumptions are stated alongside it |
| Literature | cited from a paper or lecture; the source is noted |

## Other sections

- **[Theory](teori/index.md):** 7 complete theory pages from transformer foundations to Diffusion LLMs, compiled from Stanford CME295 Lectures 1 through 8.
- **[News](news/index.md):** monthly summaries of selected LLM papers.

## Contributor and licence

<div class="contributors">
  <a class="contributor" href="https://github.com/farhantandia" target="_blank" rel="noopener noreferrer" title="M Farhan Tandia on GitHub">
    <img src="https://github.com/farhantandia.png" alt="M Farhan Tandia" loading="lazy">
    <span>M Farhan Tandia</span>
  </a>
</div>

Text and notebooks are licensed under CC BY 4.0 and may be reused with author attribution. Helper scripts in this repository use the MIT licence.
