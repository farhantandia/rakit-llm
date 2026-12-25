# Rakit LLM

Understand attention, transformers, and modern LLM systems through structured theory and small experiments. Every lab module has three parts, in order: theory with interactive illustrations, lab results from real runs, and a notebook you can download for free. The Theory section complements it with complete coverage of Stanford CME295 Lectures 1 through 8.

The idea behind the whole site: every token "looks at" the other tokens and takes information from the most relevant ones. Click a token below to see its attention weights.

<div class="viz" data-viz="attention"></div>

## Who it is for

- You write Python comfortably and know the basics of machine learning: tensors, loss, gradients, the training loop.
- No experience building a transformer is needed; a small GPT is assembled from scratch in Module 2A.
- One NVIDIA GPU is enough. Every lab result on this site was measured on a laptop with an RTX 4050 6 GB.

## Learning map

```mermaid
flowchart LR
  subgraph Lab["Lab (Modules 0–9)"]
    M0[Module 0<br>GPU] --> M1[Module 1<br>Tokenizer] --> M2A[Module 2A<br>Mini GPT] --> M2B[Module 2B<br>Position] --> M3[Module 3<br>Attention] --> M4[Module 4<br>Normalization] --> M5[Module 5<br>FFN] --> M6[Module 6<br>Training] --> M7[Module 7<br>Wrap-up] --> M8[Module 8<br>Evaluation] --> M9[Module 9<br>Diffusion]
  end
  subgraph Theory["Theory (CME295 L1–L8)"]
    T1[Foundations<br>L1–L2] --> T2[Staged training<br>L3] --> T3[RL for LLMs<br>L4] --> T4[Training & inference systems<br>L5] --> T5[RAG & Agents<br>L6] --> T6[Evaluation<br>L7] --> T7[Diffusion LLMs<br>L8]
  end
  T1 -.-> M2A
  T4 -.-> M3
  T6 -.-> M8
  T7 -.-> M9
```

Modules 0 to 2B set up the measuring tools, the tokenizer, and the mini GPT that the rest shares. Module 3 measures what attention costs, then tests FlashAttention, the KV cache, GQA, sliding windows, and QK-norm. Modules 4 and 5 cover normalization and the feed-forward network (including SwiGLU and MoE). Module 6 covers the training recipe and Chinchilla, and Module 7 combines every finding into one modern recipe. Modules 8 and 9 continue with hands-on LLM and agent evaluation plus a head-to-head Masked Diffusion LM vs AR Modern GPT comparison. The [Theory](teori/index.md) section complements the full path with CME295 L1 through L8. The [lab map](lab/index.md) lists the question each module answers. Start with [Module 0](lab/modul0.md).

## How to use the labs

1. Read a module page from the top: goal, theory, then lab results.
2. Download the notebook from the **Download** section. Notebooks ship without outputs, so you run them yourself, cell by cell.
3. From Module 1 on, the notebooks need data. Run [prepare_data.py](downloads/prepare_data.py) in the notebook folder; it downloads Indonesian Wikipedia and Tiny Shakespeare into `Dataset/`.
4. Compare your numbers with the tables on the page. Another GPU gives different times and memory, but the pattern should hold.

## How to read the numbers

Every number carries a label that says where it came from.

| Label | Meaning |
|---|---|
| Measured | output of running the lab notebook |
| Formula | computed from a formula, without running a model |
| Estimate | rough estimate; its assumptions are written next to it |
| Literature | taken from a paper or lecture; the source is written next to it |

## Other sections

- **Theory**: 7 full theory pages from transformer foundations to Diffusion LLMs, compiled from Stanford CME295 Lectures 1 through 8 and the papers they cite.
- **News**: summaries of selected LLM papers, published monthly.

## Author and licence

Written by M Farhan Tandia. Text and notebooks are licensed CC BY 4.0: you may use and adapt them as long as you credit the author. Helper scripts in the repo are MIT licensed.
