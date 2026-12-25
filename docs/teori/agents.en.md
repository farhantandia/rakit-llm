# RAG, tool calling, and AI agents

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) Lecture 6 (AI Agents), plus the papers and technical docs it cites (listed under [References](#references)). The text is written in our own words.

A language model that is already trained and running on a fast server still has two basic limits: its knowledge stops at its training *cutoff* date, and it can only produce text without taking action. This page explains how both limits are bridged with **RAG** (retrieving relevant documents), **tool calling** (invoking external functions), and **agents** (running both in a loop inside a *harness*).

| Part | Question |
|---|---|
| 1. Two LLM limits | Why can we not simply stuff every document into the prompt? |
| 2. Two-stage RAG | How do we find relevant passages out of millions of text chunks? |
| 3. Retrieval metrics | How do we measure whether the ranking of search results is good? |
| 4. Tool calling & router | How does an LLM call functions, and what happens when there are many tools? |
| 5. MCP & prompt caching | How are tools standardized, and why does prompt order affect cost? |
| 6. Agents, ReAct, & memory | What separates the model from the harness, and how is long context compacted? |
| 7. Coding agents & A2A | Why do coding agents use `grep`, and how do agents talk to each other? |

## 1. Two LLM limits and why giant prompts are not enough

A base LLM has two built-in limits (Literature, CME295 L6):

1. **Knowledge stops at the cutoff date:** the model does not know events after its training data ended, and it does not know local documents, SOP archives, or private codebases it never saw.
2. **It can only answer, not act:** asked to check today's weather, run unit tests, or file a ticket, the model can only reply with text.

The naive fix for the first limit is pasting every document into the prompt. Three practical obstacles break this approach:

- **Context window limit:** even when modern models support around 1 million tokens, that is still far smaller than a full document archive or large codebase.
- **Quality drops on long inputs (*context rot*):** in *needle in a haystack* tests and the *Lost in the Middle* study (Liu et al. 2023), facts buried in the middle of a long context are missed far more often than facts near the start or end (Literature).
- **Cost per input token:** every token sent counts toward API bills or prefill time on a self-hosted server.

The fix is to insert only the passages relevant to the question (**RAG**), and give the model access to executable functions (**tool calling**).

## 2. Two-stage RAG: fetch candidates cheaply, re-rank carefully

**RAG** (*Retrieval-Augmented Generation*) runs in three steps: **Retrieve** (find relevant document chunks), **Augment** (attach them to the prompt with clear delimiters), and **Generate** (the model writes the answer from that prompt). RAG quality is shaped most by the first step.

### Preparing the knowledge base

Documents are split into *chunks* before indexing. Three main settings matter (Literature, CME295 L6):

- **Embedding size:** typically thousands of dimensions to capture nuanced meaning.
- **Chunk size:** typically a few hundred tokens (for example, 300–500 tokens). Oversized chunks bloat the prompt again and blur topics.
- **Chunk overlap:** around 10%, so sentences cut across a boundary do not lose their surrounding context.

### Stage 1: finding candidates (aim for recall)

Stage 1 narrows thousands to millions of chunks down to roughly 100 candidates quickly and cheaply:

- **Bi-encoder (semantic search):** the query and each chunk are encoded into vectors separately by an encoder model (such as BERT). Because chunk vectors can be precomputed and stored in a *vector database*, runtime search only encodes the query and runs *approximate nearest neighbor* lookup.
- **BM25 (exact keyword search):** embeddings often miss unique names, equipment codes, or document IDs because they favor semantic similarity. BM25 scores exact lexical matches.
- **Hybrid search + RRF:** combining bi-encoder and BM25 rankings usually beats either method alone. A common fusion rule is **Reciprocal Rank Fusion (RRF)** (Literature, Cormack et al. 2009):

$$\text{score}_{\text{RRF}}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$$

with the standard default $k = 60$.

Three extra tricks often lift Stage 1 quality:

1. **HyDE (*Hypothetical Document Embeddings*):** the LLM drafts a short hypothetical answer to the question, and that draft's vector is matched against document chunks because its phrasing aligns better with stored passages (Literature, Gao et al. 2022).
2. **Query rewriting:** splitting a compound question into separate sub-queries before searching.
3. **Contextual Retrieval:** the LLM prepends 1–2 sentences of context to each chunk using the full document before indexing (placing the full document first in the prompt so prompt caching applies). In Anthropic's (2024) benchmarks, top-20 retrieval failures fell 35% (from 5.7% to 3.7%) with contextual embeddings, 49% (to 2.9%) when combined with contextual BM25, and 67% after adding a re-ranker (Literature).

### Stage 2: re-ranking with a cross-encoder (aim for precision)

On the roughly 100 candidates from Stage 1, the system runs a **cross-encoder**: the query and one chunk enter together as a single sequence with bidirectional self-attention, outputting a 0–1 relevance score. Because every query token directly attends to every chunk token, a cross-encoder can tell *"red scarf and blue socks"* apart from *"blue scarf and red socks"*, which bi-encoders often confuse. The trade-off is that scores cannot be precomputed because they depend on the query-chunk pair.

```mermaid
flowchart LR
  Q[User query] --> B[Bi-encoder]
  Q --> M[BM25]
  B --> RRF[Hybrid RRF<br>~100 candidates]
  M --> RRF
  RRF --> CE[Cross-encoder<br>re-ranker]
  CE --> P[Top-K chunks<br>to LLM prompt]
```

## 3. Measuring retrieval quality

Before picking an embedding model or adding a re-ranker, build an evaluation set of real questions paired with the ground-truth relevant chunks. Four main metrics are computed over the top $K$ results (Literature, CME295 L6):

- **RR (*Reciprocal Rank*):** $1 / \text{rank of the first relevant document}$.
- **Recall@K:** share of all relevant documents that appear in the top $K$.
- **Precision@K:** share of the top $K$ documents that are actually relevant.
- **NDCG@K (*Normalized Discounted Cumulative Gain*):** gives higher weight to relevant documents near the top, normalized by the ideal ranking (**IDCG@K**):

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

### Worked example: two rankings for the same question

Suppose there are 3 relevant chunks in the knowledge base and we evaluate at $K = 5$ (Formula):

- **Ideal ranking (IDCG@5):** 3 relevant chunks at ranks 1, 2, 3 give $1/\log_2(2) + 1/\log_2(3) + 1/\log_2(4) = 1 + 0.631 + 0.5 = 2.131$.
- **Ranking A (relevant at ranks 1 and 3):** $\text{DCG@5} = 1 + 0.5 = 1.500$, giving $\text{NDCG@5} = 1.500 / 2.131 \approx 0.70$ and $\text{RR} = 1.0$.
- **Ranking B (relevant at ranks 2 and 3):** $\text{DCG@5} = 0.631 + 0.5 = 1.131$, giving $\text{NDCG@5} = 1.131 / 2.131 \approx 0.53$ and $\text{RR} = 0.5$.

| Ranking | Relevant ranks | Recall@5 | Precision@5 | RR | NDCG@5 |
|---|---|---|---|---|---|
| Ranking A | 1 and 3 | 0.67 (2/3) | 0.40 (2/5) | 1.00 | 0.70 |
| Ranking B | 2 and 3 | 0.67 (2/3) | 0.40 (2/5) | 0.50 | 0.53 |

`Recall@5` and `Precision@5` cannot tell the two rankings apart, even though Ranking A puts a relevant chunk first. That is why **NDCG@K** and **RR** matter.

<div class="viz" data-viz="rag-react"></div>

## 4. Tool calling, tool conflicts, and routers

For questions that need live data or real actions, the model is given a list of functions (*tools*). **Tool calling** runs in three stages:

1. **The LLM selects a function and arguments:** from the API list, the model outputs the function name and JSON arguments.
2. **The backend executes the function:** code outside the LLM runs the function and returns structured data.
3. **The LLM writes the answer:** the model reads the tool result and summarizes it for the user.

The three most common tool types are live information lookup (web search, databases), computation or code execution (since next-token prediction is unreliable for arithmetic), and actions (sending messages, updating records).

### Writing and tuning tool descriptions

The model sees only the function name, docstring, and parameter schema (ideally structured with enums or strict types), never the internal implementation. Modern models already learn general tool use during training, so new tools are usually specified in the prompt. The most reliable way to improve tool descriptions is an **expected vs actual** loop: collect real queries with the expected tool calls (`expected`), run the system to record actual calls (`actual`), and refine the descriptions where they disagree.

### Tool conflicts and routers

As more tools enter the prompt, two problems grow: **tool conflicts** (harmless conflicts where two tools both work, or harmful conflicts where picking the wrong tool gives the wrong answer) and **context rot** (tool-calling accuracy drops as the context fills up). The fix is placing a lightweight **router** ahead of the main LLM to pick a small subset of relevant tools using conversation history, user profile, and permission settings.

## 5. MCP and prompt caching

### Model Context Protocol (MCP)

Without a shared standard, every LLM app has to rewrite integrations for every service. **MCP** separates two sides (Literature, MCP specification):

- **MCP server:** wraps the system integration and business logic, written once.
- **MCP client (host):** lives inside the user's app (chatbot, IDE, or agent) and connects to many MCP servers.

An MCP server can expose three kinds of items: **Tools** (functions the model calls), **Prompts** (workflow shortcuts), and **Resources** (data or documents the client reads).

### Prompt caching and prompt ordering

Many API providers discount cached input tokens by about 10 times, with a *TTL* of typically 5 minutes or 1 hour. In Anthropic's docs, cache reads cost 0.1 times the regular input price (Literature). On self-hosted servers like vLLM, the same principle appears as *prefix caching*, cutting prefill time (TTFT).

The core rule: **caching only hits on an exact shared prefix**. Therefore, static parts (system prompt and tool definitions) must come first, followed by changing user context (time, date, location), and finally the user's question at the end.

Worked cost example for 1,000 requests per day with 3,000 tokens of tool definitions + system prompt, 200 tokens of user context, and 100 tokens of query, priced at $10 per million input tokens and $1 per million cached tokens (Formula):

- **Wrong order (query or timestamp first):** no shared prefix, so all $3,300 \times 1,000 = 3.3$ million tokens pay full price = **$33 per day**.
- **Right order (tool definitions first):** 3.0 million tokens read from cache ($3) and the remaining 0.3 million tokens pay full price ($3), totaling about **$6 per day** (roughly **82%** cheaper).

!!! warning "Common pitfalls"
    Putting a timestamp that changes every second on line one of the system prompt invalidates the prompt cache for every subsequent request. Move dynamic fields to the end of the prompt.

## 6. Agents, harness, ReAct loop, compaction, and memory

**Agent = Model + Harness.** If the model is the engine, the *harness* is the rest of the car around it: tools, execution order, *compaction* strategy, memory, and permission rules.

At the core of an agent is the **ReAct** loop (*Reason + Act*, Yao et al. 2023):

1. **Observe:** read the current state or the previous tool output.
2. **Plan:** decide the next step.
3. **Act:** call a tool or run an action, then loop back to *Observe* until the task is done.

### Compaction and memory

On long tasks, the context window eventually fills up. Three **compaction** strategies are commonly combined:

- **Drop:** discard old tool outputs that are no longer needed.
- **Sliding window:** keep only the most recent turns.
- **Summarize:** condense earlier turns into fixed categories (current progress, constraints, remaining work, and file references) and continue from that summary.

For **memory**, the context window acts as short-term memory. Long-term memory across sessions is usually built in two ways: running RAG over past conversations, or giving the model a dedicated *memory tool* that stores key facts to load in future sessions.

## 7. Coding agents, sub-agents, and the A2A protocol

**Coding agents** are the most mature form of agents today because they connect directly to a real execution environment (files, shell, and unit tests). Their main design patterns (Literature, CME295 L6):

- **Use `grep`, not classic RAG:** in codebases, function names and symbols need exact matches; the agent guesses a few name variants and runs `grep`.
- **Auto-approval:** a lighter model checks whether a shell or file-read action is safe to run automatically instead of prompting the user at every step.
- **`AGENTS.md` and Skills:** `AGENTS.md` is an open Markdown file of project conventions and test commands read in every session; *Skills* are folders of prompt recipes and scripts for repeating workflows.
- **Minimal harnesses (such as Pi):** keep the wrapper prompt lean so different models can be compared fairly.

Beyond a single coding agent, the ecosystem extends to **computer use** (reading screenshots and clicking, currently still slow and expensive), **sub-agents** (delegating sub-tasks, though each sub-agent pays its own context cost), and **agent swarms**. METR (2025) measured that the task duration agents can complete has doubled roughly every 7 months since 2019 (Literature). For agent-to-agent communication across systems, the **A2A** protocol (*Agent2Agent*, Linux Foundation 2025) defines an *agent card* describing an agent's capabilities and endpoint, complementing MCP for tools.

## Summary

| Problem | Technique | Main benefit |
|---|---|---|
| facts past the cutoff date | Two-stage RAG (Hybrid + Cross-encoder) | injects relevant documents without bloating the prompt |
| measuring search quality | NDCG@K and RR | rewards placing relevant documents at the top |
| model cannot take action | Tool calling + Router | runs external functions while keeping context lean |
| repeated tool integrations | MCP | write a server once, reuse across host apps |
| high input token cost | Prompt caching (static prefix first) | ~10 times cheaper cache reads and lower TTFT |
| multi-step tasks | ReAct loop + Compaction + Memory | lets agents plan, act, and sustain long tasks |
| navigating codebases | `grep`, `AGENTS.md`, Skills | exact symbol lookup and consistent project rules |

## Exercises

??? question "1. Name three reasons why we cannot simply paste every document into the prompt."
    Context window limits, quality drop on long inputs (*context rot* / *Lost in the Middle*), and cost (or prefill time) per input token.

??? question "2. Why does Stage 1 RAG use a bi-encoder while Stage 2 uses a cross-encoder, and not the reverse?"
    A bi-encoder precomputes chunk vectors so it can filter millions of chunks down to ~100 candidates cheaply. A cross-encoder is more accurate because query and chunk interact via bidirectional attention, but it cannot be precomputed, so it only scales to a small candidate set.

??? question "3. At K = 3, the only relevant chunk is at rank 2. Compute RR, Recall@3, Precision@3, and NDCG@3."
    RR = 1/2 = 0.50. Recall@3 = 1/1 = 1.00. Precision@3 = 1/3 ≈ 0.33. DCG@3 = 1/log2(3) ≈ 0.63 and IDCG@3 = 1, so NDCG@3 ≈ 0.63.

??? question "4. Which prompt order can use prompt caching: [question, tool definitions, time context] or [tool definitions, time context, question]?"
    The second order. Caching only matches an identical prefix, and tool definitions are the static part across requests.

## References

- Stanford CME295, [course site](https://cme295.stanford.edu/), Lecture 6 (AI Agents).
- Lewis et al. (2020). [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401). NeurIPS.
- Robertson and Zaragoza (2009). [The Probabilistic Relevance Framework: BM25 and Beyond](https://doi.org/10.1561/1500000019). Foundations and Trends in Information Retrieval.
- Cormack, Clarke, and Büttcher (2009). [Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods](https://doi.org/10.1145/1571941.1572114). SIGIR.
- Gao et al. (2022). [Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)](https://arxiv.org/abs/2212.10496). ACL 2023.
- Anthropic (2024). [Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval).
- Nogueira and Cho (2019). [Passage Re-ranking with BERT](https://arxiv.org/abs/1901.04085).
- Järvelin and Kekäläinen (2002). [Cumulated Gain-based Evaluation of IR Techniques](https://doi.org/10.1145/582415.582418). ACM TOIS.
- Liu et al. (2023). [Lost in the Middle: How Language Models Use Long Contexts](https://arxiv.org/abs/2307.03172). TACL 2024.
- Yao et al. (2022). [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629). ICLR 2023.
- Model Context Protocol. [MCP Specification](https://modelcontextprotocol.io/specification).
- Linux Foundation (2025). [Agent2Agent (A2A) Protocol](https://www.linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project).
- Anthropic (2025). [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents).
- AGENTS.md. [AGENTS.md Specification](https://agents.md/).
- METR (2025). [Measuring AI Ability to Complete Long Tasks](https://arxiv.org/abs/2503.14499).
