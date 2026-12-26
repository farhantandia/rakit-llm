---
icon: lucide/bot
---

# RAG, tool calling, and AI agents

!!! info "Source"
    Summarized from [Stanford CME295](https://cme295.stanford.edu/) Lecture 6 (AI Agents) and the papers and technical docs in [References](#references).

Even a well-trained LLM running on a fast server has two major limits. First, its knowledge freezes at the end of its training data (*cutoff*). Second, it can only output text and cannot take real actions.

This page shows how to close both gaps. We use **RAG** to fetch relevant documents, **tool calling** to invoke external functions, and **agents** to run both in a loop inside a *harness*.

## Quick glossary

New to RAG and AI agents? Here are plain-English meanings for eight main terms on this page:

| Term | Plain meaning for beginners |
|---|---|
| **Knowledge cutoff** | The end date of a model's training data. Anything that happened after this date is unknown to the model. |
| **RAG** | *Retrieval-Augmented Generation*: search for matching document snippets first, then paste them into the prompt before answering. |
| **Chunk & Embedding** | A *chunk* is a small piece of a long document. An *embedding* is a list of numbers representing its meaning. |
| **BM25 & Re-ranker** | BM25 (an exact keyword matching algorithm) finds exact words. A *re-ranker* re-scores the top candidates so the best match rises to the top. |
| **Tool calling** | Letting the model ask outside code to run a function, such as searching the web or running a calculator. |
| **MCP** | *Model Context Protocol*: a shared plug standard so one service connector works across many AI apps without rewriting it. |
| **Prompt caching** | Reusing the processed static start of a prompt so cost and wait time drop sharply. |
| **Agent & Harness** | An *agent* is a model that plans and acts in a loop. The *harness* is the wrapper software that manages its tools, memory, and permissions. |

Select any section below to jump directly to its explanation:

| Section | Question answered |
|---|---|
| [1. Two LLM limits](#1-two-llm-limits-and-why-giant-prompts-fall-short) | Why not just paste every document into the prompt? |
| [2. Two-stage RAG](#2-two-stage-rag-filter-fast-first-rank-carefully-second) | How do we find relevant passages across millions of text chunks? |
| [3. Retrieval metrics](#3-measuring-retrieval-quality) | How do we measure whether search result rankings are good? |
| [4. Tool calling & router](#4-tool-calling-tool-conflicts-and-routers) | How does an LLM call functions, and what breaks when tools pile up? |
| [5. MCP & prompt caching](#5-mcp-and-prompt-caching) | How are tools standardized, and why does prompt order change cost? |
| [6. Agents, ReAct, & memory](#6-agents-harness-react-loop-compaction-and-memory) | What separates the model from the harness, and how is long context trimmed? |
| [7. Coding agents & A2A protocol](#7-coding-agents-sub-agents-and-the-a2a-protocol) | Why do coding agents use `grep`, and how do agents communicate via Agent2Agent (A2A)? |

## 1. Two LLM limits and why giant prompts fall short

A base LLM has two built-in limits (Literature, CME295 Lecture 6):

1. **Knowledge stops at the cutoff date:** the model knows nothing that happened after training ended. It also knows nothing about local documents, standard operating procedures (SOPs), or private codebases it never saw.
2. **It can only reply, not act:** asked to check today's weather, run code tests, or open a ticket, the model can only write back text.

The simplest idea for the first limit is pasting every document into the prompt. In practice, that fails for three reasons:

- **Context window limit:** modern models can read up to about 1 million tokens. Even so, that is still too small for a full document archive or a large codebase.
- **Quality drops on long inputs (*context rot*):** in *needle in a haystack* tests and the *Lost in the Middle* study (Liu et al. 2023), facts buried in the middle of a long prompt are missed far more often than facts near the start or end (Literature).
- **Cost per input token:** every token sent adds to API bills or prefill time on a self-hosted server.

Instead, we pull in only the passages that matter (**RAG**), and give the model access to runnable functions (**tool calling**).

## 2. Two-stage RAG: filter fast first, rank carefully second

**RAG** (*Retrieval-Augmented Generation*) follows three simple steps. First, **Retrieve**: find relevant document chunks. Second, **Augment**: place those chunks into the prompt with clear markers. Third, **Generate**: the model writes its answer from that prompt.

How well a RAG system works depends most on the first step.

### Preparing the knowledge base

Before searching, long documents are cut into smaller pieces (*chunks*). Three settings matter here (Literature, CME295 Lecture 6):

- **Embedding size:** usually thousands of numbers per vector to capture subtle meaning.
- **Chunk size:** usually a few hundred tokens, such as 300–500 tokens. Oversized chunks bloat the prompt again and mix topics together.
- **Chunk overlap:** around 10%. This keeps sentences cut at a chunk boundary from losing their surrounding context.

### Stage 1: finding candidates (aim for recall)

Stage 1 trims thousands to millions of chunks down to roughly 100 candidates quickly and cheaply:

- **Bi-encoder (search by meaning):** the query and each chunk are turned into vectors separately by an encoder model (like BERT). Chunk vectors are computed once up front and stored in a *vector database*. At query time, the system encodes only the question and runs *approximate nearest neighbor* search.
- **BM25 (exact keyword search):** meaning-based search often misses unique names, part codes, or document IDs. BM25 fills that gap by matching exact words.
- **Hybrid search + RRF:** blending bi-encoder and BM25 rankings usually beats either one alone. A popular blending rule is **Reciprocal Rank Fusion (RRF)** (Literature, Cormack et al. 2009):

$$\text{score}_{\text{RRF}}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$$

The standard default value is $k = 60$.

Three extra tricks often boost Stage 1 results:

1. **HyDE (*Hypothetical Document Embeddings*):** the LLM drafts a short mock answer first. That draft's vector is used to search chunks, because its wording looks more like a real document than a question does (Literature, Gao et al. 2022).
2. **Query rewriting:** a complex question is split into smaller sub-questions before searching.
3. **Contextual Retrieval:** before indexing, an LLM adds 1–2 sentences of context to each chunk using the full document. Putting the full document first lets prompt caching keep costs low. In Anthropic's (2024) tests, top-20 search failures fell 35% (from 5.7% to 3.7%) with this step, 49% (to 2.9%) when paired with BM25, and 67% after adding a re-ranker (Literature).

### Stage 2: re-rank with a cross-encoder (aim for precision)

The roughly 100 candidates from Stage 1 are scored again by a **cross-encoder**. This time, the query and one chunk enter together as a single input, processed by bidirectional attention to output a 0–1 relevance score.

Because every word in the query directly sees every word in the chunk, a cross-encoder is far more accurate. It can tell *"red scarf and blue socks"* apart from *"blue scarf and red socks"*, which bi-encoders often mix up.

The trade-off is speed. Cross-encoder scores cannot be precomputed because they depend on each specific query-chunk pair.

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

Do not pick an embedding model or re-ranker by guesswork. Build a test set of real questions paired with their ground-truth chunks first. Over the top $K$ results, we track four metrics (Literature, CME295 Lecture 6):

- **RR (*Reciprocal Rank*):** $1 / \text{rank of the first relevant document}$.
- **Recall@K:** the share of all relevant documents that make it into the top $K$.
- **Precision@K:** the share of the top $K$ results that are actually relevant.
- **NDCG@K (*Normalized Discounted Cumulative Gain*):** gives more credit when relevant chunks appear near the top, divided by the ideal ranking score (**IDCG@K**):

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

### Worked example: two rankings for the same question

Suppose the knowledge base holds 3 relevant chunks, and we evaluate the top $K = 5$ results (Formula):

- **Ideal ranking (IDCG@5):** all three relevant chunks sit at ranks 1, 2, and 3. The score is $1/\log_2(2) + 1/\log_2(3) + 1/\log_2(4) = 1 + 0.631 + 0.5 = 2.131$.
- **Ranking A (relevant at ranks 1 and 3):** $\text{DCG@5} = 1 + 0.5 = 1.500$. So $\text{NDCG@5} = 1.500 / 2.131 \approx 0.70$ and $\text{RR} = 1.0$.
- **Ranking B (relevant at ranks 2 and 3):** $\text{DCG@5} = 0.631 + 0.5 = 1.131$. So $\text{NDCG@5} = 1.131 / 2.131 \approx 0.53$ and $\text{RR} = 0.5$.

| Ranking | Relevant ranks | Recall@5 | Precision@5 | RR | NDCG@5 |
|---|---|---|---|---|---|
| Ranking A | 1 and 3 | 0.67 (2/3) | 0.40 (2/5) | 1.00 | 0.70 |
| Ranking B | 2 and 3 | 0.67 (2/3) | 0.40 (2/5) | 0.50 | 0.53 |

Look at the table: `Recall@5` and `Precision@5` give both rankings the exact same score. Yet Ranking A is clearly better because it puts a relevant chunk at position 1. That is why **NDCG@K** and **RR** matter.

<div class="viz" data-viz="rag-react"></div>

## 4. Tool calling, tool conflicts, and routers

For questions that need live data or real actions, we give the model a list of functions (*tools*). **Tool calling** runs in three steps:

1. **The LLM picks a function and arguments:** from the API list, the model outputs a function name and JSON arguments.
2. **The backend runs the function:** regular code outside the LLM executes the call and returns the result.
3. **The LLM writes the answer:** the model reads the tool output and turns it into a reply for the user.

Tools usually fall into three groups. First, live data lookups (web search, databases). Second, math or code execution, since next-token prediction is unreliable at arithmetic. Third, real actions like sending messages or updating tickets.

### Writing and tuning tool descriptions

The model never sees the code inside a function. It sees only the function name, short docstring, and parameter schema (ideally with strict types or fixed enums).

Modern models already learn general tool use during training, so new tools are usually added via the prompt. The best way to refine descriptions is an **expected vs actual** loop. Collect real queries with the expected tool calls (`expected`), run the system to log actual calls (`actual`), and fix descriptions wherever they disagree.

### Tool conflicts and routers

Stuffing too many tools into the prompt causes two problems. First is **tool conflicts**. A conflict can be harmless (two tools both work) or harmful (picking the wrong tool yields a wrong answer).

Second is **context rot**: tool-calling accuracy drops as the prompt gets crowded. The fix is placing a lightweight **router** in front of the main LLM. The router picks only a small set of relevant tools based on chat history, user profile, and permissions.

## 5. MCP and prompt caching

### Model Context Protocol (MCP)

Without a shared standard, every LLM app has to rebuild connectors for every external service. **MCP** splits the work into two sides to avoid repeating it (Literature, MCP specification):

- **MCP server:** wraps the service integration and business logic. It is written once.
- **MCP client (host):** lives inside the user's app (chatbot, IDE, or agent) and connects to many MCP servers at once.

One MCP server can expose three things: **Tools** (functions the model calls), **Prompts** (workflow shortcuts), and **Resources** (data or documents the client reads).

### Prompt caching and prompt ordering

Many API providers discount cached input tokens by about 10 times. Cache lifetime (*time-to-live* / TTL) is typically 5 minutes or 1 hour. In Anthropic's docs, cache reads cost 0.1 times the full input price (Literature). On self-hosted servers like vLLM, the same trick is called *prefix caching* and cuts time to first token (TTFT).

The golden rule is simple: **caching only hits when the prompt prefix matches character for character**. So static content (system prompt and tool definitions) must go first. Changing context (time, date, location) goes in the middle, and the user's question goes last.

Here is a worked cost example for 1,000 requests per day. Each request has 3,000 tokens of tool definitions + system prompt, 200 tokens of user context, and 100 tokens of question. Input costs $10 per million tokens and cached reads cost $1 per million tokens (Formula):

- **Wrong order (question or timestamp first):** no shared prefix exists. All $3,300 \times 1,000 = 3.3$ million tokens pay full price, costing **$33 per day**.
- **Right order (tool definitions first):** 3.0 million tokens read from cache ($3) and the remaining 0.3 million pay full price ($3). The total is **$6 per day**, saving about **82%**.

!!! warning "Common pitfalls"
    Putting a live timestamp that changes every second on line one of the system prompt breaks the cache for every request that follows. Move all changing fields to the end of the prompt.

## 6. Agents, harness, ReAct loop, compaction, and memory

**Agent = Model + Harness.** Think of the model as a car engine. The *harness* is the rest of the car around it: tools, execution order, context trimming, memory, and permission rules.

At the heart of an agent sits the **ReAct** loop (*Reason + Act*, Yao et al. 2023):

1. **Observe:** read the current state or the last tool output.
2. **Plan:** decide what to do next.
3. **Act:** call a tool or run an action, then loop back to *Observe* until the task is done.

### Compaction and memory

On long tasks, the context window eventually fills up. Three **compaction** methods are often combined:

- **Drop:** throw away old tool outputs that are no longer needed.
- **Sliding window:** keep only the latest conversation turns.
- **Summarize:** condense earlier turns into fixed buckets (current progress, constraints, remaining work, and file references), then continue from that summary.

For **memory**, the context window serves as short-term memory. Long-term memory across sessions is usually built in two ways. First, running RAG over past conversations. Second, giving the model a dedicated *memory tool* to save key facts for future sessions.

## 7. Coding agents, sub-agents, and the A2A protocol

**Coding agents** are the most mature kind of agent today. The reason is clear: they plug straight into real execution tools like files, a shell, and unit tests. Their main design patterns (Literature, CME295 Lecture 6):

- **Use `grep`, not classic RAG:** in code, function and variable names need exact matches. The agent guesses a few name variants and runs `grep`.
- **Auto-approval:** a smaller model checks if a shell or file-read command is safe to run on its own, without prompting the user at every step.
- **`AGENTS.md` and Skills:** `AGENTS.md` is a Markdown file of project rules and test commands read in every session. *Skills* are folders of prompt guides and scripts for repeating tasks.
- **Minimal harnesses (such as Pi):** keep the wrapper prompt lean so different models can be compared fairly.

Beyond a single coding agent, the field is growing in several directions:

- **Computer use:** agents read screenshots and click UI elements directly, though this is still slow and costly today.
- **Sub-agents and agent swarms:** delegating sub-tasks to helper agents, though each sub-agent pays its own context cost.
- **Longer task horizons:** METR (2025) measured that the task length agents can complete has doubled roughly every 7 months since 2019 (Literature).
- **A2A protocol (*Agent2Agent*, Linux Foundation 2025):** a standard for agents to talk across systems via an *agent card* describing what an agent can do and how to call it, complementing MCP for tools.

## Summary

| Problem | Technique | Main benefit |
|---|---|---|
| facts past the cutoff date | Two-stage RAG (Hybrid + Cross-encoder) | adds relevant documents without bloating the prompt |
| measuring search quality | NDCG@K and RR | rewards placing relevant documents near the top |
| model cannot take action | Tool calling + Router | runs external functions while keeping context lean |
| repeated tool integrations | MCP | write a server once, reuse across host apps |
| high input token cost | Prompt caching (static prefix first) | ~10 times cheaper cache reads and lower TTFT |
| multi-step tasks | ReAct loop + Compaction + Memory | lets agents plan, act, and sustain long tasks |
| navigating codebases | `grep`, `AGENTS.md`, Skills | exact symbol lookup and consistent project rules |

## Exercises

??? question "1. Name three reasons why we cannot simply paste every document into the prompt."
    Context window limits, quality drop on long inputs (*context rot* / *Lost in the Middle*), and cost (or prefill time) per input token.

??? question "2. Why does Stage 1 RAG use a bi-encoder while Stage 2 uses a cross-encoder, and not the reverse?"
    A bi-encoder precomputes chunk vectors so it can filter millions of chunks down to ~100 candidates quickly. A cross-encoder is more accurate because query and chunk interact via bidirectional attention, but it cannot be precomputed, so it only scales to a small candidate set.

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
