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

Click any section below to jump straight to it:

| Part | Question |
|---|---|
| [1. Two LLM limits](#1-two-llm-limits-and-why-giant-prompts-fall-short) | Why not just paste every document into the prompt? |
| [2. Two-stage RAG](#2-two-stage-rag-filter-fast-first-rank-carefully-second) | How do we find relevant passages across millions of text chunks? |
| [3. Retrieval metrics](#3-measuring-retrieval-quality) | How do we measure whether search result rankings are good? |
| [4. Tool calling & router](#4-tool-calling-tool-conflicts-and-routers) | How does an LLM call functions, and what breaks when tools pile up? |
| [5. MCP & prompt caching](#5-mcp-and-prompt-caching) | How are tools standardized, and why does prompt order change cost? |
| [6. Agents, ReAct, & memory](#6-agents-harness-react-loop-compaction-and-memory) | What separates the model from the harness, and how is long context trimmed? |
| [7. Coding agents & A2A protocol](#7-coding-agents-sub-agents-and-the-a2a-protocol) | Why do coding agents use `grep`, and how do agents communicate via Agent2Agent (A2A)? |

## 1. Two LLM limits and why giant prompts fall short

Once a model is trained and served quickly (see [Systems](sistem.md)), Section 1 maps out the two basic limits every standalone LLM still faces.

**Plain definition:** A standalone LLM is like a printed encyclopedia that stopped printing on one date and has no hands. It does not know recent events or private files, and it cannot take actions beyond writing text.

A base LLM has two built-in limits (Literature, CME295 Lecture 6):

1. **Knowledge stops at the cutoff date:** the model knows nothing that happened after training ended. It also knows nothing about local documents, standard operating procedures (SOPs), or private codebases it never saw.
2. **It can only reply, not act:** asked to check today's weather, run code tests, or open a ticket, the model can only write back text.

Step by step, here is what happens if we try pasting a full 10,000-page archive straight into the prompt:

1. **Exceeds the context window:** modern models can read up to about 1 million tokens, yet that is still too small for a full document archive or a large codebase.
2. **Quality drops in the middle (*context rot*):** in *needle in a haystack* tests and the *Lost in the Middle* study (Liu et al. 2023), facts buried in the middle of a long prompt are missed far more often than facts near the start or end (Literature).
3. **Costs surge:** every token sent adds to API bills or prefill time on a self-hosted server.

Instead, we pull in only the passages that matter (**RAG**), and give the model access to runnable functions (**tool calling**).

## 2. Two-stage RAG: filter fast first, rank carefully second

Section 1 showed that pasting every document into the prompt fails due to context limits, *context rot*, and cost. Section 2 (two-stage RAG) solves that problem by pulling in only the relevant passages.

**Plain definition:** **RAG** (*Retrieval-Augmented Generation*) gives an LLM the right reference notes before it answers. The system searches for the most relevant document snippets first, then attaches them to the prompt.

Step by step, here is a full two-stage RAG flow when a user asks *"How do I reset the main pump?"*:

1. **Stage 1 Retrieve (fast filter):** the system scans millions of chunks and pulls roughly 100 candidates using meaning search and keyword search.
2. **Stage 2 Retrieve (careful re-rank):** a re-ranking model reads those 100 candidates one by one and picks the 5 most accurate chunks.
3. **Augment:** those 5 chunks are placed into the prompt alongside the user's question with clear delimiters.
4. **Generate:** the LLM writes the final answer grounded in those prompt passages.

How well a RAG system works depends most on search quality in the first two steps.

### Preparing the knowledge base

**Plain definition:** Before searching, long documents must be split into small pieces (*chunks*) so each piece focuses on one topic.

Step by step, here is how a document index is prepared (Literature, CME295 Lecture 6):

1. **Pick a chunk size:** cut documents into pieces of a few hundred tokens, such as 300–500 tokens. Oversized chunks bloat the prompt again and mix topics together.
2. **Add chunk overlap:** keep around 10% overlap at chunk borders so sentences split across a boundary do not lose their surrounding context.
3. **Convert to embeddings:** turn each chunk into a vector of thousands of numbers representing its meaning, then store it in a search database.

### Stage 1: finding candidates (aim for recall)

**Plain definition:** Stage 1 trims millions of chunks down to roughly 100 candidates quickly and cheaply, aiming not to miss the right document (high recall).

Step by step, here is how hybrid search runs:

1. **Bi-encoder (search by meaning):** the query and each chunk are turned into vectors separately by an encoder model (like BERT). Chunk vectors are computed once up front and stored in a *vector database*. At query time, the system encodes only the question and runs *approximate nearest neighbor* search.
2. **BM25 (exact keyword search):** meaning-based search often misses unique names, part codes, or document IDs. BM25 fills that gap by matching exact words.
3. **Combine with RRF:** bi-encoder and BM25 rankings are merged using **Reciprocal Rank Fusion (RRF)** (Literature, Cormack et al. 2009):

$$\text{score}_{\text{RRF}}(d) = \sum_{r} \frac{1}{k + \text{rank}_r(d)}$$

The idea is simple: a document ranked high by both search engines gets the largest combined score. The standard default $k = 60$ dampens the score so rank 1 in a single list does not dominate too much.

Three extra tricks often boost Stage 1 results:

1. **HyDE (*Hypothetical Document Embeddings*):** the LLM drafts a short mock answer first. That draft's vector is used to search chunks, because its wording looks more like a real document than a question does (Literature, Gao et al. 2022).
2. **Query rewriting:** a complex question is split into smaller sub-questions before searching.
3. **Contextual Retrieval:** a standalone chunk often loses context once split from its source document. For example, the chunk *"The company's revenue grew by 3% over the previous quarter"* names neither the company nor the period. Before indexing, an LLM reads the full document and prepends 1–2 sentences of context: *"This chunk is from an ACME Corp Q2 2023 performance report; the previous quarter's revenue was $314 million. The company's revenue grew by 3% over the previous quarter."* Putting the full document first lets prompt caching keep costs low. In Anthropic's (2024) tests, top-20 search failures fell 35% (from 5.7% to 3.7%) with this step, 49% (to 2.9%) when paired with BM25, and 67% after adding a re-ranker (Literature).

### Stage 2: re-rank with a cross-encoder (aim for precision)

**Plain definition:** A **cross-encoder** is a re-ranking model that reads the question and one candidate chunk together so the top 5 results are ranked far more accurately.

Step by step, here is how Stage 2 scores the 100 candidates from Stage 1:

1. The question and 1 candidate chunk are joined into one combined input.
2. Bidirectional attention compares every word in the question against every word in the chunk, outputting a 0–1 relevance score.
3. All 100 candidates are sorted from highest to lowest score, and only the top-K enter the LLM prompt.

Because every word directly sees every other word, a cross-encoder can tell *"red scarf and blue socks"* apart from *"blue scarf and red socks"*, which bi-encoders often mix up. The trade-off is speed: scores cannot be precomputed because they depend on each specific query-chunk pair.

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

Section 2 built a two-stage search pipeline, yet how do we know whether results improved after swapping a model? Section 3 moves on to metrics that measure search ranking quality objectively.

**Plain definition:** Retrieval metrics measure whether a search engine finds the right document chunks and places them at the very top of the list.

Do not pick an embedding model or re-ranker by guesswork. Build a test set of real questions paired with their ground-truth chunks first. Step by step, here is how to read the 4 main metrics over the top $K$ results (Literature, CME295 Lecture 6):

1. **RR (*Reciprocal Rank*):** check the rank of the first relevant document, then compute $1 / \text{rank}$. Rank 1 gives 1.0; rank 2 gives 0.5.
2. **Recall@K:** compute the share of all relevant documents that make it into the top $K$.
3. **Precision@K:** compute the share of the top $K$ results that are actually relevant.
4. **NDCG@K (*Normalized Discounted Cumulative Gain*):** give more credit when relevant chunks appear near the top, then divide by the ideal ranking score (**IDCG@K**):

$$\text{DCG@K} = \sum_{i=1}^{K} \frac{\text{rel}_i}{\log_2(i + 1)}, \qquad \text{NDCG@K} = \frac{\text{DCG@K}}{\text{IDCG@K}}$$

Here, $\text{rel}_i$ is the relevance score of the document at rank $i$ (1 if relevant, 0 if not).

### Worked example: two rankings for the same question

**Plain definition:** This example shows why we need NDCG@K and RR, not just Recall@K or Precision@K.

Suppose the knowledge base holds 3 relevant chunks, and we evaluate the top $K = 5$ results (Formula):

1. **Ideal ranking (IDCG@5):** all three relevant chunks sit at ranks 1, 2, and 3. The score is $1/\log_2(2) + 1/\log_2(3) + 1/\log_2(4) = 1 + 0.631 + 0.5 = 2.131$.
2. **Ranking A (relevant at ranks 1 and 3):** $\text{DCG@5} = 1 + 0.5 = 1.500$. So $\text{NDCG@5} = 1.500 / 2.131 \approx 0.70$ and $\text{RR} = 1.0$.
3. **Ranking B (relevant at ranks 2 and 3):** $\text{DCG@5} = 0.631 + 0.5 = 1.131$. So $\text{NDCG@5} = 1.131 / 2.131 \approx 0.53$ and $\text{RR} = 0.5$.

| Ranking | Relevant ranks | Recall@5 | Precision@5 | RR | NDCG@5 |
|---|---|---|---|---|---|
| Ranking A | 1 and 3 | 0.67 (2/3) | 0.40 (2/5) | 1.00 | 0.70 |
| Ranking B | 2 and 3 | 0.67 (2/3) | 0.40 (2/5) | 0.50 | 0.53 |

Look at the table: `Recall@5` and `Precision@5` give both rankings the exact same score. Yet Ranking A is clearly better because it puts a relevant chunk at position 1. That is why **NDCG@K** and **RR** matter.

<div class="viz" data-viz="rag-react"></div>

## 4. Tool calling, tool conflicts, and routers

Sections 2 and 3 closed the first LLM limit (stale knowledge) using documents. Section 4 solves the second limit (inability to act) by giving the model access to program functions through tool calling.

**Plain definition:** **Tool calling** gives an LLM access to external program functions (such as a calculator, web search, or database) so it can fetch live data and take real actions.

Step by step, here is how tool calling answers *"What is 125 × 48?"*:

1. **The LLM picks a function and arguments:** from the API list in the prompt, the model does not guess the number. It outputs a structured JSON command like `{"tool": "calculator", "expression": "125*48"}`.
2. **The backend runs the function:** regular code outside the LLM executes the calculator function and returns the exact number 6,000.
3. **The LLM writes the answer:** the model reads 6,000 from the tool result and writes the final reply for the user.

Tools usually fall into three groups: live data lookups (web search, databases), math or code execution (since next-token prediction is unreliable at arithmetic), and real actions (sending messages, updating tickets).

### Writing and tuning tool descriptions

**Plain definition:** Tool descriptions are the instructions that decide whether the model picks the right function or the wrong one.

The model never sees the code inside a function. It sees only the function name, short docstring, and parameter schema (ideally with strict types or fixed enums).

Step by step, here is how to refine tool descriptions with an **expected vs actual** loop:

1. Collect real queries paired with the tool calls you expect (`expected`).
2. Run the system on those queries and log the actual tool calls (`actual`).
3. Inspect every mismatch, then clarify the tool description or parameter rules.

### Tool conflicts and routers

**Plain definition:** A **router** is a lightweight filter in front of the main LLM that selects only a few relevant tools so the prompt stays lean and the model does not get confused.

Stuffing dozens of tools into one prompt causes two problems. First, **tool conflicts**: harmless conflicts (two tools both work) or harmful conflicts (picking the wrong tool yields a wrong answer). Second, **context rot**: tool-calling accuracy drops as the prompt gets crowded.

Step by step, here is how a router works:

1. A user sends a question.
2. The lightweight router reads the question, chat history, user profile, and permissions.
3. The router passes only the 3–5 most relevant tools into the main LLM prompt.

## 5. MCP and prompt caching

Section 4 showed how tool calling and routers work, yet production systems hit two new hurdles: repeatedly rewriting tool connectors and paying repeatedly for long tool definitions. Section 5 (MCP and prompt caching) solves both.

**Plain definition:** This section covers two production foundations for tool systems: **MCP** so tool integrations are not rewritten repeatedly, and **prompt caching** so long tool definitions do not inflate API bills.

### Model Context Protocol (MCP)

**Plain definition:** **MCP** is a shared standard connecting AI apps to external services, so one service connector is written once and reused across many apps.

Without a shared standard, every LLM app has to rebuild connectors for every external service. MCP splits the work into two sides (Literature, MCP specification):

1. **MCP server:** wraps the service integration and business logic. It is written once.
2. **MCP client (host):** lives inside the user's app (chatbot, IDE, or agent) and connects to many MCP servers at once.

One MCP server can expose three things: **Tools** (functions the model calls), **Prompts** (workflow shortcuts), and **Resources** (data or documents the client reads).

### Prompt caching and prompt ordering

**Plain definition:** **Prompt caching** saves the processed static start of a prompt across requests so the server does not have to re-read it from scratch.

Many API providers discount cached input tokens by about 10 times. Cache lifetime (*time-to-live* / TTL) is typically 5 minutes or 1 hour. In Anthropic's docs, cache reads cost 0.1 times the full input price (Literature). On self-hosted servers like vLLM, the same trick is called *prefix caching* and cuts time to first token (TTFT).

Step by step, here is how to order a prompt so caching always hits (because caching only matches an exact shared prefix):

1. **First (always static):** place the system prompt and all tool definitions.
2. **Middle (rarely changes):** place user context such as profile or location.
3. **Last (always changes):** place the live date/time and the user's question.

Here is a worked cost example for 1,000 requests per day. Each request has 3,000 tokens of tool definitions + system prompt, 200 tokens of user context, and 100 tokens of question. Input costs $10 per million tokens and cached reads cost $1 per million tokens (Formula):

- **Wrong order (question or timestamp first):** no shared prefix exists. All $3,300 \times 1,000 = 3.3$ million tokens pay full price, costing **$33 per day**.
- **Right order (tool definitions first):** 3.0 million tokens read from cache ($3) and the remaining 0.3 million pay full price ($3). The total is **$6 per day**, saving about **82%**.

!!! warning "Common pitfalls"
    Putting a live timestamp that changes every second on line one of the system prompt breaks the cache for every request that follows. Move all changing fields to the end of the prompt.

## 6. Agents, harness, ReAct loop, compaction, and memory

Sections 2 through 5 gave the model documents (RAG) and tools (tool calling) for a single turn. Section 6 moves to the next stage: combining both inside a multi-step loop called an agent.

**Plain definition:** An **agent** combines a **Model + Harness** to break a task into multiple steps, call tools repeatedly, and check results until the job is done. If the model is a car engine, the *harness* is the rest of the car around it: tools, execution order, context trimming, memory, and permission rules.

At the heart of an agent sits the **ReAct** loop (*Reason + Act*, Yao et al. 2023). Step by step, here is how it handles *"Check tomorrow's meetings and send a summary"*:

1. **Observe:** the agent reads the user's request (or the tool result from the previous step).
2. **Plan:** the agent decides the first move: call the calendar tool to fetch tomorrow's schedule.
3. **Act:** the agent calls the calendar tool, then returns to **Observe** to read the schedule output.
4. **Repeat until done:** on the next cycle, the agent plans and executes a message-sending tool with the summary, then stops once finished.

### Compaction and memory

**Plain definition:** **Compaction** trims or summarizes conversation history when the context window fills up, while **memory** stores key facts so the agent remembers them in future sessions.

Three compaction methods are often combined on long tasks:

1. **Drop:** throw away old tool outputs that are no longer needed.
2. **Sliding window:** keep only the latest conversation turns.
3. **Summarize:** condense earlier turns into fixed buckets (current progress, constraints, remaining work, and file references), then continue from that summary.

For **memory**, the context window serves as short-term memory. Long-term memory across sessions is usually built in two ways: running RAG over past conversations, or giving the model a dedicated *memory tool* to save key facts for future sessions.

## 7. Coding agents, sub-agents, and the A2A protocol

Section 6 covered the general architecture of an agent (ReAct, compaction, and memory). Section 7 moves on to the most mature real-world application today, coding agents, plus standards for agents to communicate with each other.

**Plain definition:** A **coding agent** is a programming agent that reads files, runs terminal commands, and checks unit tests directly to solve software tasks.

Coding agents are the most mature kind of agent today because their execution environment gives clear, objective feedback. Step by step, here is how a coding agent fixes a bug (Literature, CME295 Lecture 6):

1. **Locate code with `grep`:** in code, function and variable names need exact matches rather than fuzzy semantic search like classic RAG. The agent guesses a few name variants and runs `grep` (a terminal command that searches for exact text inside files).
2. **Read project rules:** the agent reads `AGENTS.md` (a Markdown file of project conventions and test commands) or *Skills* (folders of prompt recipes and scripts for repeating workflows).
3. **Edit and test with auto-approval:** the agent edits files and runs unit tests. A smaller model checks whether a terminal command is safe to run on its own without prompting the user at every step.
4. **Iterate on failures:** the agent reads test error messages and adjusts the code until all tests pass.

Many developers also use **minimal harnesses (such as Pi)** to keep wrapper prompts lean so different models can be compared fairly.

Beyond a single coding agent, the field is growing in four directions:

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
