# Evaluating LLMs and agents

!!! info "Source"
    Summarized from [Stanford CME295](https://cme295.stanford.edu/) Lecture 7 (LLM evaluation) and its cited papers (see [References](#references)).

Across [Module 0](../lab/modul0.md) through [Module 7](../lab/modul7.md), we judge models using 2 numbers: `val_loss` and `bpb` (*bits-per-byte*). Both measure how well a model predicts the next word on held-out text. In Module 7, the modern architecture bundle (*modern recipe*, `10,979,328` parameters) reaches `val_loss = 2.8546` and `bpb = 1.2423` (Measured). The GPT-2 architecture bundle (*GPT-2 recipe*, `12,256,512` parameters) records `val_loss = 2.9932` and `bpb = 1.3027` (Measured).

`val_loss` works well for checking the model's basic learning stage. However, it cannot answer everyday questions once real people start using the AI. Are the answers actually helpful and safe? If the AI has to search documents and run math, does it pick the right steps without wasting money?

This page walks through 5 ways to measure LLM and agent quality. We start with human graders, move to automatic formulas, and finish with how to read public leaderboards without getting fooled by high scores.

!!! note "Companion Mini-Lab"
    This page focuses on the ideas and worked calculations. To run the hands-on experiments yourself (computing Cohen's kappa, ROUGE/BLEU/`pass@k`, testing AI judge biases, evaluating a mini-agent, and plotting a Pareto frontier), open [Module 8 · Evaluating LLMs and agents](../lab/modul8.md).

## Quick glossary

Before diving in, here are 8 key terms used throughout this page in plain English:

| Term | Plain-language meaning |
|---|---|
| **Prompt** | The question or instruction you type into an AI. |
| **Rubric** | A written grading checklist, like a teacher's guide for scoring essays. |
| **Cohen's kappa ($\kappa$)** | A score checking whether 2 graders truly agree, rather than matching by chance. |
| **Unit test** | A small script that automatically checks whether AI-written code runs without bugs. |
| **LLM-as-a-Judge** | Using a stronger AI as an automated judge to grade another AI's answers. |
| **Judge bias** | Unfair habits in an AI judge, such as always favoring the longest answer. |
| **Agent** | An AI that does more than reply with text; it can call tools (like a calculator or search) across multiple steps until a job is done. |
| **Benchmark** | A standard exam set used to compare many AI models side by side. |

Select any section below to jump directly to its explanation:

| Section | Question answered |
|---|---|
| [1. Human ratings & Cohen's kappa](#1-human-ratings-and-inter-rater-agreement) | When are 2 human graders consistent enough to trust? |
| [2. Rule-based metrics](#2-rule-based-and-automatic-metrics) | How do we grade code (`pass@k`) and summaries (BLEU, ROUGE, METEOR) automatically? |
| [3. LLM-as-a-Judge](#3-llm-as-a-judge) | How do we tune an AI judge and stop its 3 main biases? |
| [4. Agent evaluation](#4-agent-evaluation) | Why is the final answer not enough without checking steps and cost? |
| [5. Public benchmarks & Pareto frontier](#5-public-benchmarks-leaked-exams-benchmaxxing-and-the-pareto-frontier) | How do we avoid leaked exams and pick the best-balanced model? |

## 1. Human ratings and inter-rater agreement

Because `val_loss` cannot tell us whether an answer actually helps a user, we start with the most direct benchmark: **human rating**. Human rating is the practice of having people directly grade AI answers, used when 1 prompt has many valid ways to answer.

Grading an AI answer is much harder than grading a multiple-choice quiz. If you ask an AI to summarize a news article, tone, length, and sentence order can all differ. Because there is no 1 exact answer key, human grading remains the gold standard for free-form text (Literature).

Human graders usually do 1 of 2 tasks:

1. **Score on a scale (1–5):** a grader reads 1 answer and scores it against a rubric, checking clarity, factual accuracy, and completeness.
2. **Pick a winner (*pairwise*):** a grader reads 2 answers (A and B) to the same prompt and chooses the better one, or calls a tie. People find this easier because comparing 2 items is steadier than keeping a 1–5 scale consistent across hundreds of prompts.

There are 3 hurdles: human grading is expensive, slow, and subjective. Two people can give different labels to the exact same answer. Before trusting human labels, we first check how much the two graders actually agree.

### Why raw agreement percent can mislead

**Cohen's kappa** ($\kappa$) is a score that measures how well 2 graders agree after removing agreement caused by chance. It prevents us from being misled by a high raw match rate when graders are merely guessing.

Imagine 90% of answers are already good. Even if 2 graders guess "Good" randomly 90% of the time, they will still match by chance on $0.9 \times 0.9 + 0.1 \times 0.1 = 82\%$ of items (Formula).

Cohen's kappa works in 3 simple steps:

1. Measure how often 2 graders assign the same label (called $p_o$).
2. Estimate how often they would match by chance based on each grader's own habits (called $p_e$).
3. Subtract chance agreement from observed agreement, then divide by the remaining room above chance (Formula, Cohen 1960):

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

The number is easy to read:

- $\kappa = 1$ means both graders agree 100%.
- $\kappa = 0$ means they agree no better than random guessing.
- $\kappa < 0$ means they disagree even more often than chance predicts.

### Worked example: grading 50 answers

Suppose 2 graders review $N = 50$ AI answers in Indonesian. Each answer gets a **Good** or **Bad** label:

| Rater A \ Rater B | Good | Bad | Total A |
|---|---:|---:|---:|
| **Good** | 28 | 4 | 32 |
| **Bad** | 6 | 12 | 18 |
| **Total B** | 34 | 16 | **50** |

Here is the calculation (Formula):

First, find how often they agreed ($p_o$). Both agreed Good on 28 items and agreed Bad on 12 items:

$$p_o = \frac{28 + 12}{50} = \frac{40}{50} = 0.8000$$

Second, find how often they would agree by chance ($p_e$). Rater A picked Good on 32/50 = 0.64 of items, and Rater B on 34/50 = 0.68. For Bad, the shares are 18/50 = 0.36 and 16/50 = 0.32:

$$p_e = (0.64 \times 0.68) + (0.36 \times 0.32) = 0.4352 + 0.1152 = 0.5504$$

Third, plug both into Cohen's kappa:

$$\kappa = \frac{0.8000 - 0.5504}{1 - 0.5504} = \frac{0.2496}{0.4496} \approx 0.5552$$

At first glance they agreed on 80% of items ($p_o = 0.8000$). After adjusting for chance, $\kappa = 0.5552$ only lands in the **moderate** band. Here is the common guide from Landis and Koch (1977) (Literature):

| $\kappa$ range | Agreement level |
|---|---|
| $< 0.00$ | Worse than random guessing |
| $0.00 - 0.20$ | Slight |
| $0.21 - 0.40$ | Fair |
| $0.41 - 0.60$ | Moderate |
| $0.61 - 0.80$ | Substantial |
| $0.81 - 1.00$ | Almost perfect |

!!! warning "Common pitfall"
    Do not rely on human-labeled data for decisions if $\kappa < 0.60$. A low score almost always means the grading rubric is still vague. Clarify the rubric and add borderline examples before grading more data.

## 2. Rule-based and automatic metrics

Human grading is accurate for free-form text, yet slow and expensive when testing hundreds of prompt changes every week. For tasks with an objective right answer, such as runnable code or math problems, **rule-based metrics** remove that bottleneck by using deterministic programs or formulas without human judges.

Because a computer grades them directly, the process is far faster, cheaper, and gives the exact same result on every run.

### a. `pass@k` for grading code

**`pass@k`** measures the probability that at least 1 out of $k$ AI-written code solutions passes every unit test. It matters because models can generate multiple slightly different attempts for the same coding prompt.

If we only generate $k$ answers and check whether one passes, the score fluctuates with random sampling. The steadier method from the Codex paper uses 3 steps:

1. Ask the AI to generate $n$ candidate solutions for 1 problem (with $n \ge k$, such as $n = 10$).
2. Run all $n$ solutions through unit tests, then count how many pass ($c$) and how many fail ($n - c$).
3. Compute the probability that all $k$ chosen solutions fail, then subtract from $1$ to get the probability that at least 1 succeeds (Formula, Chen et al. 2021):

$$\text{pass@}k = \mathbb{E}_{\text{problem}} \left[ 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} \right]$$

Here, the combination symbol $\binom{n}{k}$ means the number of ways to pick $k$ solutions out of $n$ choices. If the number of failed answers ($n - c$) is smaller than $k$, it is impossible for all $k$ to fail, so $\text{pass@}k = 1$.

### Worked example: `pass@k` when $n = 10, c = 3$

Suppose for 1 coding task, an AI writes $n = 10$ solutions. Out of those, $c = 3$ pass all tests and $n - c = 7$ fail (Formula).

For `pass@1` (only 1 try allowed):

$$1 - \frac{\binom{7}{1}}{\binom{10}{1}} = 1 - \frac{7}{10} = 0.3000 \text{ (30.0\%)}$$

For `pass@3` (3 tries allowed):

$$1 - \frac{\binom{7}{3}}{\binom{10}{3}} = 1 - \frac{35}{120} = 1 - 0.2917 = 0.7083 \text{ (70.8\%)}$$

For `pass@5` (5 tries allowed):

$$1 - \frac{\binom{7}{5}}{\binom{10}{5}} = 1 - \frac{21}{252} = 1 - 0.0833 = 0.9167 \text{ (91.7\%)}$$

Watch that jump: success climbs from 30.0% to 91.7% once the system gets 5 tries. In short, `pass@1` measures one-shot reliability. Meanwhile, `pass@k` shows how much capability you unlock when pairing the AI with an automatic checker.

### b. Measuring word overlap: BLEU, ROUGE, and METEOR

**BLEU**, **ROUGE**, and **METEOR** are automatic formulas that grade translations or summaries by counting how many words match a reference text.

You can see how they differ in 3 simple steps on `"pembangkit listrik tenaga uap memakai batubara"` (reference) vs `"pembangkit listrik tenaga uap bersih"` (AI answer):

1. **BLEU** checks what share of the AI's words appear in the reference (**precision**), then penalizes answers that are too short.
2. **ROUGE** checks what share of the reference words appear in the AI's summary (**recall**).
3. **METEOR** combines both while weighting recall higher, handling synonyms, and penalizing fragmented word order.

In the table below, an **n-gram** means a sequence of $n$ consecutive words, such as 1 word for a 1-gram or 2 consecutive words for a 2-gram. Here is how the three classic NLP metrics compare (Literature):

| Metric | Main focus | Core formula | Strengths | Weaknesses |
|---|---|---|---|---|
| **BLEU** (Papineni et al., 2002) | Word **precision** + penalty if too short (BP) | $\text{BP} \cdot \exp\left(\sum w_n \log p_n\right)$ | Fast, classic standard for translation | Misses synonyms; ignores whether key points were missed |
| **ROUGE** (Lin, 2004) | Word **recall** (ROUGE-1/2) & longest matching sequence (ROUGE-L) | $\text{ROUGE-N} = \frac{\text{overlap } n\text{-gram}}{\text{total reference } n\text{-grams}}$ (often F1) | Good for checking if a summary covers key points | Easy to game by copying; blind to wrong facts |
| **METEOR** (Banerjee & Lavie, 2005) | Blend of precision & recall ($R$ weighted $9\times$) + synonyms + order penalty | $F_{\text{mean}} = \frac{10PR}{R + 9P}$, $\text{METEOR} = F_{\text{mean}}(1 - \text{Pen})$ | Matches human ratings better than BLEU | Needs per-language synonym lists; still weak for reasoning |

### Worked example: BLEU-1, ROUGE-1, and METEOR

Let us compare 1 reference sentence (6 words) with 1 AI candidate sentence (5 words):

- **Reference** ($L_r = 6$ words): `"pembangkit listrik tenaga uap memakai batubara"`
- **Candidate** ($L_c = 5$ words): `"pembangkit listrik tenaga uap bersih"`

There are $m = 4$ matching words (`pembangkit`, `listrik`, `tenaga`, `uap`). All four sit in order without a break, so the number of chunks (*chunk*) is 1.

Let us compute each metric one by one (Formula).

1. **Precision ($P$) and Recall ($R$):** Precision checks what share of the AI's words match (4 out of 5). Recall checks what share of the reference words the AI covered (4 out of 6):

$$P = \frac{4}{5} = 0.8000, \qquad R = \frac{4}{6} = 0.6667$$

2. **ROUGE-1 F1:** the harmonic mean of Precision and Recall:

$$\text{ROUGE-1 F1} = \frac{2 \cdot P \cdot R}{P + R} = \frac{2 \times 0.8000 \times 0.6667}{0.8000 + 0.6667} = 0.7273$$

3. **BLEU-1:** because the AI answer is shorter than the reference ($L_c < L_r$), precision is multiplied by a brevity penalty (BP):

$$\text{BP} = \exp\left(1 - \frac{L_r}{L_c}\right) = \exp\left(1 - \frac{6}{5}\right) = \exp(-0.2) = 0.8187$$

$$\text{BLEU-1} = \text{BP} \times P = 0.8187 \times 0.8000 = 0.6550$$

4. **METEOR:** blends $P$ and $R$ with more weight on Recall, then subtracts a penalty if the matching words are split apart ($\text{Pen} = 0.5 \times (\text{chunk}/m)^3$):

$$F_{\text{mean}} = \frac{10 \times 0.8000 \times 0.6667}{0.6667 + 9 \times 0.8000} = \frac{5.3333}{7.8667} = 0.6780$$

$$\text{Pen} = 0.5 \times \left(\frac{1}{4}\right)^3 = 0.5 \times \frac{1}{64} = 0.0078$$

$$\text{METEOR} = 0.6780 \times (1 - 0.0078) = 0.6727$$

!!! warning "Common pitfall"
    Look at that example: `"pembangkit listrik tenaga uap bersih"` earns a high ROUGE-1 F1 (`0.7273`), even though it misses the reference fact. Worse, if the AI wrote `"pembangkit listrik tenaga uap tidak memakai batubara"`, the score would climb even higher while flipping the meaning by 100%. Never use BLEU or ROUGE alone to check facts.

## 3. LLM-as-a-Judge

Rule-based metrics are fast and cheap, yet surface overlap formulas like ROUGE cannot judge open-ended essays or factual accuracy. Sitting between costly human graders and rigid word formulas, **LLM-as-a-Judge** offers a practical middle ground by using a stronger AI model as an automated grader (Literature, Zheng et al. 2023).

### a. Two grading styles: Pointwise vs Pairwise

When building an AI judge, there are 2 main grading formats: scoring a single answer (*pointwise*) or comparing 2 answers side by side (*pairwise*).

Suppose we want to grade news summaries written by 2 models:

1. In **Pointwise (one answer at a time)**, the AI judge reads 1 prompt and 1 answer, then assigns an absolute score (like 1–5 or Pass/Fail). Cost grows cleanly as $O(M)$ for $M$ models, but score standards often drift between easy and hard prompts.
2. In **Pairwise (comparing 2 answers)**, the AI judge reads 1 prompt plus 2 answers (A and B), then picks a winner (A, B, or Tie). This is steadier and tracks human preference better, especially when quality differences are small.
3. If a reference answer is available, both modes can include it (*reference-guided*) so the judge is not misled by factual errors.

### b. Tuning the AI judge (*prompt hillclimbing*) and JSON format

**Prompt hillclimbing** is the iterative process of refining an AI judge's instructions so its decisions match human graders more closely. **Structured outputs** force the judge to reply in strict JSON format so scripts can parse scores reliably.

```mermaid
flowchart LR
    A["1. Build 50-100 human-labeled\nvalidation examples (high kappa)"] --> B["2. Write initial rubric +\nask for reasoning (CoT)"]
    B --> C["3. Measure judge vs\nhuman agreement (kappa)"]
    C --> D{"4. Inspect\ndisagreements"}
    D -- "Refine rubric /\nadd few-shot" --> B
    D -- "kappa plateaus" --> E["5. Final check on\nheld-out test set"]
```

The loop has 5 steps:

1. Gather 50–100 examples already graded by humans with high agreement ($\kappa$).
2. Write a clear rubric. Ask the AI judge to write a short reason first (*chain-of-thought*) before giving the final score.
3. Measure how well the AI judge agrees with humans using Cohen's kappa.
4. Check where they still disagree. Tighten the rubric or add examples, then repeat until $\kappa$ stops rising.
5. Finally, test the judge on fresh examples (*held-out test set*) never seen during tuning. This makes sure the judge did not just memorize the practice set.

So evaluation scripts can read judge scores without breaking, force the judge to reply in a strict format (**structured outputs**), such as JSON:

```json
{
  "reason": "Answer B directly answers the core question without repeating sentences.",
  "score_a": 3,
  "score_b": 4,
  "winner": "B"
}
```

### c. Three main AI judge biases and how to stop them

**Judge bias** is an unfair habit in an AI judge that pulls scores away from true answer quality.

As a concrete example, here is how **position bias** happens and gets caught in 3 steps:

1. We show Model A's answer first and Model B's answer second (`(A, B)`), and the judge picks A.
2. We swap the order to `(B, A)` with the exact same text, and the judge suddenly flips to B.
3. Because the winner changed purely from display order, neither model earns a win and the pair must be marked as a **Tie**.

Zheng et al. (2023) summarize 3 systematic biases in AI judges and how to mitigate them (Literature):

| Bias type | What goes wrong | How to prevent it |
|---|---|---|
| **Position bias** | The judge favors whichever answer appears first, even when it is weaker. | **Position swapping:** grade every pair 2 times, `(A, B)` then `(B, A)`. Count a win only when both orders agree. If it flips, mark a **Tie** and report the *flip rate*. |
| **Verbosity bias** | The judge gives higher scores to longer, bullet-heavy, confident-sounding answers even when padded. | Add a strict rubric rule penalizing filler and repetition, or compare answers of similar length. |
| **Self-enhancement bias** | The judge prefers answers written by itself or the same model family because the style feels familiar. | Use a judge from a **different model family**, hide model names (*blind evaluation*), or use a panel of judges and take the majority vote. |

### Worked example: measuring position bias

Suppose we compare Model A against Model B across 20 question pairs:

- In `(A, B)` order, the judge picks A 14 times and B 6 times.
- When swapped to `(B, A)` order, the judge picks A only 8 times and B 12 times.
- In total, 6 pairs **flipped** their winner just because the display order changed.

That gives a **flip rate** of $6 / 20 = 30\%$ (Formula). Without swapping positions, we would wrongly conclude Model A strongly outperformed B (70% vs 30%). Once the 6 inconsistent pairs are marked as Ties, the real margin is much smaller: 8 wins for A, 6 wins for B, and 6 Ties.

!!! warning "Common pitfall"
    Never use the same model both to write answers and to judge its own tuning runs. Scores can rise simply because the judge likes its own writing style, not because the answers actually got better.

<div class="viz" data-viz="eval-bias"></div>

## 4. Agent evaluation

All of the methods above evaluate AI answers in 1 single turn. Once a model is connected to tools like search engines or calculators, we need **agent evaluation** to test reliability across multiple steps. Single-turn grading is not enough because failures often happen midway through the chain of actions.

Imagine an agent is asked: *"What is the 11% tax on product X from the catalog?"* Its workflow runs through 3 steps:

1. The agent calls a catalog search tool to look up product X's price.
2. The agent calls a calculator tool to compute 11% of that price.
3. The agent reads the calculator output and writes the final answer for the user.

Because of this multi-step chain, agent evaluation splits into 2 views:

1. **Outcome-based evaluation:** checks whether the real job actually succeeded. In coding benchmarks like SWE-bench, graders do not care how nice the explanation sounds; they check whether the code patch passes every unit test.
2. **Trajectory-based evaluation:** checks the path the agent took from start to finish. Two agents can both get the right answer. Yet Agent 1 might finish in 2 tool calls and 1.8 seconds, while Agent 2 loops for 9 steps and burns 5× more tokens.

4 main numbers are tracked when grading agents (Literature):

- **Outcome success rate:** what percent of tasks truly reach the right final state.
- **Tool-use accuracy:** whether the agent picks the right tool, sends valid input formats, and recovers when a tool returns an error.
- **Trajectory efficiency:** average step count and share of wasted tool calls.
- **Cost and speed per solved task:** total tokens, wait for first token (TTFT), time between tokens (TPOT), and total time divided by solved tasks.

### Worked example: cost per solved task

Suppose 2 agent setups are tested on 100 search-and-math tasks:

| Agent | Tasks solved | Average steps | Average cost per task | Cost per solved task |
|---|---:|---:|---:|---:|
| **Fast Agent** | 60% (60/100) | 2.4 | $0.015 | $(100 \times 0.015) / 60 = \$0.025$ |
| **Reflective Agent** | 75% (75/100) | 6.0 | $0.045 | $(100 \times 0.045) / 75 = \$0.060$ |

The Reflective Agent solves 15 more tasks. However, the real cost for every 1 solved task jumps 2.4× higher (Formula: $0.060 / 0.025 = 2.4$). Looking at success and cost side by side lets a team decide whether a 15% accuracy boost is worth the extra bill and wait time.

!!! warning "Common pitfall"
    Do not force an agent into 1 rigid sequence of steps. If 2 different tool orders are both valid and reach the right end state, pass both based on the final outcome. Use step count and cost to judge efficiency.

## 5. Public benchmarks, leaked exams, benchmaxxing, and the Pareto frontier

Once you know how to evaluate text quality and agent reliability internally, the final step before production deployment is comparing external candidate models. That requires reading **public benchmarks** critically so inflated scores do not distort model selection.

Public **benchmarks** are standard exams for comparing many AI models at once. There are general knowledge tests (MMLU, GPQA), math contests (AIME), coding agents (SWE-bench), human voting boards (Chatbot Arena / LMArena), and sites like **Artificial Analysis** that compare quality, speed (`tok/s`), and price (Literature).

Public leaderboards help as a quick filter, but they hide 2 big traps:

1. **Data contamination (leaked exams):** public test questions or answers slip into training data. The model then looks smart by memorizing answers instead of thinking. The fix is to use rotating exams (like LiveBench) and keep a private test set of your own (*private held-out eval*).
2. **Benchmaxxing (chasing exam scores):** Goodhart's Law says, *"When a measure becomes a target, it ceases to be a good measure."* Teams can tune a model narrowly just to climb public charts, while real user experience barely improves.

### Pareto frontier: balancing quality, speed, and cost

The **Pareto frontier** is the boundary of best candidate models when balancing 2 competing goals at once, such as quality versus speed or cost. A model that no other option beats on both axes is **Pareto-optimal**, while one beaten on both axes is **dominated**.

Selecting models with a Pareto frontier follows 3 steps:

1. Measure quality (such as `val_loss`) and speed (`tok/s`) for every candidate on your own test set.
2. Compare pairs of models: if Model C is both slower **and** less accurate than Model A, drop Model C as dominated.
3. Keep only models that lead on at least one axis (for instance, A is fastest and B is most accurate), then choose based on your product budget and latency goals.

### Real example from Module 7 lab results

The table below uses real measurements from Module 7 on an RTX 4050 6 GB GPU (Measured):

| Local model (Indonesian Wikipedia / IDWiki BPE 4k) | Parameters | `val_loss` | `bpb` | Batch-16 decode speed (`tok/s`) | Batch-16 KV cache memory (`MB`) | Pareto status (quality vs speed) |
|---|---:|---:|---:|---:|---:|---|
| `ckpt/modul7_gpt2.pt` | 12,256,512 | 2.9932 | 1.3027 | **6,131** | 72.0 | **Pareto-optimal** (faster) |
| `ckpt/modul7_modern.pt` | 10,979,328 | **2.8546** | **1.2423** | 3,665 | **24.0** | **Pareto-optimal** (more accurate & 3× less memory) |

Both models sit on the Pareto frontier. The modern recipe wins on language quality (`val_loss` 2.8546 vs 2.9932) and cuts KV cache memory 3× (24.0 MB vs 72.0 MB via 2-head GQA). Meanwhile, the GPT-2 recipe wins on raw decode speed in standard PyTorch (6,131 vs 3,665 `tok/s`). If a third model had `val_loss` 3.05 and speed 3,000 `tok/s`, it would be **dominated** by both.

!!! warning "Common pitfall"
    Never pick a production model just because it ranks number 1 on 1 public chart. Plot a Pareto frontier on your own private test set so you can clearly see whether paying more actually buys better answers.

## Summary

| Evaluation layer | Core metric / method | When to use | Main risk to watch |
|---|---|---|---|
| Human ratings | Scale 1–5, pairwise, Cohen's kappa ($\kappa$) | Free-form text, building gold reference sets | Vague rubrics ($\kappa < 0.60$), costly and slow |
| Rule-based | `pass@k`, BLEU, ROUGE, METEOR | Code with unit tests, math, quick word-overlap checks | High word match with flipped meaning |
| LLM-as-a-Judge | Pointwise/pairwise, prompt hillclimbing, JSON | Grading many open-ended answers automatically | Position, verbosity, and self-enhancement bias |
| Agent evaluation | Final outcome, tool accuracy, cost per solved task | Multi-step agents with search and tools | Rigid trajectory checks or ignoring cost |
| Benchmarks & selection | Private evals, Pareto frontier | Picking candidate models before launch | Leaked exams (contamination) and benchmaxxing |

## Exercises

??? question "1. Two raters grade 40 model answers as Good/Bad. They agree Good on 20 cases and agree Bad on 10 cases. Rater A marks Good on 6 cases that B marks Bad, and B marks Good on 4 cases that A marks Bad. Compute p_o, p_e, and Cohen's kappa."
    Total A: Good = 26 (0.65), Bad = 14 (0.35). Total B: Good = 24 (0.60), Bad = 16 (0.40). Observed agreement $p_o = (20 + 10) / 40 = 0.7500$. Chance agreement $p_e = (0.65 \times 0.60) + (0.35 \times 0.40) = 0.3900 + 0.1400 = 0.5300$. Thus $\kappa = (0.7500 - 0.5300) / (1 - 0.5300) = 0.2200 / 0.4700 \approx 0.4681$ (moderate band, so the rubric still needs tightening).

??? question "2. A model generates n = 8 solutions for 1 coding problem, and c = 2 pass all unit tests. Compute the unbiased pass@1 and pass@2 estimators."
    Failed solutions: $n - c = 6$. For `pass@1`: $1 - \binom{6}{1}/\binom{8}{1} = 1 - 6/8 = 0.2500$ (25.0%). For `pass@2`: $1 - \binom{6}{2}/\binom{8}{2} = 1 - 15/28 = 13/28 \approx 0.4643$ (46.4%).

??? question "3. Why are BLEU-1 and ROUGE-1 unsafe to use alone for factual accuracy?"
    Both only count word (*n-gram*) overlap, not meaning. Adding a single word like "not" or swapping a key number barely dents word overlap while flipping factual truth by 100%.

??? question "4. In a pairwise LLM-as-a-Judge test on 50 pairs, (A, B) order picks A 35 times while reversed (B, A) order picks A 25 times, with 14 pairs flipping winner. What is the flip rate and what does it mean?"
    Flip rate $= 14 / 50 = 28\%$. More than a quarter of the judge's decisions depend on display position rather than answer quality. All 14 flipped pairs must be recorded as Ties so Model A's lead is not inflated.

??? question "5. Model X reaches 80% task accuracy at $0.04 per task, while Model Y reaches 72% accuracy at $0.05 per task. Which model is dominated on the Pareto frontier?"
    Model Y is dominated by Model X. Model X is both more accurate (80% vs 72%) and cheaper ($0.04 vs $0.05 per task), giving a much lower cost per solved task ($0.0500 vs $0.0694).

## References

- Stanford CME295, [course site](https://cme295.stanford.edu/), Lecture 7: *LLM Evaluation* ([lecture video](https://youtu.be/uoSynlTDyMs)).
- Cohen (1960). *A Coefficient of Agreement for Nominal Scales*. Educational and Psychological Measurement.
- Landis and Koch (1977). *The Measurement of Observer Agreement for Categorical Data*. Biometrics.
- Papineni et al. (2002). [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/). ACL.
- Lin (2004). [ROUGE: A Package for Automatic Evaluation of Summaries](https://aclanthology.org/W04-1013/). ACL Workshop.
- Banerjee and Lavie (2005). [METEOR: An Automatic Metric for MT Evaluation with Improved Correlation with Human Judgments](https://aclanthology.org/W05-0909/). ACL Workshop.
- Chen et al. (2021). [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374).
- Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685). NeurIPS.
- Artificial Analysis, [artificialanalysis.ai](https://artificialanalysis.ai/), independent comparison of LLM quality, speed, and pricing.
