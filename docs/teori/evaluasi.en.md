# Evaluating LLMs and agents

!!! info "Source"
    Compiled from the author's study notes on [Stanford CME295](https://cme295.stanford.edu/) Lecture 7 (LLM evaluation), plus the papers it cites (listed under [References](#references)). The text is written in our own words, and the diagrams are our own.

Across [Module 0](../lab/modul0.md) through [Module 7](../lab/modul7.md), every architecture and training choice is measured using `val_loss` and *bits-per-byte* (`bpb`) on the IDWiki validation set. In Module 7, the modern recipe (`10,979,328` parameters) reaches `val_loss = 2.8546` and `bpb = 1.2423` (Measured), lower than the GPT-2 recipe (`12,256,512` parameters) at `val_loss = 2.9932` and `bpb = 1.3027` (Measured).

`val_loss` is great for tracking how well a model compresses text during pretraining. The catch is that `val_loss` stops answering the questions that matter once a model enters real use. After fine-tuning and alignment, are the answers actually helpful and safe? After quantization or serving optimizations, does real-world answer quality drop? And once the model is wired into RAG, tool calling, and an agent loop, does the agent finish tasks without burning tokens or calling the wrong function?

This page maps the five layers of modern LLM evaluation, from human ratings to reading public benchmarks without falling into score chasing.

!!! note "Companion Mini-Lab"
    This page covers the theory and worked calculations. The full hands-on evaluation lab (computing Cohen's kappa, ROUGE/BLEU/`pass@k`, testing LLM-as-a-Judge biases, evaluating a local mini-agent, and plotting a Pareto frontier from Module 7 checkpoints) is available in [Module 8 · Evaluating LLMs and agents](../lab/modul8.md).

| Part | Question |
|---|---|
| 1. Human ratings & Cohen's kappa | When are human labels consistent enough to trust? |
| 2. Rule-based metrics | How do we grade code (`pass@k`) and reference text (BLEU, ROUGE, METEOR) automatically? |
| 3. LLM-as-a-Judge | How do we tune an automated judge prompt and curb its three main biases? |
| 4. Agent evaluation | Why is final outcome not enough without measuring trajectory, tools, and cost? |
| 5. Public benchmarks & Pareto frontier | How do we avoid data contamination, benchmaxxing, and pick a balanced model? |

## 1. Human ratings and inter-rater agreement

Evaluating an LLM is very different from evaluating a traditional classifier. For an open-ended prompt like summarizing a report or writing a technical explanation, many different answers can all be right with different styles, lengths, and structures. Because there is no single ground-truth string, human judgment remains the gold standard for free-form text tasks (Literature).

In practice, human evaluation usually takes one of two forms:

1. **Absolute rating (Likert 1–5):** a rater scores a single answer against a written rubric covering clarity, factual accuracy, and completeness.
2. **Pairwise preference:** a rater sees two answers (A and B) to the same prompt and picks the better one (or a tie). This is usually more consistent because people find relative comparisons easier than keeping an absolute scale steady across hundreds of items.

The main hurdles are cost, speed, and subjectivity. Two human raters can assign different labels to the exact same answer. Before using a human-labeled dataset to make decisions or to calibrate an automated judge, we must measure **inter-rater agreement**.

### Why raw agreement can mislead

Raw percentage agreement ($p_o$) often looks reassuring even when raters barely agree beyond luck. Imagine a pool of answers where 90% are genuinely good. Two raters guessing randomly with a 90% tendency to label "Good" will still agree by pure chance on $0.9 \times 0.9 + 0.1 \times 0.1 = 82\%$ of items (Formula).

**Cohen's kappa** ($\kappa$) corrects for this by subtracting expected chance agreement ($p_e$) from observed agreement (Formula, Cohen 1960):

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

Where:

- $p_o$: proportion of items where Rater A and Rater B give the same label.
- $p_e$: proportion of agreement expected by chance given each rater's marginal totals.

A value of $\kappa = 1$ means perfect agreement, $\kappa = 0$ means agreement no better than random guessing at each rater's base rate, and $\kappa < 0$ means the two raters disagree more often than chance predicts.

### Worked example: 2×2 contingency table

Suppose two raters evaluate $N = 50$ model answers in Indonesian with binary labels **Good** or **Bad**:

| Rater A \ Rater B | Good | Bad | Total A |
|---|---:|---:|---:|
| **Good** | 28 | 4 | 32 |
| **Bad** | 6 | 12 | 18 |
| **Total B** | 34 | 16 | **50** |

Step-by-step calculation (Formula):

1. **Observed agreement ($p_o$):** both raters agree on 28 "Good" items and 12 "Bad" items:
   $$p_o = \frac{28 + 12}{50} = \frac{40}{50} = 0.8000$$
2. **Chance agreement ($p_e$):** Rater A labels "Good" 32/50 = 0.64 of the time and Rater B 34/50 = 0.68. For "Bad", the rates are 18/50 = 0.36 and 16/50 = 0.32:
   $$p_e = (0.64 \times 0.68) + (0.36 \times 0.32) = 0.4352 + 0.1152 = 0.5504$$
3. **Cohen's kappa ($\kappa$):**
   $$\kappa = \frac{0.8000 - 0.5504}{1 - 0.5504} = \frac{0.2496}{0.4496} \approx 0.5552$$

Even though both raters appear to agree on 80% of samples ($p_o = 0.8000$), after adjusting for chance, $\kappa = 0.5552$ only reaches the **moderate** band. The standard interpretation scale comes from Landis and Koch (1977) (Literature):

| $\kappa$ range | Agreement interpretation |
|---|---|
| $< 0.00$ | Worse than random guessing |
| $0.00 - 0.20$ | Slight |
| $0.21 - 0.40$ | Fair |
| $0.41 - 0.60$ | Moderate |
| $0.61 - 0.80$ | Substantial |
| $0.81 - 1.00$ | Almost perfect |

!!! warning "Common pitfall"
    Do not train an LLM-as-a-Judge or draw experiment conclusions from human-labeled data if $\kappa < 0.60$. A low $\kappa$ almost always means the grading rubric is still vague. Tighten the rubric definitions and add edge-case examples before paying to label more samples.

## 2. Rule-based and automatic metrics

When a task has an objective right answer, such as runnable code, math problems with a single final number, or translations with standard references, rule-based metrics are far faster, cheaper, and fully deterministic compared to human raters.

### a. `pass@k` for execution-based evaluation

In code generation or reasoning tasks, models are often sampled with *temperature* $> 0$ to produce multiple candidate solutions. The `pass@k` metric measures the probability that **at least 1** of $k$ candidate solutions passes every unit test.

Generating only $k$ samples per problem and checking whether any passes has high variance. A much steadier approach is to generate $n \ge k$ samples per problem, count how many pass all tests ($c$), and apply the **unbiased estimator** from the Codex paper (Formula, Chen et al. 2021):

$$\text{pass@}k = \mathbb{E}_{\text{problem}} \left[ 1 - \frac{\binom{n - c}{k}}{\binom{n}{k}} \right]$$

The intuition is direct: $\frac{\binom{n-c}{k}}{\binom{n}{k}}$ is the probability of picking $k$ samples that **all fail** out of $n$ total samples (since $n - c$ samples failed). Subtracting that from $1$ gives the probability that at least 1 sample succeeds. When $n - c < k$, it is impossible for all $k$ samples to fail, so $\binom{n-c}{k} = 0$ and $\text{pass@}k = 1$.

### Worked example: `pass@k` for $n = 10, c = 3$

Suppose for 1 coding problem, a model generates $n = 10$ candidates and $c = 3$ pass all unit tests (meaning $n - c = 7$ fail) (Formula):

- **`pass@1`:**
  $$1 - \frac{\binom{7}{1}}{\binom{10}{1}} = 1 - \frac{7}{10} = 0.3000 \text{ (30.0\%)}$$
- **`pass@3`:**
  $$1 - \frac{\binom{7}{3}}{\binom{10}{3}} = 1 - \frac{35}{120} = 1 - 0.2917 = 0.7083 \text{ (70.8\%)}$$
- **`pass@5`:**
  $$1 - \frac{\binom{7}{5}}{\binom{10}{5}} = 1 - \frac{21}{252} = 1 - 0.0833 = 0.9167 \text{ (91.7\%)}$$

Success probability jumps from 30.0% to 91.7% once the system can try 5 candidates and filter them with unit tests. In practice, `pass@1` reflects single-shot reliability, while `pass@k` at larger $k$ shows how much capability can be unlocked when pairing the model with a verifier or test-time compute.

### b. Text-overlap metrics: BLEU, ROUGE, and METEOR

For machine translation and summarization, classic NLP literature relies on *n-gram* overlap against reference texts (Literature):

| Metric | Main focus | Core formula | Strengths | Weaknesses |
|---|---|---|---|---|
| **BLEU** (Papineni et al., 2002) | *n-gram* **precision** + brevity penalty (BP) | $\text{BP} \cdot \exp\left(\sum w_n \log p_n\right)$ | Fast, historic standard for machine translation | Blind to synonyms and paraphrases; ignores recall |
| **ROUGE** (Lin, 2004) | *n-gram* **recall** (ROUGE-1/2) & Longest Common Subsequence (ROUGE-L) | $\text{ROUGE-N} = \frac{\text{overlap } n\text{-gram}}{\text{total reference } n\text{-grams}}$ (often reported as F1) | Good for checking topic coverage in summaries | Easily gamed by copy-pasting; ignores factual correctness |
| **METEOR** (Banerjee & Lavie, 2005) | Weighted harmonic mean of precision & recall ($R$ weighted $9\times$) + synonyms/stemming + fragmentation penalty | $F_{\text{mean}} = \frac{10PR}{R + 9P}$, $\text{METEOR} = F_{\text{mean}}(1 - \text{Pen})$ | Better human correlation than BLEU; sensitive to synonyms and phrase order | Needs per-language stemmer or synonym tables; still weak for open reasoning |

### Worked example: BLEU-1, ROUGE-1, and METEOR

Take a short pair of sentences with 6 words in the reference and 5 words in the candidate:

- **Reference** ($L_r = 6$ words): `"pembangkit listrik tenaga uap memakai batubara"`
- **Candidate** ($L_c = 5$ words): `"pembangkit listrik tenaga uap bersih"`

There are $m = 4$ matching unigrams (`pembangkit`, `listrik`, `tenaga`, `uap`). All four words appear contiguously in order, forming 1 unbroken sequence (*chunk* $= 1$).

Step-by-step calculation (Formula):

1. **Unigram precision and recall:**
   $$P = \frac{4}{5} = 0.8000, \qquad R = \frac{4}{6} = 0.6667$$
2. **ROUGE-1 F1:**
   $$\text{ROUGE-1 F1} = \frac{2 \cdot P \cdot R}{P + R} = \frac{2 \times 0.8000 \times 0.6667}{0.8000 + 0.6667} = 0.7273$$
3. **BLEU-1 with Brevity Penalty** since the candidate is shorter than the reference ($L_c < L_r$):
   $$\text{BP} = \exp\left(1 - \frac{L_r}{L_c}\right) = \exp\left(1 - \frac{6}{5}\right) = \exp(-0.2) = 0.8187$$
   $$\text{BLEU-1} = \text{BP} \times P = 0.8187 \times 0.8000 = 0.6550$$
4. **METEOR** (without extra synonym tables, fragmentation penalty $\text{Pen} = 0.5 \times (\text{chunk}/m)^3$):
   $$F_{\text{mean}} = \frac{10 \times 0.8000 \times 0.6667}{0.6667 + 9 \times 0.8000} = \frac{5.3333}{7.8667} = 0.6780$$
   $$\text{Pen} = 0.5 \times \left(\frac{1}{4}\right)^3 = 0.5 \times \frac{1}{64} = 0.0078$$
   $$\text{METEOR} = 0.6780 \times (1 - 0.0078) = 0.6727$$

!!! warning "Common pitfall"
    The candidate `"pembangkit listrik tenaga uap bersih"` scores `0.7273` on ROUGE-1 F1 even though it misses the core fact of the reference. Worse, changing the candidate to `"pembangkit listrik tenaga uap tidak memakai batubara"` would push word overlap even higher while reversing the meaning completely. For fact checking or open-ended tasks, never rely on BLEU or ROUGE alone.

## 3. LLM-as-a-Judge

Many real tasks sit in the middle: too open-ended for BLEU/ROUGE, yet too slow or costly to grade by hand every time we tweak a prompt or checkpoint. The industry standard is to use a stronger LLM as an automated grader, known as **LLM-as-a-Judge** (Literature, Zheng et al. 2023).

### a. Grading modes: Pointwise vs Pairwise

Two main patterns dominate judge design:

- **Pointwise (single-answer grading):** the judge sees 1 prompt and 1 answer, then assigns an absolute score (such as 1–5 or Pass/Fail) from a rubric. Cost scales linearly as $O(M)$ for $M$ models. The downside is calibration drift: a score of 4 on a hard question rarely means the same thing as a 4 on an easy question.
- **Pairwise (head-to-head comparison):** the judge receives 1 prompt along with 2 answers (A and B) and picks a winner (A, B, or Tie). Relative judgment is usually steadier and closer to human preference, especially when quality differences are subtle. When a reference answer exists, either mode can run *reference-guided* so the judge is less likely to be fooled by factual hallucinations.

### b. Prompt hillclimbing and structured outputs

A reliable automated judge is rarely written in one shot. The workflow recommended in CME295 Lecture 7 is **prompt hillclimbing** grounded in human validation data:

```mermaid
flowchart LR
    A["1. Build 50-100 human-labeled\nvalidation examples (high kappa)"] --> B["2. Write initial rubric +\nask for reasoning (CoT)"]
    B --> C["3. Measure judge vs\nhuman agreement (kappa)"]
    C --> D{"4. Inspect\ndisagreements"}
    D -- "Refine rubric /\nadd few-shot" --> B
    D -- "kappa plateaus" --> E["5. Final check on\nheld-out test set"]
```

The steps:

1. Build a small human-labeled validation set (around 50–100 examples with high inter-rater $\kappa$).
2. Write a crisp rubric and instruct the judge to write a brief rationale first (*chain-of-thought*) before outputting the final score.
3. Measure agreement between the judge and human labels using Cohen's kappa or rank correlation.
4. Inspect failure cases, tighten rubric criteria or add few-shot examples, and repeat until $\kappa$ stops climbing.
5. Run a final check on a held-out test set never touched during prompt tuning so the rubric does not overfit the validation examples.

To let evaluation scripts parse results cleanly without breaking on phrasing changes, enforce **structured outputs** via strict JSON schemas (*constrained decoding* or *JSON schema*). Minimal schema example:

```json
{
  "reason": "Answer B directly answers the core question without repeating sentences.",
  "score_a": 3,
  "score_b": 4,
  "winner": "B"
}
```

### c. Three systematic biases and how to mitigate them

Zheng et al. (2023) and CME295 L7 highlight three systematic biases in LLM-as-a-Judge that can flip experiment conclusions if left unchecked (Literature):

| Bias type | Field symptom | Concrete mitigation |
|---|---|---|
| **Position bias** | The judge favors whichever answer appears first (or in a fixed slot) regardless of quality. | **Position swapping:** run every pair 2 times in `(A, B)` and `(B, A)` order. Count a win only when both orders agree; otherwise record a **Tie** and report the *flip rate*. |
| **Verbosity bias** | The judge awards higher scores to longer, bullet-heavy, or confident-sounding answers even when padded or wrong. | Add explicit rubric instructions penalizing filler and repetition; use length-controlled evaluation or compare answers within similar length caps. |
| **Self-enhancement bias** | The judge prefers outputs generated by itself or the same model family due to shared style and token distributions. | Use a judge from a **different model family** than the models under test, hide model identities (*blind evaluation*), or run a multi-judge panel (*LLM jury*) with majority voting. |

### Worked example: measuring position bias with swapping

Suppose we compare Model A and Model B across 20 prompt pairs:

- In `(A, B)` order, the judge picks A 14 times and B 6 times.
- When swapped to `(B, A)` order, the judge picks A only 8 times and B 12 times.
- Checking pair by pair shows 6 pairs **flipped** their winner purely because the display order changed.

The **flip rate** is $6 / 20 = 30\%$ (Formula). Without position swapping, we would wrongly conclude Model A won decisively (70% vs 30%). Once inconsistent pairs are marked as Ties, the real margin is much narrower: 8 wins for A, 6 wins for B, and 6 Ties.

!!! warning "Common pitfall"
    Never use the same model both to generate answers and to grade its own fine-tuning experiments. Without controlling self-enhancement bias, higher judge scores often reflect style alignment rather than real quality gains.

<div class="viz" data-viz="eval-bias"></div>

## 4. Agent evaluation

In agent systems (combining RAG, tool calling, and an agent loop), an LLM does not stop after one text turn. The agent reads a goal, plans steps, calls tools, inspects tool outputs, recovers from errors, and only then writes a final answer. Single-turn evaluation misses failures happening along that chain.

Agent evaluation therefore separates two complementary views:

1. **Outcome-based evaluation:** checks the real state of the environment after the agent finishes. In coding benchmarks like SWE-bench, grading does not judge how polished the explanation sounds, but whether the generated code patch passes every unit test in the target repository.
2. **Trajectory-based evaluation:** inspects the sequence of decisions step by step. Two agents can both reach the right answer, yet Agent 1 needs only 2 tool calls in 1.8 seconds, while Agent 2 loops for 9 steps and burns 5× more tokens.

Four core metrics belong in an agent evaluation suite (Literature):

- **Outcome success rate:** percentage of tasks that reach the verified end state in a real environment or sandbox.
- **Tool-use accuracy:** picking the right tool, producing valid argument schemas (valid JSON and parameter types), and error recovery when a tool returns an error message.
- **Trajectory efficiency:** average step count and share of redundant or repeated tool calls.
- **Cost and latency per solved task:** total input plus output tokens, *Time to First Token* (TTFT), *Time Per Output Token* (TPOT), and wall-clock time divided by the number of tasks actually solved.

### Worked example: cost per solved task

Suppose 2 agent setups are tested on 100 search-and-calculation tasks:

| Agent | Outcome success | Average steps | Average cost per task | Cost per solved task |
|---|---:|---:|---:|---:|
| **Fast Agent** | 60% (60/100) | 2.4 | $0.015 | $(100 \times 0.015) / 60 = \$0.025$ |
| **Reflective Agent** | 75% (75/100) | 6.0 | $0.045 | $(100 \times 0.045) / 75 = \$0.060$ |

The Reflective Agent solves 15 more tasks, yet its effective cost per solved task is 2.4× higher (Formula: $0.060 / 0.025 = 2.4$). Without tracking outcome and cost together, a team cannot tell whether a 15% accuracy lift is worth the jump in spend and user wait time.

!!! warning "Common pitfall"
    Grading agents with strict exact trajectory matching penalizes valid alternative plans. When two different tool-call sequences both reach the verified end state, make state-based outcome checks the primary pass rule, and treat step count and cost as efficiency metrics.

## 5. Public benchmarks, contamination, benchmaxxing, and the Pareto frontier

Public benchmarks give a fast cross-lab snapshot: general knowledge (MMLU, GPQA), math (AIME), agent coding (SWE-bench), human preference leaderboards (Chatbot Arena / LMArena), and multi-axis aggregators such as **Artificial Analysis** that plot quality against speed (`tok/s`) and price (Literature).

Useful as a first filter, public leaderboards carry two major traps:

1. **Data contamination:** public benchmark questions or answers leak into pretraining or post-training data, intentionally or by accident. Models then score high by memorizing answers instead of reasoning. Mitigations include dynamic benchmarks refreshed over time (like LiveBench) and maintaining a private held-out evaluation suite that mirrors your own real tasks.
2. **Benchmaxxing and Goodhart's Law:** *"When a measure becomes a target, it ceases to be a good measure."* Benchmaxxing happens when teams tune prompts, datasets, or post-training narrowly to climb public leaderboards while real user performance stalls or drops.

### Pareto frontier: quality vs speed and cost

In production, the best choice is rarely just the model with the single highest benchmark score. Teams always trade off **quality**, **speed** (throughput or latency), and **cost**.

A model is **Pareto-optimal** if no other model is simultaneously higher in quality **and** faster (or cheaper). The set of all Pareto-optimal models traces the **Pareto frontier**. Any model below that curve is **dominated**: another option beats it on both axes at once.

### Real example from Module 7 lab results

The table below uses measured numbers from Module 7 on an RTX 4050 6 GB GPU (Measured):

| Local model (IDWiki BPE 4k) | Parameters | `val_loss` | `bpb` | Cached decode batch 16 (`tok/s`) | KV cache batch 16 FP32 (`MB`) | Pareto status (quality vs speed) |
|---|---:|---:|---:|---:|---:|---|
| `ckpt/modul7_gpt2.pt` | 12,256,512 | 2.9932 | 1.3027 | **6,131** | 72.0 | **Pareto-optimal** (faster) |
| `ckpt/modul7_modern.pt` | 10,979,328 | **2.8546** | **1.2423** | 3,665 | **24.0** | **Pareto-optimal** (more accurate & 3× smaller KV cache) |

Both checkpoints sit on the Pareto frontier for quality vs batch-16 decode speed. The modern recipe wins on language quality (`val_loss` 2.8546 vs 2.9932) and cuts KV cache memory 3× (24.0 MB vs 72.0 MB via 2-head GQA), while the GPT-2 recipe wins on raw decode throughput in standard PyTorch (6,131 vs 3,665 `tok/s`). If a third model showed up with `val_loss` 3.05 and speed 3,000 `tok/s`, it would be **dominated** by both because it is both worse and slower.

!!! warning "Common pitfall"
    Do not pick a production model just because it sits at rank 1 on a single public leaderboard. Always plot a Pareto frontier on your own private eval set (task-specific quality vs latency or cost) so you can see whether extra spend buys a noticeable gain in quality.

## Summary

| Evaluation layer | Core metrics / techniques | When to use | Main risk to watch |
|---|---|---|---|
| Human ratings | Likert 1–5, pairwise, Cohen's kappa ($\kappa$) | Open-ended text tasks, building gold validation sets | Ambiguous rubrics ($\kappa < 0.60$), high cost and slow speed |
| Rule-based | `pass@k`, BLEU, ROUGE, METEOR | Code with unit tests, math, quick summary overlap checks | High word overlap with flipped meaning |
| LLM-as-a-Judge | Pointwise/pairwise, prompt hillclimbing, JSON schema | Medium-to-large scale grading of open-ended text | Position, verbosity, and self-enhancement biases |
| Agent evaluation | Outcome success, tool-use accuracy, cost per solved task | Multi-step agents with RAG and tool calling | Overly rigid trajectory matching or ignoring cost |
| Benchmarks & selection | Private held-out eval, Pareto frontier | Comparing candidate models before deployment | Data contamination and benchmaxxing |

## Exercises

??? question "1. Two raters grade 40 model answers as Good/Bad. They agree Good on 20 cases and agree Bad on 10 cases. Rater A marks Good on 6 cases that B marks Bad, and B marks Good on 4 cases that A marks Bad. Compute p_o, p_e, and Cohen's kappa."
    Total A: Good = 26 (0.65), Bad = 14 (0.35). Total B: Good = 24 (0.60), Bad = 16 (0.40). Observed agreement $p_o = (20 + 10) / 40 = 0.7500$. Chance agreement $p_e = (0.65 \times 0.60) + (0.35 \times 0.40) = 0.3900 + 0.1400 = 0.5300$. Thus $\kappa = (0.7500 - 0.5300) / (1 - 0.5300) = 0.2200 / 0.4700 \approx 0.4681$ (moderate band, so the rubric still needs tightening).

??? question "2. A model generates n = 8 solutions for 1 coding problem, and c = 2 pass all unit tests. Compute the unbiased pass@1 and pass@2 estimators."
    Failed solutions: $n - c = 6$. For `pass@1`: $1 - \binom{6}{1}/\binom{8}{1} = 1 - 6/8 = 0.2500$ (25.0%). For `pass@2`: $1 - \binom{6}{2}/\binom{8}{2} = 1 - 15/28 = 13/28 \approx 0.4643$ (46.4%).

??? question "3. Why are BLEU-1 and ROUGE-1 unsafe to use alone for factual accuracy?"
    Both only count word (*n-gram*) overlap, not meaning. Adding a single negation word like "not" or swapping a key number barely dents word overlap while flipping factual truth by 100%.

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
