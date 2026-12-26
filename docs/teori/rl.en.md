---
icon: lucide/target
---

# Reinforcement learning for LLMs

!!! info "Source"
    Material is based on [Stanford CME295](https://cme295.stanford.edu/) Lecture 4 (Reinforcement Learning with LLMs) and its cited papers (see [References](#references)).

On the [Staged training](training.md) page, SFT teaches a model to imitate human example answers. Yet imitation alone is not enough. The model has not practiced thinking on its own to solve fresh problems or avoid bad replies.

This page explains how **reinforcement learning (RL)** trains LLMs through structured trial and error. We start with the core REINFORCE idea, move to PPO's guardrails, cover GRPO and its fixes (Dr. GRPO and DAPO), and finish with *on-policy distillation* (OPD, OPSD, and MOPD).

Select any section below to jump directly to its explanation:

| Section | Question answered |
|---|---|
| [1. RL for LLMs & rewards](#1-mapping-rl-to-llms-and-designing-rewards) | How do classic RL concepts map onto LLMs, and how do you design rewards? |
| [2. REINFORCE & baselines](#2-policy-gradient-reinforce-importance-sampling-and-baselines) | Where do policy gradients, importance sampling, and baselines come from? |
| [3. PPO & the link to DPO](#3-ppo-and-the-mathematical-link-to-dpo) | How does PPO stabilize RL, and how does DPO simplify it? |
| [4. GRPO, Dr. GRPO & DAPO](#4-grpo-dr-grpo-and-dapo) | How do you drop the value model and fix GRPO's hidden biases? |
| [5. On-policy distillation](#5-on-policy-distillation-opd-dense-per-token-signal) | How do you combine self-generated answers with dense per-token feedback? |
| [6. OPSD & MOPD variants](#6-modern-variants-opsd-and-mopd) | How do you distill without a bigger teacher or with multiple specialist teachers? |

## Quick glossary

The table below summarizes the key *reinforcement learning* terms used on this page.

| Term | Plain-English meaning |
|---|---|
| **Policy** | The name for the LLM being trained to pick the best words or answers. |
| **Rollout** | One full answer written by the model itself from start to finish during training. |
| **Reward** | A score rating how good an answer is, from a scoring model or an automatic check. |
| **Baseline & Advantage** | An average benchmark score (baseline) and how far an answer beats or trails it (advantage). |
| **Clipping** | An emergency brake stopping weights from changing too sharply in one training step. |
| **KL penalty** | A safety leash keeping the model from drifting too far from its original language skills. |
| **GRPO (Group Relative Policy Optimization)** | A memory-saving RL method that compares several answers to the same prompt without an extra value model. |
| **OPD (On-Policy Distillation)** | The student writes its own answer, then a teacher model corrects it word by word right where it slipped. |

## 1. Mapping RL to LLMs and designing rewards

SFT is like a student copying an answer key without ever trying the exam. RL turns that into real practice. The model writes its own answer, receives a score (**reward**), and improves on the next try.

Patterns that score above average are made more likely. Patterns that score below average are pushed down so the model picks them less often.

In classic RL, an *agent* sees a *state* \(s_t\), picks an *action* \(a_t\) using its *policy* \(\pi_\theta\), and gets a score \(r_t\). For LLMs, this mapping applies at two levels:

| Classic RL concept | Token level | Whole-answer level (common in LLMs) |
|---|---|---|
| Policy (\(\pi_\theta\)) | LLM picking 1 next token | LLM writing the full answer \(y\) |
| State (\(s_t\)) | Prompt \(x\) + tokens written so far \(y_{<t}\) | Input prompt \(x\) only |
| Action (\(a_t\)) | Picking 1 token \(y_t\) from the vocabulary | The entire answer sequence \(y = (y_1, \dots, y_T)\) |
| Reward (\(r\)) | Per-token score (very hard to define) | One scalar score \(R(x, y)\) at the end (*sparse*) |

The catch is that scores usually arrive only at the very end (*outcome reward*). That creates **credit assignment**, where it is hard to tell which word actually caused the error. Picture a 500-token answer that fails from one slip at token 312. A final score of 0 punishes all 500 tokens equally.

### Three ways to design rewards

1. **Reward Model (RM)**: a separate scoring model trained on human preference pairs ([Staged training](training.md)). It fits subjective traits like tone and safety. However, it is costly to train and open to *reward hacking*.
2. **Verifiable Reward (RLVR)**: automated rule-based checkers. Examples include matching a final math number, running code *unit tests*, or checking a JSON schema. It is cheap, objective, and powers reasoning models like DeepSeek-R1 (Literature).
3. **LLM-as-a-Judge**: a stronger LLM grades answers against a rubric. It is flexible for open-ended tasks, though judge biases can slip in (covered further in [Evaluating LLMs and agents](evaluasi.md)).

## 2. Policy gradient, REINFORCE, importance sampling, and baselines

In RL, our target is simple: we want the average score of the model's own answers to be as high as possible. Mathematically, that target is the expected reward:

$$J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[R(x, y)\right] = \sum_y \pi_\theta(y \mid x) \cdot R(x, y)$$

Symbol note: \(J(\theta)\) is a score to **maximize**, while a loss \(L(\theta) = -J(\theta)\) is minimized. Watch out when reading papers: many write PPO's score as \(L^\text{CLIP}\) even though it is maximized.

### The log-derivative trick and REINFORCE

Why can we not run plain backpropagation on \(J(\theta)\)? Two roadblocks stand in the way. First, the set of all possible sentences is far too huge to sum over. Second, scores \(R(x, y)\) (like passing or failing a *unit test*) are discrete and have no derivative.

The fix is a calculus identity called the **log-derivative trick**: \(\nabla_\theta \pi_\theta = \pi_\theta \cdot \nabla_\theta \log \pi_\theta\). With it, we never have to sum over every sentence. We simply let the model write \(N\) sample answers (*rollouts*) and average them:

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left[ R(x, y^{(i)}) \sum_{t=1}^{|y^{(i)}|} \nabla_\theta \log \pi_\theta\!\left(y_t^{(i)} \mid x, y_{<t}^{(i)}\right) \right]$$

This is the **REINFORCE** algorithm. Its shape matches the SFT gradient (\(\nabla_\theta \log \pi_\theta\)). The only change is multiplying each answer by its score \(R\).

### Importance sampling: reusing expensive rollouts

Writing answers (*rollouts*) is slow because tokens come out one by one. This step eats up 70–85% of RL training time (Literature, CME295 Lecture 4). By contrast, computing gradients on finished answers runs fast and in parallel on the GPU.

The catch is that after a single weight update to \(\theta\), those saved answers come from the older model (\(\pi_\text{old}\)), not the new one (\(\pi_\theta\)). To reuse that expensive batch safely, we adjust for the shift using the probability ratio \(\rho = \frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)}\). This is **importance sampling**:

$$\mathbb{E}_{y \sim \pi_\theta}[f(y)] = \mathbb{E}_{y \sim \pi_\text{old}}\!\left[\frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)} f(y)\right] = \mathbb{E}_{y \sim \pi_\text{old}}[\rho \cdot f(y)]$$

Thanks to this ratio, one expensive batch of answers can power several weight updates.

### Three weaknesses of REINFORCE and the power of baselines

Plain REINFORCE is rarely used on its own for three reasons. First, its gradients swing wildly (high variance). Second, one score is spread evenly across every token. Third, if the new model drifts too far from the old one, \(\rho\) can spike and wreck the weights.

The first fix is remarkably simple: subtract a reference score (**baseline** \(b(x)\)) from \(R\), leaving \((R - b)\). The average learning direction stays exact, while the noise drops sharply.

Worked example (Formula): for one question, answer A scores 101 and answer B scores 100. Without a baseline, A is pushed up with force +101, and B is also pushed up with force +100. The tiny edge of A over B drowns in equal pushes.

Now set baseline \(b = 100.5\). Answer A gets +0.5 (pushed up), while answer B gets −0.5 (pushed down). The signal separates cleanly.

## 3. PPO and the mathematical link to DPO

**PPO (Proximal Policy Optimization)** keeps RL steady using four parts: per-token advantage, importance sampling ratios, ratio *clipping*, and a KL penalty.

### Value model and per-token Advantage

Instead of one baseline for the entire sentence, PPO trains an extra model called the **Value Model (Critic)** \(V_\phi(s_t)\). Its job is to guess: *"Given the words written up to token \(t\), what final score should we expect?"*

The gap between the real outcome and that guess is the per-token **advantage** (computed in practice via *Generalized Advantage Estimation*, or GAE):

$$A_t = Q(s_t, a_t) - V(s_t)$$

When \(A_t > 0\), token \(a_t\) turned out better than expected. When \(A_t < 0\), that token made things worse.

### Ratio clipping: PPO's emergency brake

To stop weights from jumping too far in one step, PPO caps the ratio \(\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_\text{old}(a_t \mid s_t)}\) inside a safe band \([1 - \varepsilon, 1 + \varepsilon]\). Usually \(\varepsilon = 0.2\), meaning 0.8 to 1.2. PPO then takes the smaller value (\(\min\)):

$$J_\text{PPO}(\theta) = \mathbb{E}\!\left[ \min\!\left(\rho_t A_t,\; \text{clip}(\rho_t, 1 - \varepsilon, 1 + \varepsilon) A_t\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

The \(\min\) operator acts like a smart brake. It stops updates once the model moves too far, yet still lets it turn back if it went the wrong way. Consider 3 cases at \(\varepsilon = 0.2\) (Formula):

| Case | Advantage \(A\) | Ratio \(\rho\) | \(\rho A\) | \(\text{clip}(\rho) A\) | \(\min\) | Gradient effect |
|---|---|---|---|---|---|---|
| 1. Good token, already raised far | +1 | 1.50 | +1.50 | +1.20 | +1.20 | Gradient = 0, update stops before overshooting |
| 2. Bad token, already lowered far | −1 | 0.50 | −0.50 | −0.80 | −0.80 | Gradient = 0, drop is halted |
| 3. Good token, but slipped down | +1 | 0.60 | +0.60 | +0.80 | +0.60 | Gradient stays active to push \(\rho\) back up |

On top of that step-to-step brake, PPO adds a KL penalty against the original SFT model (\(\pi_\text{ref}\)) as a long-term anchor. The downside is memory. Full PPO must hold **4 large models** on GPUs at once: trainable Policy \(\pi_\theta\) and Value \(V_\phi\), plus frozen Reference \(\pi_\text{ref}\) and Reward Model.

### From PPO to DPO

Interestingly, the KL-regularized RLHF objective has a direct algebraic solution (*closed-form*):

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_\text{ref}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)$$

Flipping that equation expresses reward through model probabilities: \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_\text{ref}(y \mid x)} + \beta \log Z(x)\). Plugging it into the Bradley-Terry gap \(r(x, y_w) - r(x, y_l)\) cancels the hard-to-compute \(\beta \log Z(x)\) term because both answers share the same prompt \(x\). That gives the exact **DPO** formula from [Staged training](training.md).

In DPO, \(\beta\) must be chosen carefully. Suppose the log-ratio gap is \(\Delta = +0.5\); DPO's update strength scales with \(w = 1 - \sigma(\beta \Delta)\) (Formula). At \(\beta = 0.5\), \(\sigma(0.25) = 0.56\) and \(w = 0.44\), so the model learns actively. At \(\beta = 10\), \(\sigma(5.0) = 0.993\) and \(w = 0.007\), so learning nearly stalls. In practice, \(\beta\) stays small around 0.05 to 0.5.

## 4. GRPO, Dr. GRPO, and DAPO

PPO's Value Model doubles GPU memory needs. It also struggles to predict final scores across thousand-token reasoning chains. **GRPO (Group Relative Policy Optimization)** from DeepSeekMath and DeepSeek-R1 drops the Value Model altogether.

The trick is intuitive. For one prompt \(q\), ask the model to write \(G\) different answers at once, such as \(G = 8\) or 16. Score them all, then use the group average as the baseline:

$$\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \delta}$$

Every token in answer \(i\) shares the same score \(\hat{A}_i\). Without a Value Model and with rule checkers running on CPU, GRPO cuts GPU memory by roughly 50% compared to full PPO (Estimate).

| Aspect | PPO (classic RLHF) | GRPO (DeepSeek-R1) |
|---|---|---|
| Trained models | 2 large models: Policy + Value | 1 large model only: Policy |
| Reward source | Typically a GPU Reward Model | Often automated verifiable rewards |
| Advantage method | Per-token via Value Model + GAE | Per-answer z-score within a group of \(G\) |
| Relative GPU memory (VRAM) | Very high (±4× model weights) | Saves ±50% (±2× model weights) |

The DeepSeek-R1 paper showed how far pure GRPO (*DeepSeek-R1-Zero*, with no initial SFT) can go. AIME 2024 accuracy (pass@1) rose from 15.6% to 77.9%, reaching 86.7% with majority vote over 16 answers. The model even began double-checking its own steps.

For small models, however, the same paper found that distilling from a large teacher works far better. A distilled 1.5B model hit 28.9% on AIME 2024, beating GPT-4o (9.3%) and Claude-3.5-Sonnet (16.0%). The 7B version hit 55.5% and 32B hit 72.6% (Literature, DeepSeek-AI 2025).

### Three hidden biases in GRPO and their fixes

Original GRPO divides each answer by its length \(1/|o_i|\) and divides advantage by standard deviation \(\text{std}(r)\):

$$J_\text{GRPO}(\theta) = \mathbb{E}\!\left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

Follow-up work uncovered three hidden flaws in this formula (Literature, CME295 Lecture 4):

1. **Length bias from \(1/|o_i|\)**: when an answer is wrong (\(\hat{A} < 0\)), longer replies get a much lighter per-token penalty. Worked example (Formula): two wrong answers both get \(\hat{A} = -1.0\). A short 15-token wrong answer loses \(-1.0 / 15 = -0.0667\) per token. A verbose 240-token wrong answer loses only \(-1.0 / 240 = -0.0042\) per token, which is **16 times lighter**. The model inadvertently learns to write verbose replies whenever it gets stuck.
2. **Difficulty bias from \(\text{std}(r)\)**: very easy prompts (7 right, 1 wrong) or very hard ones (1 right, 7 wrong) have \(\text{std} \approx 0.33\). That is smaller than medium prompts (4 right, 4 wrong, \(\text{std} = 0.50\)). Extreme prompts end up getting the largest updates.
3. **Zero-signal batches and *entropy collapse***: if all \(G\) answers are right or all are wrong, \(\hat{A}_i = 0\) and GPU work is wasted. Meanwhile, the upper clip \((1 + 0.2)\) suppresses rare words needed to try new ideas, narrowing answer variety.

Two modern variants fix all three issues:

| Variant | Core change | Flaw fixed |
|---|---|---|
| **Dr. GRPO** (Liu et al. 2025) | Drop \(1/|o_i|\) (use constant \(L_\text{max}\)) and drop \(\text{std}(r)\) so \(\hat{A}_i = r_i - \text{mean}\) | Removes *length bias* and *difficulty bias* at zero extra cost |
| **DAPO** (Yu et al. 2025) | (1) Asymmetric *Clip-Higher* (\(\varepsilon_\text{low} = 0.2\), \(\varepsilon_\text{high} = 0.28\)); (2) *Dynamic Sampling* dropping 0% or 100% prompts; (3) *Token-level policy loss*; (4) *Overlong reward shaping* | Prevents *entropy collapse*, drops zero-gradient batches, controls length |

!!! warning "Common pitfalls"
    Running pure RL (GRPO) on a very small model often trails distilling from a large teacher. Small models struggle to discover new reasoning paths through trial and error alone.

## 5. On-policy distillation (OPD): dense per-token signal

Put every post-training method in one table and an empty box jumps out. Some methods learn from fixed text (*off-policy*), while others learn from their own replies (*on-policy*). Some give feedback on every token (*dense*), while others give just 1 score at the end (*sparse*):

| Method | Answer source | Signal density | Main limitation |
|---|---|---|---|
| SFT, DPO | Off-policy (fixed dataset) | Dense (per-token correction) | *Exposure bias*: never learns from its own mistakes |
| PPO, GRPO | On-policy (self-generated) | Sparse (1 score at the end) | Coarse, slow *credit assignment* |
| **OPD** | **On-policy (student rollouts)** | **Dense (teacher scores every token)** | Needs log-probability access to a teacher |

**On-Policy Distillation (OPD)** combines the best of both worlds. The student \(\pi_\theta\) writes its own answer. Then the teacher \(\pi_\text{teacher}\) checks that answer word by word.

As an analogy, a teacher grades homework line by line instead of giving only one final score. Feedback lands on the exact token where the student slipped, instead of punishing the whole reply.

In code, OPD drops straight into GRPO. Simply swap the sentence-level advantage \(\hat{A}_i\) for the teacher-student confidence gap at each token:

$$A_t^\text{OPD} = \log \pi_\text{teacher}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$

When the teacher is far more confident in token \(y_t\) than the student, \(A_t^\text{OPD} > 0\) and that token's probability rises. When the student is too confident in a token the teacher rejects, \(A_t^\text{OPD} < 0\) and its probability drops right there.

<div class="viz" data-viz="rl-compare"></div>

### Forward KL vs Reverse KL

The gap between student \(S = \pi_\theta\) and teacher \(T = \pi_\text{teacher}\) is measured with KL divergence. Its direction is not symmetric and changes student behaviour dramatically:

| Aspect | Forward KL: \(D_\text{KL}(T \parallel S)\) | Reverse KL: \(D_\text{KL}(S \parallel T)\) (used by OPD) |
|---|---|---|
| Geometric behaviour | *Mode-covering* (tries to cover every teacher mode) | *Mode-seeking* (locks onto one valid teacher mode) |
| Largest penalty when | \(T\) is high but \(S \approx 0\) (student misses a style) | \(S\) is high but \(T \approx 0\) (student hallucinates) |
| Effect on small students | Spreads probability thin in the middle, causing blurry replies | Sharp and accurate on one teacher-approved reply |
| Sample source | From the teacher (*off-policy*, like SFT) | From the student (*on-policy*, fits OPD) |

Worked example (Formula): suppose a student hallucinates a token with probability \(S = 0.40\), while the teacher views it as nearly impossible (\(T = 0.01\)). **Reverse KL** adds \(0.40 \cdot \ln(0.40 / 0.01) = 0.40 \times 3.69 = +1.48\), a steep penalty.

By contrast, **Forward KL** for the exact same mistake is only \(0.01 \times (-3.69) = -0.037\). That is why Reverse KL works far better at curbing hallucinations in small models.

## 6. Modern variants: OPSD and MOPD

Plain OPD assumes one stronger teacher exists across every field. Two newer variants handle harder real-world cases:

```mermaid
flowchart LR
  subgraph OPSD["OPSD: Teacher = self + privileged key c*"]
    M1["Student π_θ(y | x)<br>no key"] --> Y1["Rollout y"]
    Y1 --> G1["Teacher π_θ(y | x, c*)<br>with solution key"]
    G1 -- "per-token Reverse KL feedback" --> M1
  end
  subgraph MOPD["MOPD: Multiple specialist teachers"]
    T1["Math Teacher"] --> S["1 Generalist Student"]
    T2["Coding Teacher"] --> S
    T3["Safety & Style Teacher"] --> S
  end
```

1. **OPSD (On-Policy Self-Distillation)**: used when the model being trained is already the strongest available, or when licences prohibit external teachers. One model serves both roles. The student \(\pi_\theta(y \mid x)\) sees only the question \(x\) and writes answer \(y\). The teacher \(\pi_\theta(y \mid x, c^*)\) uses the exact same weights, but receives privileged context \(c^*\) (such as a solution key or *unit test* log). Because it sees the key, the teacher spots the exact token where the student went off track and sends Reverse KL feedback. The model turns "understands with the key" into "solves without the key".
2. **MOPD (Multi-Teacher On-Policy Distillation)**: training many skills inside one RL loop often makes rewards fight each other. In MOPD, each specialist teacher (math, coding, safety) is trained separately with RL until strong. Then all of them guide one generalist student through OPD. One model gains every skill without forgetting older ones (*catastrophic forgetting*).

## Summary

| Method | Core idea | Strength | Trade-off |
|---|---|---|---|
| REINFORCE + baseline | Log-derivative trick + \((R - b)\) | Simple, unbiased foundation | High variance, unstable \(\rho\) spikes |
| PPO | Value Model + clipping \(\varepsilon\) + KL penalty | Stable for large-scale RLHF | Heavy, holds 4 models in VRAM |
| DPO | Implicit reward from closed-form RLHF | Single-stage supervised, light | Off-policy, sensitive to \(\beta\) |
| GRPO / Dr. GRPO / DAPO | Group-relative advantage (\(G\)) + bias fixes | Saves ±50% VRAM, strong on RLVR | Signal is still *sparse* per answer |
| OPD / OPSD / MOPD | Student rollouts + per-token Reverse KL | Both on-policy and *dense* signal | Needs a teacher (or key \(c^*\) in OPSD) |

## Exercises

??? question "1. In PPO with ε = 0.2, a good token (A = +1) has ratio ρ = 1.40. What is the clipped objective value, and does this token still produce a gradient?"
    We have \(\rho A = 1.40\) and \(\text{clip}(1.40; 0.8; 1.2) \cdot A = 1.20\). The \(\min\) operator picks 1.20, which is constant, so its derivative is 0 and the update stops (Formula).

??? question "2. Why does GRPO not need a Value Model like PPO?"
    Because GRPO writes \(G\) answers for the same prompt and uses the group's average score as the baseline, replacing the Value Model.

??? question "3. Two wrong answers (Â = −1) in original GRPO have lengths 20 tokens and 200 tokens. How do their per-token penalties compare?"
    The 20-token answer loses \(-1/20 = -0.05\) per token. The 200-token answer loses \(-1/200 = -0.005\) per token, which is 10 times lighter. This is the *length bias* that Dr. GRPO removes (Formula).

??? question "4. Why does OPD choose Reverse KL over Forward KL when distilling into a smaller student?"
    Reverse KL is *mode-seeking*. It heavily penalizes the student whenever it puts high probability on a token the teacher views as impossible, curbing hallucinations in small models.

## References

- Stanford CME295, [course site](https://cme295.stanford.edu/), Lecture 4: Reinforcement Learning with LLMs.
- Williams (1992). [Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning](https://doi.org/10.1007/BF00992696) (REINFORCE). Machine Learning.
- Schulman et al. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- Rafailov et al. (2023). [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
- Shao et al. (2024). [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) (GRPO).
- DeepSeek-AI (2025). [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948).
- Liu et al. (2025). [Understanding R1-Zero-Like Training: A Critical Perspective](https://arxiv.org/abs/2503.20783) (Dr. GRPO).
- Yu et al. (2025). [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476).
- Agarwal et al. (2024). [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649).
