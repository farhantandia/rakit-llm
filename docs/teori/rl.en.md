# Reinforcement learning for LLMs

!!! info "Source"
    Material is based on [Stanford CME295](https://cme295.stanford.edu/) Lecture 4 (Reinforcement Learning with LLMs) and its cited papers (see [References](#references)).

On the [Staged training](training.md) page, SFT teaches a model to imitate human example answers. Yet imitation alone is not enough. The model has not practiced thinking on its own to solve fresh problems or avoid bad replies.

This page explains how **reinforcement learning (RL)** trains LLMs through structured feedback. We start with the core REINFORCE idea, move to PPO's guardrails, cover GRPO and its fixes (Dr. GRPO and DAPO), and finish with *on-policy distillation* (OPD, OPSD, and MOPD).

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

Continuing from the [Staged training](training.md) page where SFT only imitates examples, Section 1 maps how RL trains LLMs through structured feedback. **Reinforcement learning (RL) for LLMs** is a training method where a model writes its own answers, receives a score (**reward**), and reinforces high-scoring patterns. Unlike SFT, which copies reference answers, RL trains the model to improve through actual attempts.

Here is one RL loop on a math prompt:

1. The model receives an input prompt \(x\) (the *state*).
2. The model writes an answer sequence \(y\) token by token (the *action* or *rollout*).
3. A checker assigns one final score \(R(x, y)\), such as 1 if right and 0 if wrong.
4. Model weights (the *policy* \(\pi_\theta\)) update so high-scoring answers become more likely and low-scoring ones are pushed down.

In classic RL, an *agent* observes a *state* \(s_t\), picks an *action* \(a_t\) using its *policy* \(\pi_\theta\), and gets a score \(r_t\). For LLMs, this mapping applies at two levels:

| Classic RL concept | Token level | Whole-answer level (common in LLMs) |
|---|---|---|
| Policy (\(\pi_\theta\)) | LLM picking 1 next token | LLM writing the full answer \(y\) |
| State (\(s_t\)) | Prompt \(x\) + tokens written so far \(y_{<t}\) | Input prompt \(x\) only |
| Action (\(a_t\)) | Picking 1 token \(y_t\) from the vocabulary | The entire answer sequence \(y = (y_1, \dots, y_T)\) |
| Reward (\(r\)) | Per-token score (very hard to define) | One scalar score \(R(x, y)\) at the end (*sparse*) |

The catch is that scores usually arrive only at the very end (*outcome reward*). That creates **credit assignment**, where it is hard to tell which word actually caused the error. Picture a 500-token answer that fails from one slip at token 312. A final score of 0 punishes all 500 tokens equally.

### Three ways to design rewards

**Reward design** determines how answers are graded automatically. The choice of reward source shapes cost, objectivity, and exposure to *reward hacking*.

1. **Reward Model (RM):** a separate scoring model trained on human preference pairs ([Staged training](training.md)). It fits subjective traits like tone and safety, but is costly to train and open to gaming.
2. **Verifiable Reward (RLVR):** automated rule-based checkers, such as matching a final math number, running code *unit tests*, or validating a JSON schema. Cheap, objective, and the backbone of reasoning models like DeepSeek-R1 (Literature).
3. **LLM-as-a-Judge:** a stronger LLM grades answers against a rubric. Flexible for open-ended tasks, though judge biases can slip in (covered further in [Evaluating LLMs and agents](evaluasi.md)).

## 2. Policy gradient, REINFORCE, importance sampling, and baselines

Section 1 established the role of rewards, but discrete rewards cannot pass through standard backpropagation. Section 2 solves that bottleneck using policy gradients, REINFORCE, importance sampling, and baselines. **Policy gradient** is a family of methods that converts reward scores into weight updates for an LLM. The target is simple: maximize the average score across all answers the model might generate.

$$J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\!\left[R(x, y)\right] = \sum_y \pi_\theta(y \mid x) \cdot R(x, y)$$

Symbol note: \(J(\theta)\) is a score to **maximize**, while a loss \(L(\theta) = -J(\theta)\) is minimized. Many papers write PPO's score as \(L^\text{CLIP}\) even though it is maximized.

### The log-derivative trick and REINFORCE

**REINFORCE** is the simplest policy gradient algorithm, using sampled answers (*rollouts*) to estimate weight updates. It solves two roadblocks: summing over every possible sentence is impossible, and discrete rewards (passing or failing a *unit test*) have no derivative.

Here is how REINFORCE works in 3 steps:

1. Ask the model to generate \(N\) sample answers for the same prompt.
2. Assign a reward \(R(x, y^{(i)})\) to each answer.
3. Compute the gradient \(\nabla_\theta\) (the direction and size of weight updates to \(\theta\)) of each token's log-probability just like SFT, then weight it by the answer's score \(R\) using the **log-derivative trick** (\(\nabla_\theta \pi_\theta = \pi_\theta \cdot \nabla_\theta \log \pi_\theta\)).

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left[ R(x, y^{(i)}) \sum_{t=1}^{|y^{(i)}|} \nabla_\theta \log \pi_\theta\!\left(y_t^{(i)} \mid x, y_{<t}^{(i)}\right) \right]$$

### Importance sampling: reusing expensive rollouts

**Importance sampling** is a reweighting technique that lets one saved batch of answers drive multiple weight updates. This saves time because generating answers token by token takes 70–85% of RL training time (Literature, CME295 Lecture 4).

Here is how it works step by step:

1. Collect one batch of answers using the model before updating (\(\pi_\text{old}\)).
2. Perform the first weight update so the model becomes \(\pi_\theta\).
3. Before reusing that batch, compute the probability ratio \(\rho = \frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)}\) to adjust for the shift in distributions.
4. Multiply each sample \(f(y)\) (any score or gradient we want to average) by \(\rho\) so the average remains valid for the updated model \(\pi_\theta\).

$$\mathbb{E}_{y \sim \pi_\theta}[f(y)] = \mathbb{E}_{y \sim \pi_\text{old}}\!\left[\frac{\pi_\theta(y \mid x)}{\pi_\text{old}(y \mid x)} f(y)\right] = \mathbb{E}_{y \sim \pi_\text{old}}[\rho \cdot f(y)]$$

### Three weaknesses of REINFORCE and the power of baselines

A **baseline** is a reference average \(b(x)\) subtracted from reward \(R\) to keep gradients from swinging wildly. Without it, plain REINFORCE is rarely used for three reasons: high gradient variance, one coarse score spread across every token, and unstable \(\rho\) spikes when the model drifts too far.

Here is how a baseline separates good and weak replies (Formula):

1. Suppose for one question, answer A scores 101 and answer B scores 100.
2. Without a baseline, A is pushed up with weight +101 and B is also pushed up with weight +100, drowning out their gap.
3. Subtract the average baseline \(b = 100.5\): answer A gets +0.5 (pushed up), while answer B gets −0.5 (pushed down). The signal separates cleanly without biasing the gradient.

## 3. PPO and the mathematical link to DPO

REINFORCE in Section 2 still suffers from noisy gradients and unstable weight jumps. Section 3 fixes that stability issue with PPO, then shows how DPO simplifies it algebraically. **PPO (Proximal Policy Optimization)** is an RL algorithm that keeps training steady with four components: per-token advantage, importance sampling ratios, ratio *clipping*, and a KL penalty.

### Value model and per-token Advantage

The **Value Model (Critic)** \(V_\phi(s_t)\) is an extra network that estimates the expected final score from the text written up to token \(t\). The gap between the real outcome and that estimate is the per-token **advantage**, placing credit on the exact tokens that changed the trajectory.

Here is how it works in 3 steps:

1. Before token \(t\) is chosen, the Value Model predicts the success probability from the current prefix, say 0.60.
2. The model picks a strong token \(a_t\), raising the expected success probability after that choice, written \(Q(s_t, a_t)\), to 0.85.
3. The advantage of token \(a_t\) is the jump, \(0.85 - 0.60 = +0.25\) (computed in practice via *Generalized Advantage Estimation*, or GAE). When \(A_t < 0\), that token made the outcome worse.

$$A_t = Q(s_t, a_t) - V(s_t)$$

### Ratio clipping: PPO's emergency brake

**Ratio clipping** limits how far a token's probability can move in a single update. It stops one extreme batch from damaging expensive pre-trained language weights.

Here is how it works at \(\varepsilon = 0.2\) (safe band 0.8 to 1.2):

1. Compute the new-to-old probability ratio: \(\rho_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_\text{old}(a_t \mid s_t)}\).
2. Clip that ratio inside \([1 - \varepsilon, 1 + \varepsilon]\).
3. Take the smaller value (\(\min\)) of the unclipped \(\rho_t A_t\) and the clipped version. Once the model crosses the band, the value turns flat, its gradient becomes 0, and updates stop automatically.

$$J_\text{PPO}(\theta) = \mathbb{E}\!\left[ \min\!\left(\rho_t A_t,\; \text{clip}(\rho_t, 1 - \varepsilon, 1 + \varepsilon) A_t\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

Consider 3 cases at \(\varepsilon = 0.2\) (Formula):

| Case | Advantage \(A\) | Ratio \(\rho\) | \(\rho A\) | \(\text{clip}(\rho) A\) | \(\min\) | Gradient effect |
|---|---|---|---|---|---|---|
| 1. Good token, already raised far | +1 | 1.50 | +1.50 | +1.20 | +1.20 | Gradient = 0, update stops before overshooting |
| 2. Bad token, already lowered far | −1 | 0.50 | −0.50 | −0.80 | −0.80 | Gradient = 0, drop is halted |
| 3. Good token, but slipped down | +1 | 0.60 | +0.60 | +0.80 | +0.60 | Gradient stays active to push \(\rho\) back up |

On top of that step-to-step brake, PPO adds a KL penalty against the original SFT model (\(\pi_\text{ref}\)) as a long-term anchor. The cost is heavy memory: full PPO holds **4 large models** on GPUs at once (trainable Policy \(\pi_\theta\) and Value \(V_\phi\), plus frozen Reference \(\pi_\text{ref}\) and Reward Model).

### From PPO to DPO

The **DPO** loss on the [Staged training](training.md) page actually follows directly by algebra from the RLHF objective without an RL loop. Here is the 3-step bridge:

1. The KL-regularized RLHF objective has a closed-form optimal policy, where \(Z(x)\) is a normalizing factor ensuring probabilities across all possible answers sum to 1:

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \, \pi_\text{ref}(y \mid x) \exp\!\left(\frac{r(x, y)}{\beta}\right)$$

2. Invert that equation to write reward in terms of model probabilities: \(r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_\text{ref}(y \mid x)} + \beta \log Z(x)\).
3. Plug it into the Bradley-Terry gap \(r(x, y_w) - r(x, y_l)\). The intractable \(\beta \log Z(x)\) term cancels out because both answers share the same prompt \(x\), leaving the exact DPO loss.

In DPO, \(\beta\) must be chosen carefully. Suppose the log-ratio gap is \(\Delta = +0.5\); DPO's update strength scales with \(w = 1 - \sigma(\beta \Delta)\), where \(\sigma\) is the *sigmoid* function (Formula). At \(\beta = 0.5\), \(\sigma(0.25) = 0.56\) and \(w = 0.44\) (active learning). At \(\beta = 10\), \(\sigma(5.0) = 0.993\) and \(w = 0.007\) (learning nearly stalls). In practice, \(\beta\) stays small around 0.05 to 0.5.

## 4. GRPO, Dr. GRPO, and DAPO

PPO in Section 3 is stable, but it must hold 4 large models in GPU memory at once. Section 4 fixes that memory bottleneck with GRPO, then resolves its three hidden biases through Dr. GRPO and DAPO. **GRPO (Group Relative Policy Optimization)** is an RL algorithm from DeepSeekMath and DeepSeek-R1 that removes the Value Model completely. By comparing answers within a group instead, GRPO cuts GPU memory by roughly 50% compared to full PPO (Estimate).

Walk through one simple prompt: *"12 × 13 = ?"* with a group of \(G = 4\) answers (Formula):

1. The model writes 4 candidate answers independently: answers 1 and 3 are right (score 1), while answers 2 and 4 are wrong (score 0).
2. Compute the group mean: \((1 + 0 + 1 + 0) / 4 = 0.5\), with standard deviation 0.5.
3. Compute each answer's relative advantage: right answers get \((1 - 0.5) / 0.5 = +1\), and wrong answers get \((0 - 0.5) / 0.5 = -1\).
4. All tokens in answers 1 and 3 are pushed up (+1), while all tokens in answers 2 and 4 are pushed down (−1), with no Value Model required.

$$\hat{A}_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \delta}$$

where \(\delta\) is a tiny constant in the denominator to prevent division by zero.

| Aspect | PPO (classic RLHF) | GRPO (DeepSeek-R1) |
|---|---|---|
| Trained models | 2 large models: Policy + Value | 1 large model only: Policy |
| Reward source | Typically a GPU Reward Model | Often automated verifiable rewards |
| Advantage method | Per-token via Value Model + GAE | Per-answer z-score within a group of \(G\) |
| Relative GPU memory (VRAM) | Very high (±4× model weights) | Saves ±50% (±2× model weights) |

The DeepSeek-R1 paper showed how far pure GRPO (*DeepSeek-R1-Zero*, with no initial SFT) can go. AIME 2024 accuracy (pass@1) rose from 15.6% to 77.9%, reaching 86.7% with majority vote over 16 answers. For small models, however, the same paper found that distilling from a large teacher works far better: a distilled 1.5B model hit 28.9% on AIME 2024, beating GPT-4o (9.3%) and Claude-3.5-Sonnet (16.0%), while 7B hit 55.5% and 32B hit 72.6% (Literature, DeepSeek-AI 2025).

### Three hidden biases in GRPO and their fixes

Original GRPO divides each answer by its length \(1/|o_i|\) and divides advantage by standard deviation \(\text{std}(r)\). Follow-up work uncovered three hidden flaws that **Dr. GRPO** and **DAPO** fix (Literature, CME295 Lecture 4):

$$J_\text{GRPO}(\theta) = \mathbb{E}\!\left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{|o_i|} \sum_{t=1}^{|o_i|} \min\!\left(\rho_{i,t}\hat{A}_i,\; \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)\hat{A}_i\right) - \beta \, D_\text{KL}(\pi_\theta \parallel \pi_\text{ref}) \right]$$

1. **Length bias from \(1/|o_i|\):** for wrong answers (\(\hat{A} = -1.0\)), a short 15-token wrong answer loses \(-1.0 / 15 = -0.0667\) per token. A verbose 240-token wrong answer loses only \(-1.0 / 240 = -0.0042\) per token, which is **16 times lighter** (Formula). The model inadvertently learns to write verbose replies whenever stuck.
2. **Difficulty bias from \(\text{std}(r)\):** very easy prompts (7 right, 1 wrong) or very hard ones (1 right, 7 wrong) have \(\text{std} \approx 0.33\), smaller than medium prompts (4 right, 4 wrong, \(\text{std} = 0.50\)). Extreme prompts end up getting the largest updates.
3. **Zero-signal batches and *entropy collapse*:** if all \(G\) answers are right or all are wrong, \(\hat{A}_i = 0\) and GPU work is wasted. Meanwhile, the upper clip \((1 + 0.2)\) suppresses rare words needed to try new ideas, narrowing answer variety.

| Variant | Core change | Flaw fixed |
|---|---|---|
| **Dr. GRPO** (Liu et al. 2025) | Drop \(1/|o_i|\) (use constant \(L_\text{max}\)) and drop \(\text{std}(r)\) so \(\hat{A}_i = r_i - \text{mean}\) | Removes *length bias* and *difficulty bias* at zero extra cost |
| **DAPO** (Yu et al. 2025) | (1) Asymmetric *Clip-Higher* (\(\varepsilon_\text{low} = 0.2\), \(\varepsilon_\text{high} = 0.28\)); (2) *Dynamic Sampling* dropping 0% or 100% prompts; (3) *Token-level policy loss*; (4) *Overlong reward shaping* | Prevents *entropy collapse*, drops zero-gradient batches, controls length |

!!! warning "Common pitfalls"
    Running pure RL (GRPO) on a very small model often trails distilling from a large teacher. Small models struggle to discover new reasoning paths through trial and error alone.

## 5. On-policy distillation (OPD): dense per-token signal

GRPO in Section 4 saves memory, yet it still gives only one final score for hundreds of tokens. Section 5 fixes that sparse-signal problem with On-Policy Distillation. **On-Policy Distillation (OPD)** lets a student model write its own answer (*on-policy*), then has a teacher model grade every token in that answer (*dense signal*). It combines RL's strength (learning from its own mistakes) with SFT's strength (exact per-token feedback).

Walk through a 4-word answer where the student slips on word 3:

1. The student \(\pi_\theta\) writes its own answer from start to finish.
2. That answer is sent to the teacher \(\pi_\text{teacher}\) in one parallel pass.
3. The teacher scores every word: words 1, 2, and 4 look fine, but word 3 looks clearly wrong to the teacher.
4. Only word 3 receives a steep penalty, while the valid words stay untouched. As an analogy, a teacher grades homework line by line instead of giving only one final score.

Put every post-training method in one table and the missing combination becomes clear:

| Method | Answer source | Signal density | Main limitation |
|---|---|---|---|
| SFT, DPO | Off-policy (fixed dataset) | Dense (per-token correction) | *Exposure bias*: never learns from its own mistakes |
| PPO, GRPO | On-policy (self-generated) | Sparse (1 score at the end) | Coarse, slow *credit assignment* |
| **OPD** | **On-policy (student rollouts)** | **Dense (teacher scores every token)** | Needs log-probability access to a teacher |

In code, OPD drops straight into GRPO: swap the sentence-level advantage \(\hat{A}_i\) for the teacher-student log-probability gap at each token:

$$A_t^\text{OPD} = \log \pi_\text{teacher}(y_t \mid x, y_{<t}) - \log \pi_\theta(y_t \mid x, y_{<t})$$

When the teacher is far more confident in token \(y_t\) than the student, \(A_t^\text{OPD} > 0\) and that token's probability rises. When the student is too confident in a token the teacher rejects, \(A_t^\text{OPD} < 0\) and its probability drops right there.

<div class="viz" data-viz="rl-compare"></div>

### Forward KL vs Reverse KL

**KL divergence** measures how far the student's probability distribution \(S = \pi_\theta\) differs from the teacher's \(T = \pi_\text{teacher}\). Because KL is asymmetric, choosing **Forward KL** versus **Reverse KL** decides whether a small student stays sharp or hallucinates.

Compare both on one hallucinated token (Formula):

1. Suppose a student assigns high probability \(S = 0.40\) to a token the teacher views as nearly impossible (\(T = 0.01\)).
2. Compute **Reverse KL**: \(0.40 \cdot \ln(0.40 / 0.01) = 0.40 \times 3.69 = +1.48\), a steep penalty that quickly stops hallucinations.
3. Compute **Forward KL** on the same mistake: \(0.01 \times (-3.69) = -0.037\), barely penalizing the hallucination.

| Aspect | Forward KL: \(D_\text{KL}(T \parallel S)\) | Reverse KL: \(D_\text{KL}(S \parallel T)\) (used by OPD) |
|---|---|---|
| Geometric behaviour | *Mode-covering* (tries to cover every teacher mode) | *Mode-seeking* (locks onto one valid teacher mode) |
| Largest penalty when | \(T\) is high but \(S \approx 0\) (student misses a style) | \(S\) is high but \(T \approx 0\) (student hallucinates) |
| Effect on small students | Spreads probability thin in the middle, causing blurry replies | Sharp and accurate on one teacher-approved reply |
| Sample source | From the teacher (*off-policy*, like SFT) | From the student (*on-policy*, fits OPD) |

## 6. Modern variants: OPSD and MOPD

OPD in Section 5 assumes one stronger external teacher exists across every field. Section 6 extends OPD to two modern cases: when no larger external teacher exists (**OPSD**) or when skills live in separate specialist models (**MOPD**).

1. **OPSD (On-Policy Self-Distillation):** one model serves both roles at once. Step by step: (a) the student side \(\pi_\theta(y \mid x)\) sees only question \(x\) with no key and writes answer \(y\); (b) the teacher side \(\pi_\theta(y \mid x, c^*)\) uses the exact same weights but receives privileged context \(c^*\) (a solution key or *unit test* log); (c) the teacher spots the exact token where the student went astray and sends Reverse KL feedback. The model turns "understands with the key" into "solves without the key".
2. **MOPD (Multi-Teacher On-Policy Distillation):** training many skills inside one RL loop often makes rewards fight each other. Step by step: (a) train each specialist teacher (math, coding, safety) separately with RL until strong; (b) let each specialist supervise one generalist student via OPD on its own domain prompts. One model gains every skill without forgetting older ones (*catastrophic forgetting*).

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
