# One Training Example Is Enough: On-Policy Distillation with a Single Query

A walkthrough of **"Rethinking On-Policy Distillation of Large Language Models II: One Training Example"**
(Fu, He, Zuo, Huang et al., Tsinghua University and others, arXiv:2609.04172, September 2026).

**Team:** Connie Kang and Steven (I-Min) Chen · DS 6340 Generative AI Models in Theory and Practice, Vanderbilt, Fall 2026
**Video:** [link to recording]
**Interactive demo:** https://cvnnix.github.io/genai-one-shot-on-policy-distillation/ (source: [`index.html`](index.html) and [`sim.js`](sim.js))

Read this page from top to bottom. It follows the order of the talk.

| Section | What it covers |
|---|---|
| [1. Problem and contribution](#1-problem-and-contribution) | Why this paper exists and what it adds |
| [2. How it works](#2-how-it-works) | OPD, states, coverage, absorption rate: equations, diagram, pseudocode, code |
| [3. Results](#3-results) | What the paper shows |
| [4. Critique and applications](#4-critique-and-applications) | What the evidence does and does not show, and when to use this |
| [5. Interactive demo](#5-interactive-demo) | A simulation you can run in the browser |
| [6. Question for the audience](#6-question-for-the-audience) | One question to think through |
| [7. References](#7-references) | The paper and helpful extra sources |

---

## 1. Problem and contribution

**Background.** Post-training usually means supervised fine-tuning (SFT), reinforcement learning (RL), or both.
**On-policy distillation (OPD)** is a third option. It is now used by Qwen3, MiMo, GLM-5, DeepSeek-V4 and Kimi K3.
In OPD a small **student** model writes its own answers. A stronger **teacher** model then scores every token of those answers.

| Method | Who writes the training text? | What feedback is given? |
|---|---|---|
| SFT / off-policy distillation | Teacher or humans | Every token, but on text the student would not write itself |
| RL with verifiable rewards (RLVR) | Student | One score per answer (right or wrong) |
| **OPD** | **Student** | **Every token**, from the teacher's next-token distribution |

**Where OPD comes from: distillation.** Distillation trains a small student to copy a larger teacher. In the classic version (Hinton et al., 2015) the student learns the teacher's whole softmax distribution ("soft labels"), often softened with a **temperature**, so it also learns which wrong answers are *almost* right. Applied to LLMs, the usual recipe is **off-policy**: the teacher (or a human) writes the text and the student imitates it token by token, which is the same as SFT on teacher-written answers. The weakness is **exposure bias**: at test time the student writes its own text, and after one unusual token it is in a prefix it never trained on, so mistakes compound. On-policy distillation (Agarwal et al., 2024) fixes this by training on the **student's own rollouts**, so the teacher corrects the student exactly where the student actually goes.

**The gap in earlier work.** Earlier OPD papers (Agarwal et al. 2024; Li et al. 2026; Fu et al. 2026) studied the *algorithm*:
which loss to use, when it fails, how to fix it. None asked how much *training data* OPD needs.
For RL, Wang et al. (2025) had already shown that **one training example** can keep improving a model for over 1,000 steps ("one-shot RLVR").

**What this paper adds.**
1. **One-shot OPD works.** Training on one math question recovers about **72% of full-data OPD's gain** (after 1,000 steps).
   It works in math, code, instruction following and tool use, and across three model families (Qwen, Llama, OLMo).
2. **16 diverse questions match full data** (all 17k questions). This also holds when one student learns from three teachers at once (multi-teacher OPD, 16 questions per domain).
3. **An explanation: "data-overfed, algorithm-starved."**
   - *Data side:* one question already reaches most of the **states** that full-data training reaches.
   - *Algorithm side:* the student absorbs the teacher's feedback more and more slowly, and this pace is the same for 1 question or 17k.

**Why it matters.** It changes the data question from "how many problems should we collect?" to "which states do our prompts lead the student into?"
It also points to the training algorithm's speed, not the dataset, as what to improve next.

---

## 2. How it works

### 2.1 Link to the transformer (and to DS 6340)

The student and teacher are ordinary decoder-only transformers. With a causal mask, one forward pass gives the
next-token distribution at **every prefix** of a sequence. OPD uses exactly this: for each prefix of the student's answer,
it compares the student's next-token distribution with the teacher's. No extra model parts are needed. The only change is the
**training signal**: instead of the next token of a fixed reference text (SFT), the target is the teacher's distribution, on text the student wrote.

Every piece of OPD is something we built in class:

| Course idea | Where it shows up in this paper |
|---|---|
| Unembedding `W_u` → logits → softmax | The teacher's target at each state is `softmax(h W_u)`: a full distribution over the vocabulary, not one "correct" token |
| Causal mask, one forward pass | All states of a rollout are scored in **one** teacher forward pass, because position `i` only sees `y_<i` |
| A state = the prefix the KV cache holds | `s_i = (x, y_<i)` is exactly the context a decoder attends over when it picks token `i` |
| Autoregressive generation + temperature | The student samples its rollouts at T = 1.0; the paper also tries T = 0.6 and 0.2 and the one-shot gain survives (Fig. 6) |
| Top-k + renormalize | Eq. 3 keeps the student's top-16 tokens and renormalizes them, the same operation as top-k sampling |
| Hidden state / residual stream | The "teacher signature" used for state coverage is the teacher's final-layer hidden vector, the vector just before `W_u` |
| Special tokens and chat templates | The content-free training input is literally `<\|User\|><think>`. Closing it at once (`<think></think>`) breaks training (Section 7.1) |
| Training stages (pre-training → SFT → alignment) | OPD is **post-training**. Like SFT it gives a target at every token; like RL the student learns from its *own* samples (see 2.6) |

### 2.2 Key words

| Term | Meaning |
|---|---|
| Query / prompt `x` | The training question |
| Rollout `y` | One answer the student writes for `x` |
| **State** `s_i = (x, y_<i)` | The question plus everything written before token `i`. This is what the model "sees" before choosing token `i` |
| Teacher `π_T`, student `π_θ` | Next-token distributions of the two models |

One question × 64 rollouts per step × thousands of tokens per rollout = **tens of thousands of states per step**.
So "one training example" is a lot of training signal.

### 2.3 The loop

```mermaid
flowchart LR
    Q["One query x"] --> R["Student writes 64 answers<br/>(on-policy rollouts)"]
    R --> S["Every token position = a state<br/>s_i = (x, y_&lt;i)"]
    S --> T["Teacher and student both give<br/>next-token distributions at s_i"]
    T --> A["Per-token signal<br/>A_i = log π_T(y_i|s_i) − log π_θ(y_i|s_i)"]
    A --> U["Update student<br/>(AdamW, lr 1e-6)"]
    U --> R
```

### 2.4 Equations

**OPD objective (Eq. 1):** reverse KL on the states the student visits

$$\mathcal{L}_{OPD}(\theta)=\mathbb{E}_{x\sim D,\;y\sim\pi_\theta}\Big[\sum_{i=1}^{L}\mathrm{KL}\big(\pi_\theta(\cdot\mid s_i)\,\|\,\pi_T(\cdot\mid s_i)\big)\Big]$$

**Sampled-token estimate (Eq. 2):** the per-token "advantage"

$$A_i=\log\pi_T(y_i\mid s_i)-\log\pi_\theta(y_i\mid s_i)$$

If the teacher likes token `y_i` more than the student does, `A_i > 0` and the student is pushed toward it. This signal is
*local* (it does not depend on whether the final answer is right) and *dense* (every token gets one).

**Top-k estimate (Eq. 3):** the student's top-k tokens, renormalized to `π̃_θ`

$$A_i^{top\text{-}k}=\sum_{v\in\mathrm{TopK}(\pi_\theta(\cdot\mid s),k)}\tilde\pi_\theta(v\mid s)\big[\log\pi_T(v\mid s)-\log\pi_\theta(v\mid s)\big]$$

**State coverage (Eq. 5).** Take the teacher's last hidden vector at each state. Cluster the states that full-data OPD visits into `K = 200` groups with K-means.
Coverage is the share of groups a setting reaches:

$$\mathrm{Cov}(S)=\frac{1}{K}\big|\{c(s):s\in S\}\big|$$

**Distance (Eq. 6) and absorption rate (Eq. 7).** How far apart teacher and student still are, and how much of that one update closes:

$$d_t=\frac{1}{|T_t|}\sum_{i\in T_t}\big|\log\pi_T(y_i\mid s_i)-\log\pi_{\theta_t}(y_i\mid s_i)\big|,\qquad v_t=\frac{d_t-d_{t+1}}{d_t}$$

### 2.5 Pseudocode for one-shot OPD

```
Input: student π_θ, frozen teacher π_T, ONE query x, steps N, batch B = 64
for t = 1 .. N:
    Y ← sample B answers y ~ π_θ(· | x)                 # on-policy: student writes
    for each answer y in Y, each position i:
        s_i ← (x, y_<i)                                 # a state
        A_i ← log π_T(y_i | s_i) − log π_θ(y_i | s_i)   # teacher's per-token signal (Eq. 2)
    loss ← − mean over all generated tokens of  stopgrad(A_i) · log π_θ(y_i | s_i)
    θ ← AdamW step on loss (gradient clip 1.0)
    d_t ← mean |A_i|                                    # distance (Eq. 6), for monitoring
```

### 2.6 OPD is reinforcement learning with a per-token reward

In class (Dec 7, model training) we mapped RLHF onto reinforcement learning: state, action, reward, policy. OPD fits the same table, which is why the paper calls it *dense KL-constrained RL* (Section 2.2):

| RL concept | RLHF (class) | One-shot RLVR | **OPD** |
|---|---|---|---|
| State | Prompt + conversation | Prompt | **Prefix `s_i = (x, y_<i)`** |
| Action | Whole response | Whole response | **Next token `y_i`** |
| Reward | Reward-model score, once per response | 1 if the final answer is right, else 0 | **`log π_T(y_i\|s_i)` at every token** (minus the student's own log-prob, Eq. 2) |
| Policy | The LLM's weights | The LLM's weights | The student's weights `θ` |
| Ends when | Response is scored | Every rollout is right (no more variance) | Student matches the teacher |

The loss in 2.5, `−stopgrad(A_i) · log π_θ(y_i|s_i)`, is a standard policy-gradient update with `A_i` as the advantage. Two consequences the paper relies on:

- **The signal never "runs out" on a solved question.** RLVR's reward is the same for every rollout once the model always answers correctly, so its advantage is zero. OPD's per-token gap is still non-zero, which is why OPD's gain is more than twice RLVR's on the same query (Section 7.2).
- **Why *reverse* KL, `KL(π_θ ‖ π_T)`?** It is measured on the student's own samples, so it only needs the teacher's probability of tokens the student actually wrote. It is also *mode-seeking*: the student is pushed to put its mass where the teacher is confident, instead of spreading over everything the teacher finds possible. The paper uses no extra KL-to-reference penalty (KL coefficient 0, Table 3).

### 2.7 Runnable code

[`opd_core.py`](opd_core.py) implements all of the above in PyTorch with a tiny transformer, so it runs on a laptop CPU:
`sample_rollouts`, `opd_loss` (both Eq. 2 and Eq. 3), `distance`, `absorption_rate`, and `state_coverage`.
`main()` runs one-shot OPD on a single prompt. Sample output:

```
step   0  distance 0.685
step  50  distance 0.291
absorption rate, early: 0.036 per step, late: 0.010 per step
```

The distance keeps falling, but each step closes less of it: the same slowdown the paper reports.

*Note:* the teacher here is an untrained random `TinyGPT`, so this shows the **mechanics** of the loop, not a real capability gap. The coverage printout clusters the run's own early rollouts, not a separate full-data run, so it illustrates Eq. 5 rather than reproducing it.

---

## 3. Results

**Setup.** Students are 1.5B–7B models (DeepSeek-R1-Distill-Qwen-1.5B, Llama-3.2-3B-Instruct, OLMo-3-7B).
Each teacher is a stronger, post-trained model from the same family. Math training data is DAPO-Math-17K.
Evaluation uses MATH-500, AMC 2023 and AIME 2025 (math), LiveCodeBench v6 (code), Multi-IF (instruction following) and BFCL v3 (tool use).

| Finding | Evidence |
|---|---|
| 1 query recovers most of full-data OPD's gain | Math: 68.5 vs 69.8 at step 300 (**87%** of the full-data gain); 68.4 vs 72.1 at step 1000 (**72%**). Code / instruction following / tool use: 73% / 66% / 64% of the teacher–student gap |
| Works across model families | Math average up 77.1→85.5 (Qwen), 28.2→40.2 (Llama), 70.8→82.4 (OLMo) |
| Query difficulty does not matter | Easy, medium and a query the student **never** solves all give similar gains |
| 1 query reaches most states | **71.5%** state coverage, 65.9% already by step 100 |
| Variety, not count, matters | 16 queries from 16 topics: 98.9% coverage, 70.9 accuracy. 16 queries from 1 topic: 76.8% coverage, 69.9 |
| 16 diverse queries match full data | 70.9 vs 70.8 (single domain); **101%** of full-data gain in multi-teacher OPD |
| Learning slows the same way for any data size | All runs remove 78–84% of their step-30 distance by step 300; absorption rate falls 4–6× |
| Fixed states still take hundreds of steps | Reusing the same 64 answers for every update still improves for ~200 steps |
| Content-light prompts work | An empty prompt ending in `<think>` and off-topic WildChat prompts get close to real math queries |
| OPD beats one-shot RLVR | Same query, 1000 steps: OPD's validation gain is more than 2× RLVR's |

![coverage vs accuracy](coverage_vs_accuracy.png)

*Figure: redrawn from the paper's Figures 7–8 with [`make_figure.py`](make_figure.py).*

---

## 4. Critique and applications

### What the evidence supports
- The main result is replicated across 4 task domains, 3 model families, 3 difficulty levels, 3 temperatures and 3 response-length limits.
- The diversity claim has a proper control: same number of queries (16), only diversity changes, and the result changes.
- The fixed-state ablation and the learning-rate test (Appendix C.2) support the claim that the *algorithm* sets the pace.

### Limitations and open questions
1. **Coverage needs the expensive run first.** Clusters are built from full-data OPD rollouts. To use coverage for choosing data,
   you would need a way to estimate it *without* a full-data run. The paper lists this as future work.
2. **Coverage counts every cluster equally.** A cluster visited once counts the same as one visited thousands of times.
   It says *where* the student went, not how much useful teacher signal was there.
3. **Small models only.** Students are 1.5B–7B. Frontier labs use OPD on far larger models. It is unknown whether one query still covers enough states at that scale.
4. **Teachers are close to the student.** Most teachers are the same family and size as the student (JustRL-1.5B is also by some of the same authors).
   A teacher that thinks very differently could change the result.
5. **Saves data, not compute.** One-shot OPD still runs hundreds of steps with 64 rollouts each. The saving is in collecting and cleaning data.
6. **Uncertainty is limited.** The coverage error bars come from resampling rollouts, not from retraining, and the paper does not report repeated training runs with different random seeds.
7. **Why does learning slow down?** The paper shows the slowdown is not caused by the data and only rescales with the learning rate. It does not explain the cause.
8. **The one-shot share shrinks with longer training.** One query recovers 87% of full-data OPD's gain at step 300 but 72% at step 1000 (68.4 vs 72.1): full-data OPD keeps climbing while one-shot flattens. "One example is enough" is strongest for short runs; over long runs, the missing ~28% of states starts to matter.
9. **OPD is capped by its teacher.** The student is trained to match `π_T`, so it cannot exceed the teacher on the visited states. RL does not have this ceiling (Section 7.2).
10. **"Full data" is not always full.** For instruction following, "full data" is a sampled subset of UltraData-SFT.

### Where this is useful
- **Low-data domains.** If you have a good teacher but few prompts (a niche field, a new language), a handful of diverse prompts may be enough.
- **Data selection.** Pick prompts that lead to *different* reasoning states (for example, one per embedding cluster) rather than collecting more of the same kind.
- **Research direction.** The bottleneck is how fast the student absorbs feedback. The authors suggest reusing each batch for several updates, or weighting tokens by how much signal they still carry.

### Is the paper current?
It was posted September 3, 2026, so it is current as of this project (December 2026). It is a preprint and has not been peer-reviewed yet.

---

## 5. Interactive demo

**Link:** https://cvnnix.github.io/genai-one-shot-on-policy-distillation/
(Hosted with GitHub Pages: Settings → Pages → Source: *Deploy from a branch*, Branch: `main`, Folder: `/ (root)`.)
**Run locally:** open `index.html` in a browser (needs internet for Chart.js), or run `python -m http.server` in the repo folder and go to `http://localhost:8000`.

**What it is.** A small simulation you can run in the browser. A teacher and a student are small next-token models over 24 tokens in 6 topics.
A state is the last two tokens (576 states). The student is trained with OPD (reverse KL on the states it visits, 64 answers per step).
You choose the training prompts and see three charts update:

1. **Gap closed on held-out prompts:** how close the student gets to the teacher
2. **State coverage:** Eq. 5, measured against the full-data run
3. **Distance left:** Eq. 6, divided by its step-30 value, on a log scale

**Settings to compare:** 1 prompt · 6 prompts from 1 topic · 6 prompts from 6 topics · all 36 prompts · 1 prompt with fixed answers (off-policy).
You can also change the learning rate, number of steps and random seed.

**Default results (seed 7, lr 40, 300 steps):**

| Setting | % of full-data gain | State coverage |
|---|---|---|
| 1 prompt | 61% | 71% |
| 6 prompts, 1 topic | 80% | 89% |
| 6 prompts, 6 topics | 99% | 98% |
| All 36 prompts | 100% | 100% |
| 1 prompt, off-policy | 41% | 10% |

Other random worlds (same lr and steps), so you can see how much depends on the seed:

| World seed | 1 prompt | 6 prompts, 1 topic | 6 prompts, 6 topics | 1 prompt, off-policy |
|---|---|---|---|---|
| 7 (default) | 61% | 80% | 99% | 41% |
| 1 | 81% | 86% | 99% | 41% |
| 2 | 93% | 91% | 97% | 76% |
| 3 | 78% | 84% | 99% | 43% |

**The robust result is the diverse-prompts row** (97–99% in every world). How much one prompt alone gets depends on the world (61–93%), just as the paper's one-shot share depends on the query and the training length.

This reproduces the paper's pattern on a small scale. For world seeds 1, 2, 3 and 7, six diverse prompts always land within 4 points of full data, and fixed answers (off-policy) always do worst. The gap between "1 prompt" and "6 prompts, 1 topic" changes with the seed, and for seed 2 they swap.
**Limit:** the models are lookup tables, not transformers, so learning in one state does not spread to similar states.
For the transformer version of the core step, see `opd_core.py`.

---

## 6. Question for the audience

> **The paper trains on the student's *own* fresh answers. Suppose instead we take one query, sample 64 answers once,
> and reuse those same 64 answers for every update. Will this "one-shot, off-policy" run do better, the same, or worse than normal one-shot OPD? Why?**

*Pause and think before reading on.*

<details>
<summary>Answer</summary>

**It depends on how many *distinct* answers you reuse, and it stalls either way.** With only 1 distinct fixed answer, it is clearly worse: 60.6% vs 66.9% for normal one-shot OPD (Figure 8). With all 64 distinct answers, it comes close (66.6%), but  in the paper (Figure 10) that fixed-answer run improves for about 200 steps and then **stops**,
while normal one-shot OPD keeps improving. Its final score (66.6%, averaged over steps 300–500) is about where normal one-shot OPD already is at step 300 (66.9%).
And fewer distinct fixed answers is clearly worse: reusing just 1 answer reaches only 60.6% (Figure 8).

Why: OPD learns from **states**. Fixed answers mean a fixed set of states. As the student changes, it would start writing
different text and reach new states, but fixed answers never show it those states. So it learns the old states and then runs out.
Fresh answers keep adding new states (coverage keeps growing) **and** train the student on the states it actually visits at test time.
The paper's other point: even this fixed set took ~200 steps to learn, so slow learning is a property of the algorithm, not of running out of data.

You can check this yourself in the demo: compare "1 prompt" with "1 prompt, fixed answers (off-policy)". Its coverage stays flat.
</details>

---

## 7. References

1. **Main paper.** Fu, Z., He, B., Zuo, Y., Huang, H., Zhang, J., Xiao, R., Qian, C., Luo, Q., Gao, H., Wang, Y., Liu, Z., Ding, N., & Xiao, C. (2026).
   *Rethinking On-Policy Distillation of Large Language Models II: One Training Example.* arXiv:2609.04172. https://arxiv.org/abs/2609.04172
   Code: https://github.com/Thinking-Space/One-Shot-OPD
2. **Agarwal, R., et al. (2024).** *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes (GKD).* ICLR 2024. https://arxiv.org/abs/2306.13649
   *Why it helps:* this is the paper that set up OPD (student-written answers + teacher feedback). Read it to see where Eq. 1 comes from and why on-policy beats off-policy distillation.
3. **Hinton, G., Vinyals, O., & Dean, J. (2015).** *Distilling the Knowledge in a Neural Network.* https://arxiv.org/abs/1503.02531
   *Why it helps:* the original distillation paper. It explains why matching the teacher's full softmax distribution (with a temperature) teaches more than matching only the correct answer, which is the idea OPD's per-token target builds on.
4. **Wang, Y., et al. (2025).** *Reinforcement Learning for Reasoning in Large Language Models with One Training Example.* NeurIPS 2025. https://arxiv.org/abs/2504.20571
   *Why it helps:* this is the one-shot RLVR result that inspired this paper. It is useful for comparing why one example works in RL (sparse reward) versus OPD (dense per-token feedback).
5. **Li, Y., Zuo, Y., He, B., et al. (2026).** *Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe.* arXiv:2604.13016. https://arxiv.org/abs/2604.13016
   *Why it helps:* part I of this series by the same group. It covers the algorithm side (when OPD works and fails) and defines the top-k overlap metric used here.

---

## Repository contents

```
README.md                  this document
PRESENTATION.md            15-minute script, slide by slide (both partners)
opd_core.py                documented PyTorch implementation of the core OPD step and metrics
make_figure.py             makes coverage_vs_accuracy.png from the paper's numbers
requirements.txt           Python packages
index.html, sim.js         interactive demo (GitHub Pages)
coverage_vs_accuracy.png   results figure
```

**Setup:** `pip install -r requirements.txt`, then `python opd_core.py`.

**Repository:** https://github.com/cvnnix/genai-one-shot-on-policy-distillation

## Who did what
| Member | Parts |
|---|---|
| Connie Kang | First full draft of the README and the 15-slide script; the interactive demo (`index.html`, `sim.js`); `opd_core.py`; `make_figure.py` and the results figure |
| Steven (I-Min) Chen | Paper analysis and fact-check of every number against the PDF; course connections (2.1); OPD-as-RL mapping (2.6); distillation background; added critique points 8–9; demo seed check across worlds; revised audience-question answer |
