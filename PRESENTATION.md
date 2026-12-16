# One-shot OPD presentation script


The talk runs 15:00 over 15 slides: Connie speaks for 7:45 and Steven for 7:15. Read each block in your own voice; the words are a guide, not a script to recite. The speaker notes in the slideshow match this doc.

## Timing

| # | Slide | Speaker | Time | Show on screen |
| --- | --- | --- | --- | --- |
| 1 | One training example is enough | Connie | 0:00–0:45 | Intro |
| 2 | Three ways to train a model after pretraining | Connie | 0:45–2:00 | Slide (or Idea tab: the three cards at the bottom) |
| 3 | The question: how much data does OPD need? | Connie | 2:00–3:00 | Intro (the four numbers) |
| 4 | Key idea: OPD learns from states | Steven | 3:00–4:00 | Idea |
| 5 | The OPD training loop | Steven | 4:00–4:45 | Walkthrough, scenes 1–3 |
| 6 | The equations | Steven | 4:45–5:45 | Walkthrough, scene 4 |
| 7 | Pseudocode for one-shot OPD | Connie | 5:45–6:30 | Slide |
| 8 | One query recovers most of the gain | Connie | 6:30–7:45 | Results: charts 1 and 2 |
| 9 | Variety of states matters | Connie | 7:45–8:45 | Results: chart 3 (point at the orange control) |
| 10 | Data-overfed, algorithm-starved | Steven | 8:45–9:45 | Walkthrough, scene 5 |
| 11 | Try it: the demo (switch to the live page) | Steven | 9:45–11:45 | Playground: guess → Run → 6-prompt lines → scrubber → new seed |
| 12 | What holds up, and what is still open | Steven | 11:45–13:00 | Slide |
| 13 | Question for you | Connie | 13:00–13:45 | Discuss: “Your turn” (don’t reveal yet) |
| 14 | It helps at first, then stalls | Connie | 13:45–14:30 | Discuss: press “Reveal the answer” |
| 15 | Takeaways | Both | 14:30–15:00 | Slide, then Intro to close |

Before recording: open the demo page in a second tab, and check the GitHub link on slides 1, 11 and 15.

The demo page has six tabs: Intro, Idea, Walkthrough, Results, Playground and Discuss. Each tab has its own link (for example `…/#watch`), so you can jump straight to it. While on the page, press `]` for the next tab and `[` for the previous one. In the Walkthrough, use the arrow buttons to step through the five scenes at your own pace instead of Play. The "Check yourself" quiz on the Discuss tab is for viewers after the talk; skip it in the 15 minutes.

## 1. Problem and contribution

### Slide 1 · One training example is enough · Connie · 0:00–0:45

Hi, I’m Connie, and with me is Steven. Today we’re presenting “Rethinking On-Policy Distillation of Large Language Models II: One Training Example,” posted in September 2026 by a team led from Tsinghua University. Big AI labs train small models by having them learn from a bigger model, usually on thousands of prompts. This paper asks a simple question: what if you used just one prompt? The surprising answer is that one prompt gets most of the way, and 16 well-chosen prompts match all 17,000. We’ll cover the problem, how the method works, the results, a demo, our critique, and then a question for you.

### Slide 2 · Three ways to train a model after pretraining · Connie · 0:45–2:00

After pretraining, there are three main ways to improve a model. Supervised fine-tuning, or classic distillation, copies text written by a teacher or by humans. It gives feedback on every token, but on text the student would never write itself. So at test time, once the student writes one unusual token, it lands in a situation it never trained on, and mistakes snowball. That’s called exposure bias. Reinforcement learning with verifiable rewards lets the student write its own answers, but it only gets one score per answer: right or wrong. On-policy distillation, or OPD, combines the two. The student writes its own answer, and a stronger teacher model scores every single token of it. That’s why OPD is now part of post-training for frontier models like Qwen3, GLM-5, DeepSeek-V4 and Kimi K3.

### Slide 3 · The question: how much data does OPD need? · Connie · 2:00–3:00

Earlier papers on OPD studied the algorithm: which loss to use, and when it fails. But nobody asked how much training data it actually needs. For reinforcement learning, an earlier paper had shown that one example can keep a model improving. This paper runs the same test on OPD, and makes three contributions. First, one math question recovers 72% of the gain you get from training on all 17,000. Second, 16 varied questions match full-data training, and that also holds when one student learns from three teachers at once. Third, they explain why with one phrase: OPD is “data-overfed but algorithm-starved.” Steven will explain what that means.

*Hand over to Steven.*

## 2. How it works

### Slide 4 · Key idea: OPD learns from states · Steven · 3:00–4:00

The key word in this paper is “state.” A state is the question plus everything the student has written so far, so it’s exactly what the model sees before it picks the next token. A transformer with a causal mask gives the next-token distribution at every prefix of a sequence in one forward pass. So the teacher can score the student at every state without any extra machinery. This is the same causal mask and the same prefix the KV cache stores that we built in class, and the teacher’s target is just its output logits, from the unembedding matrix, through a softmax. Now count: one question, times 64 answers per step, times thousands of tokens per answer. That’s tens of thousands of states every step. So “one training example” is a lot more training signal than it sounds.

### Slide 5 · The OPD training loop · Steven · 4:00–4:45

Here’s the loop, left to right. We start with one query, the same one every step. The student writes 64 answers of its own. The teacher gives its next-token distribution at every state in those answers. We compare teacher and student on each token to get a per-token signal. Then we take one update step and go back, and the student writes fresh answers. Those fresh answers matter: because the student keeps changing, it keeps reaching new states, even with one query. The paper runs this for 300 to 1,000 steps.

### Slide 6 · The equations · Steven · 4:45–5:45

Equation 1 is the objective: the reverse KL divergence between the student and the teacher, averaged over the states the student actually visits. In practice they use Equation 2, the per-token signal: the teacher’s log-probability of the token the student wrote, minus the student’s own log-probability. If the teacher likes that token more than the student does, the signal is positive and the student moves toward it. Two things to notice. It’s dense, because every token gets one. And it’s local: it doesn’t care whether the final answer is right. Equation 3 is a lower-noise version: keep the student’s top 16 tokens and renormalize, exactly the top-k step from our sampling lecture. And here’s the link to Dr. Bell’s RLHF table from December 7: in OPD the state is the prefix, the action is the next token, the policy is the student’s weights, and the reward is the teacher’s log-probability at every token. So OPD is reinforcement learning with a reward on every token, which is why it keeps learning even after the question is solved.

*Hand over to Connie.*

### Slide 7 · Pseudocode for one-shot OPD · Connie · 5:45–6:30

This pseudocode is all you need to implement the core step. Each step, sample 64 answers from the student. For every token, compute the signal A from Equation 2. The loss is minus A times the student’s log-probability, with A treated as a constant. That’s just a policy-gradient update where the teacher hands out a reward on every token. We also track the distance, the average size of A, to see how far apart the two models still are. Our repo has a working PyTorch version with a tiny transformer that runs on a laptop.

## 3. Results

### Slide 8 · One query recovers most of the gain · Connie · 6:30–7:45

So does it work? In math, one question recovers 87% of the full-data gain at step 300, and 72% after 1,000 steps: 68.4 versus 72.1. Keep that drop in mind for the critique. In code, instruction following and tool use, one question closes 64 to 73% of the gap between student and teacher. It works for three model families: Qwen, Llama and OLMo. And difficulty doesn’t matter. An easy question, a medium one, and a question the student never solves all give similar gains, because the feedback is per token, not right or wrong. Two more surprises: even an empty prompt or random chat messages work almost as well as real math questions. And on the same single question, OPD gains more than twice as much as one-shot reinforcement learning.

### Slide 9 · Variety of states matters · Connie · 7:45–8:45

To explain why, the authors measure state coverage. They take the teacher’s hidden vector at each state, group all the states from full-data training into 200 clusters, and count what share of the clusters a run reaches. On the left: one query already reaches 71.5% of them, most of it in the first 100 steps. Sixteen diverse queries reach 98.9%. On the right: accuracy follows coverage, and at 16 queries it matches full data. The key control is below. Sixteen queries all from one topic reach only 76.8% coverage and score lower. Same count, less variety, worse result.

*Hand over to Steven.*

### Slide 10 · Data-overfed, algorithm-starved · Steven · 8:45–9:45

This is the paper’s main explanation. Data-overfed: one query’s answers already reach most of the states that full-data training reaches, so the data supplies more feedback than the student uses. Algorithm-starved: the authors measure the absorption rate, the share of the remaining teacher–student gap that one update closes. It keeps falling, and it falls the same way with 1, 4, 16 or all 17,000 queries. Every run removes 78 to 84% of its step-30 distance by step 300. Even training on a fixed set of states takes about 200 steps. So the limit is how fast the student learns, not how much data it has.

## 4. Demo and critique

### Slide 11 · Try it: the demo · Steven · 9:45–11:45

*Switch to the live demo page.*

We built a small simulation to make this visible. There’s a tiny teacher and student over 24 tokens in 6 topics, and a state is the last two tokens. Before I press Run, guess: how much of the full-data gain will one prompt get? Pause and think. *(Wait 3 seconds, then press Run.)*

In this world, one prompt gets about 61% of the full-data gain and reaches 71% of the states. In other random worlds it ranges from about 60 to 90%, so don’t read too much into that one number. Now compare the two six-prompt settings. Six prompts from six different topics match full data, at 99%. Six prompts from one topic stop at 80%. Same count, less variety. The dashed off-policy line reuses fixed answers, and its coverage stays flat at 10%. And in the distance chart, every line bends flatter at a similar pace, which is the “algorithm-starved” part. *(Change the seed to 1 and press Run.)* With a new random world, one prompt does better, but six diverse prompts still match full data and fixed answers still come last. That diverse-prompt result is the part that holds every time. One honest limit: our models are lookup tables, not transformers, so learning in one state doesn’t spread to similar states.

### Slide 12 · What holds up, and what is still open · Steven · 11:45–13:00

What holds up: the result repeats across four task domains and three model families, and the diversity test is a clean control where only variety changes. Now the limits. First, coverage is measured against clusters built from a full-data run, so you’d have to do the expensive run before you could use it to choose data. Second, every cluster counts equally, however often it’s visited. Third, only small students were tested, 1.5 to 7 billion parameters. Fourth, the teachers are close to their students, mostly the same family and size. Fifth, it saves data, not compute: you still run hundreds of steps. Sixth, the one-shot advantage shrinks with longer training, from 87% of the full-data gain at step 300 to 72% at step 1,000, so one example is strongest for short runs. Seventh, OPD can only approach its teacher, never pass it. And finally, the paper shows that learning slows down, but not why.

*Hand over to Connie.*

## 5. Question, answer and wrap-up

### Slide 13 · Question for you · Connie · 13:00–13:45

Now a question for you. Normal one-shot OPD has the student write fresh answers at every step. Suppose instead we sample 64 answers once, at the start, and reuse those same answers for every update. Will one-shot OPD do better, the same, or worse? And why? Here’s a hint: think about what OPD actually learns from. Pause the video and think it through.

*Stay on this slide for about 15 seconds.*

### Slide 14 · It helps at first, then stalls · Connie · 13:45–14:30

Here’s the answer. Reusing fixed answers still helps at first, but it improves for about 200 steps and then stops, while fresh answers keep improving. How much it helps depends on how many distinct answers you reuse. Reusing a single answer reaches only 60.6%, compared with 66.9% for normal one-shot OPD. Reusing all 64 distinct answers gets close, 66.6%, but it still stalls while fresh answers keep going. The reason is states. Fixed answers mean a fixed set of states. As the student changes, it would write new text and reach new states, but it never gets trained on them. You saw this in our demo: the off-policy line’s coverage stayed flat.

### Slide 15 · Takeaways · Both · 14:30–15:00

**Connie:** The main takeaway: OPD has more teacher feedback than it can use. What matters is which states your prompts lead to, not how many prompts you have. So if you have a strong teacher but little data, a few varied prompts may be enough.

**Steven:** And the next step for the field is making the student learn faster from the feedback it already gets. Everything is in our repo, including the code and the demo. Thanks for watching.
