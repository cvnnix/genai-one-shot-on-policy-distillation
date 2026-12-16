# One-shot OPD presentation script

The talk runs 15:00 over 15 slides, about 7½ minutes each for Connie and Steven. The script is written to be spoken at an easy pace (about 100 words a minute), which leaves room for slide changes, the demo and the pause after the question. Say it in your own words; the italic lines in brackets are stage directions, not lines to read.

## Timing

| # | Slide | Speaker | Time |
| --- | --- | --- | --- |
| 1 | One training example is enough | Connie | 0:00–0:45 |
| 2 | Three ways to train a model after pretraining | Connie | 0:45–2:00 |
| 3 | The question: how much data does OPD need? | Connie | 2:00–3:00 |
| 4 | Key idea: OPD learns from states | Steven | 3:00–4:00 |
| 5 | The OPD training loop | Steven | 4:00–4:45 |
| 6 | The equations | Steven | 4:45–5:45 |
| 7 | Pseudocode for one-shot OPD | Connie | 5:45–6:30 |
| 8 | One query recovers most of the gain | Connie | 6:30–7:45 |
| 9 | Variety of states matters | Connie | 7:45–8:45 |
| 10 | Data-overfed, algorithm-starved | Steven | 8:45–9:45 |
| 11 | Try it: the playground (live site) | Steven | 9:45–11:45 |
| 12 | What holds up, and what is still open | Steven | 11:45–12:50 |
| 13 | Question for you | Connie | 12:50–13:35 |
| 14 | It helps at first, then stalls | Connie | 13:35–14:15 |
| 15 | Takeaways | Both | 14:15–15:00 |

Before recording: open the live site in a second tab on the Playground tab, and check that Steven’s name is on slide 1.

## 1. Problem and contribution

### Slide 1 · One training example is enough · Connie · 0:00–0:45

Hi everyone, I’m Connie, and this is Steven. Today we’re presenting a paper from September 2026: “Rethinking On-Policy Distillation of Large Language Models II: One Training Example.” When labs train a small model to learn from a bigger one, they usually use thousands of prompts. This paper asks what happens if you use just one. The answer is surprising: one prompt gets you most of the way, and sixteen well-chosen prompts get you all the way. We’ll explain why, show you a demo, and end with a question for you.

### Slide 2 · Three ways to train a model after pretraining · Connie · 0:45–2:00

To see why that matters, let’s look at how models are trained after pretraining. There are three main options. With supervised fine-tuning, the model copies text written by a teacher or a person. It gets feedback on every token, but on text it would never write itself. With reinforcement learning, the model writes its own answers, but it only hears “right” or “wrong,” once per answer. On-policy distillation, or OPD, takes the best of both. The student writes its own answer, and a stronger teacher model scores every token. That’s why OPD is now part of how models like Qwen3 and DeepSeek-V4 are trained.

### Slide 3 · The question: how much data does OPD need? · Connie · 2:00–3:00

So what was missing? Earlier OPD papers focused on the algorithm: which loss to use, and when it breaks. Nobody had asked how much data it needs. But there was a hint. A reinforcement learning paper had shown that one training example can keep a model improving for a long time. So these authors ran the same test on OPD, and found three things. One math question gets 72 percent of the improvement from all seventeen thousand. Sixteen varied questions match the full dataset, even with three teachers at once. And they sum it up in one phrase: OPD is “data-overfed but algorithm-starved.” Steven will explain what that means.

## 2. How it works

### Slide 4 · Key idea: OPD learns from states · Steven · 3:00–4:00

Thanks, Connie. To follow this paper, you need one word: state. A state is the question plus everything the student has written so far. It’s exactly what the model sees right before it picks the next token. This is where the transformer comes in. Because of the causal mask, one forward pass gives a next-token prediction at every position, so the teacher can score every state at once. Now let’s count: one question, 64 answers per step, thousands of tokens per answer. That’s tens of thousands of states every step. So one training example is a lot more signal than it sounds.

### Slide 5 · The OPD training loop · Steven · 4:00–4:45

Here’s one round of training. We start with our single question. The student writes 64 answers of its own. The teacher scores every token, and the gap between teacher and student becomes the training signal. The student takes one update step, and then it all repeats. The key detail is that the student writes fresh answers every time. Because it keeps changing, it keeps reaching new states, even with the same question. The paper runs this for 300 to 1,000 steps.

### Slide 6 · The equations · Steven · 4:45–5:45

Here are the equations behind that loop. Equation 1 is the goal: make the student match the teacher, measured on the states the student actually visits. That’s a reverse KL divergence. In practice they use Equation 2. For each token the student wrote, take the teacher’s log-probability minus the student’s. If the teacher liked that token more, the number is positive and the student moves toward it. So the signal is dense, because every token gets one, and it doesn’t care whether the final answer was right. Equation 3 is a less noisy version using the student’s top 16 tokens. Connie, want to show how you’d code it?

### Slide 7 · Pseudocode for one-shot OPD · Connie · 5:45–6:30

Sure. This pseudocode is all you need. Each step, the student writes 64 answers, and for every token we compute A from Equation 2. The loss is minus A times the student’s log-probability, with A held constant. If that looks familiar, it’s a policy-gradient update, like in reinforcement learning, except the teacher gives a reward on every token instead of once at the end. We also track the distance, the average size of A, to see how close the two models are. Our repo has a working version that runs on a laptop.

## 3. Results

### Slide 8 · One query recovers most of the gain · Connie · 6:30–7:45

So, does it work? Pretty convincingly. In math, one question gets 72 percent of the full-data gain after a thousand steps. In coding, instruction following and tool use, it closes about two-thirds to three-quarters of the gap to the teacher. It works for Qwen, Llama and OLMo models. And here’s the part I found most interesting: the question’s difficulty doesn’t matter. Even a question the student never gets right works, because the feedback is about each token, not the final answer. Two more surprises: an empty prompt or random chat messages work almost as well, and OPD improves more than twice as much as reinforcement learning on the same question.

### Slide 9 · Variety of states matters · Connie · 7:45–8:45

So why does one question go so far? The authors measure what they call state coverage. They group all the states from full-data training into 200 clusters, then check what share of those clusters a run reaches. On the left, one question already reaches about 71 percent, mostly in the first hundred steps. Sixteen diverse questions reach almost 99. On the right, accuracy follows the same pattern. The key test is at the bottom: sixteen questions from one topic only reach about 77 percent, and score lower. Same number of questions, less variety, worse result. Steven?

### Slide 10 · Data-overfed, algorithm-starved · Steven · 8:45–9:45

Now we can unpack that phrase. “Data-overfed” means one question’s answers already reach most of the states the full dataset does, so the data gives more feedback than the student can use. “Algorithm-starved” is about learning speed. Each update closes a smaller and smaller share of the remaining gap, and that slowdown looks the same with one question or seventeen thousand. Between steps 30 and 300, every run closes about 80 percent of its remaining gap. So the bottleneck isn’t data. It’s how fast the student can learn.

## 4. Demo and critique

### Slide 11 · Try it: the playground (switch to the live site) · Steven · 9:45–11:45

We wanted you to see this for yourself, so we built a small playground. *(Switch to the Playground tab.)* It has a tiny teacher and student over 24 tokens in 6 topics, and a state is just the last two tokens. Before I run it, take a guess: how much of the full-data gain will one prompt get? *(Pick a guess, then press Run.)*

One prompt gets about 61 percent of the gain and reaches about 71 percent of the states. Now compare the two six-prompt settings. Six prompts from six topics basically match full data. Six from the same topic stall around 80 percent: that’s the variety effect again. The dashed line reuses fixed answers, and its coverage stays flat. In the distance chart, every line bends the same way, which is the algorithm-starved part. *(Change the seed to 1 and run again.)* The exact numbers move, but diverse prompts still match full data and fixed answers still come last. One caveat: these are tiny lookup tables, not transformers, so this shows the idea, not the paper’s experiment.

### Slide 12 · What holds up, and what is still open · Steven · 11:45–12:50

So how much should we trust this? A lot of it holds up. The result repeats across four kinds of tasks and three model families, and the diversity test is a clean control. But there are real limits. Coverage is measured against a full-data run, so you’d need the expensive training first before you could use it to pick data. Every cluster counts the same, however often it’s visited. They only tested small models, up to seven billion parameters, with teachers that are close to their students. It saves data, not compute. And the paper shows that learning slows down, but not why. Connie will wrap up with a question.

## 5. Question, answer and wrap-up

### Slide 13 · Question for you · Connie · 12:50–13:35

Now it’s your turn. Normally the student writes fresh answers every step. What if we sampled 64 answers once, at the start, and reused them for every update? Would that do better, the same, or worse? And why? Here’s a hint: think about what OPD actually learns from. Pause the video and think it through. *(Stay on this slide about 15 seconds.)*

### Slide 14 · It helps at first, then stalls · Connie · 13:35–14:15

Here’s the answer. Reusing answers helps at first, but it improves for about 200 steps and then stops, while fresh answers keep going. And reusing just one answer is clearly worse: about 61 percent, compared with 67. It comes back to states. Fixed answers mean a fixed set of states. As the student learns, it would start writing new text and reaching new states, but it never trains on them. You saw this in the demo, where the fixed-answer line’s coverage stayed flat.

### Slide 15 · Takeaways · Both · 14:15–15:00

**Connie:** To sum up: OPD gets more teacher feedback than it can use. What matters is which states your prompts lead to, not how many prompts you have. So with a strong teacher and little data, a few varied prompts may be all you need.

**Steven:** And the big open question is how to make the student learn faster from the feedback it already gets. The code and the playground are in our repo. Thanks for watching!
