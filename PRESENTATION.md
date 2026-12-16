# One-shot OPD presentation script

The talk runs 15:00 over 15 slides, about 7½ minutes each for Connie and Steven. Say it in your own words at an easy pace. **Bold “▶ press →” cues mark where to press the right-arrow key; don’t read them out.** Words in *(italics in brackets)* after a term show how to say it.

> [!TIP]
> **Everything you need is in the slide deck:** https://cvnnix.github.io/genai-one-shot-on-policy-distillation/present.html
> The animations, charts and playground run are built in, so there is nothing to click on the website. Press <kbd>N</kbd> on the deck to open the **script window**: it shows this script in large text, highlights the next ▶ cue in orange and has a timer. Press <kbd>F</kbd> for full screen. <kbd>→</kbd> / space = next, <kbd>←</kbd> = back.

## Timing

| Chunk | # | Slide | Speaker | Time | ▶ cues |
| --- | --- | --- | --- | --- | --- |
| 🟦 | 1 | One training example is enough | Connie | 0:00–0:45 | 0 |
| 🟦 | 2 | Three ways to train a model after pretraining | Connie | 0:45–2:00 | 3 |
| 🟦 | 3 | The question: how much data does OPD need? | Connie | 2:00–3:00 | 3 |
| 🟩 | 4 | Key idea: OPD learns from states | Steven | 3:00–4:00 | 2 |
| 🟩 | 5 | The OPD training loop | Steven | 4:00–4:45 | 4 |
| 🟩 | 6 | The equations | Steven | 4:45–5:45 | 3 |
| 🟪 | 7 | Pseudocode for one-shot OPD | Connie | 5:45–6:30 | 3 |
| 🟪 | 8 | One query recovers most of the gain | Connie | 6:30–7:45 | 4 |
| 🟪 | 9 | Variety of states matters | Connie | 7:45–8:45 | 3 |
| 🟨 | 10 | Data-overfed, algorithm-starved | Steven | 8:45–9:45 | 3 |
| 🟨 | 11 | Try it: the playground | Steven | 9:45–11:45 | 6 |
| 🟨 | 12 | What holds up, and what is still open | Steven | 11:45–12:50 | 2 |
| 🟥 | 13 | Question for you | Connie | 12:50–13:35 | 1 |
| 🟥 | 14 | It helps at first, then stalls | Connie | 13:35–14:15 | 2 |
| 🟥 | 15 | Takeaways | Both | 14:15–15:00 | 1 |

## How to record

1. **Sharer (one laptop):** open the deck (https://cvnnix.github.io/genai-one-shot-on-policy-distillation/present.html), press <kbd>N</kbd> to open the script window, and drag that window to a second screen or to the side. In Zoom, share **only the slides window**, then press <kbd>F</kbd> on it for full screen. Pressing → in either window moves both.
2. **The other person:** open the script window on your own laptop (https://cvnnix.github.io/genai-one-shot-on-policy-distillation/present.html?notes) and press → when the shared slides move. It only shows your lines; it doesn’t control the shared slides.
3. Both cameras on. Record in the five colour-coded chunks below: press **Record**, wait 2 seconds, speak, wait 2 seconds, **Stop**. If someone stumbles, go back with ← to the start of that chunk and redo only that chunk.
4. Afterwards, put the five recordings in order in iMovie, trim the silent starts and ends, and check that the total is under 15:00.

> [!NOTE]
> 🟦 **Chunk 1 · 0:00–3:00 · slides 1–3 · Connie**

> [!TIP]
> 🟩 **Chunk 2 · 3:00–5:45 · slides 4–6 · Steven**

> [!IMPORTANT]
> 🟪 **Chunk 3 · 5:45–8:45 · slides 7–9 · Connie**

> [!WARNING]
> 🟨 **Chunk 4 · 8:45–12:50 · slides 10–12 · Steven**

> [!CAUTION]
> 🟥 **Chunk 5 · 12:50–15:00 · slides 13–15 · Connie, then Steven’s last line**

## 1. Problem and contribution

### Slide 1 · One training example is enough · Connie · 0:00–0:45

> [!NOTE]
> ⏺️ **Start recording Chunk 1**  
> 🟦 **Chunk 1** · deck slide 1 · no clicks on this slide

Hi everyone, I’m Connie, and this is Steven. Today we’re presenting a paper from September 2026: “Rethinking On-Policy Distillation of Large Language Models II: One Training Example.” When labs train a small model to learn from a bigger one, they usually use thousands of prompts. This paper asks what happens if you use just one. The answer is surprising: one prompt gets you most of the way, and sixteen well-chosen prompts get you all the way. We’ll explain why, show you a demo, and end with a question for you. **▶ press → (next slide)**

### Slide 2 · Three ways to train a model after pretraining · Connie · 0:45–2:00

> [!NOTE]
> 🟦 **Chunk 1** · deck slide 2 · 3 × ▶ press →

To see why that matters, let’s look at how models are trained after pretraining. There are three main options. **▶ press → (SFT card)** With supervised fine-tuning, the model copies text written by a teacher or a person. It gets feedback on every token, but on text it would never write itself. **▶ press → (RL card)** With reinforcement learning, the model writes its own answers, but it only hears “right” or “wrong,” once per answer. **▶ press → (OPD card)** On-policy distillation, or OPD *(O-P-D)*, takes the best of both. The student writes its own answer, and a stronger teacher model scores every token. That’s why OPD is now part of how models like Qwen3 *(Chwen three)* and DeepSeek-V4 *(Deep Seek V four)* are trained. **▶ press → (next slide)**

### Slide 3 · The question: how much data does OPD need? · Connie · 2:00–3:00

> [!NOTE]
> 🟦 **Chunk 1** · deck slide 3 · 3 × ▶ press →

So what was missing? Earlier OPD *(O-P-D)* papers focused on the algorithm: which loss to use, and when it breaks. Nobody had asked how much data it needs. But there was a hint. A reinforcement learning paper had shown that one training example can keep a model improving for a long time. So these authors ran the same test on OPD, and found three things. **▶ press → (72%)** One math question gets 72 percent of the improvement from all seventeen thousand. **▶ press → (16)** Sixteen varied questions match the full dataset, even with three teachers at once. **▶ press → (phrase)** And they sum it up in one phrase: OPD is “data-overfed but algorithm-starved.” Steven will explain what that means. **▶ press → (next slide)**

> [!NOTE]
> ⏹️ **Stop recording Chunk 1**

## 2. How it works

### Slide 4 · Key idea: OPD learns from states · Steven · 3:00–4:00

> [!TIP]
> ⏺️ **Start recording Chunk 2**  
> 🟩 **Chunk 2** · deck slide 4 · 2 × ▶ press →

Thanks, Connie. To follow this paper, you need one word: state. A state is the question plus everything the student has written so far. It’s exactly what the model sees right before it picks the next token. **▶ press → (tokens + causal mask)** This is where the transformer comes in. Because of the causal mask, one forward pass gives a next-token prediction at every position, so the teacher can score every state at once. Each of those predictions is just the logits through a softmax, the same next-token distribution we built in class. **▶ press → (states)** Now let’s count: one question, 64 answers per step, thousands of tokens per answer. That’s tens of thousands of states every step. So one training example is a lot more signal than it sounds. **▶ press → (next slide)**

### Slide 5 · The OPD training loop · Steven · 4:00–4:45

> [!TIP]
> 🟩 **Chunk 2** · deck slide 5 · 4 × ▶ press →

Here’s one round of training. We start with our single question. **▶ press → (student writes)** The student writes 64 answers of its own. **▶ press → (teacher scores)** The teacher scores every token, and the gap between teacher and student becomes the training signal. **▶ press → (update)** The student takes one update step, and then it all repeats. **▶ press → (repeat)** The key detail is that the student writes fresh answers every time. Because it keeps changing, it keeps reaching new states, even with the same question. The paper runs this for 300 to 1,000 steps. **▶ press → (next slide)**

### Slide 6 · The equations · Steven · 4:45–5:45

> [!TIP]
> 🟩 **Chunk 2** · deck slide 6 · 3 × ▶ press →

Here are the equations behind that loop. **▶ press → (Eq. 1)** Equation 1 is the goal: make the student match the teacher, measured on the states the student actually visits. That’s a reverse KL *(reverse K-L)* divergence. **▶ press → (Eq. 2 + bars)** In practice they use Equation 2. For each token the student wrote, take the teacher’s log-probability *(log probability)* minus the student’s. If the teacher liked that token more, the number is positive and the student moves toward it. So the signal is dense, because every token gets one, and it doesn’t care whether the final answer was right. **▶ press → (Eq. 3)** Equation 3 is a less noisy version using the student’s top 16 tokens *(top sixteen tokens)*, the same top-k idea as top-k sampling from our lecture. Connie, want to show how you’d code it? **▶ press → (next slide)**

> [!TIP]
> ⏹️ **Stop recording Chunk 2**

### Slide 7 · Pseudocode for one-shot OPD · Connie · 5:45–6:30

> [!IMPORTANT]
> ⏺️ **Start recording Chunk 3**  
> 🟪 **Chunk 3** · deck slide 7 · 3 × ▶ press →

Sure. This pseudocode *(soo-doh-code)* is all you need. **▶ press → (sample lines)** Each step, the student writes 64 answers, and for every token we compute A from Equation 2. **▶ press → (loss lines)** The loss is minus A times the student’s log-probability *(log probability)*, with A held constant. If that looks familiar, it’s a policy-gradient update, like in reinforcement learning, except the teacher gives a reward on every token instead of once at the end. In Dr. Bell’s RLHF *(R-L-H-F)* table, the state is the prefix, the action is the next token, the policy is the student, and the reward is the teacher’s log-probability. **▶ press → (distance line)** We also track the distance, the average size of A, to see how close the two models are. Our repo has a working version that runs on a laptop. **▶ press → (next slide)**

## 3. Results

### Slide 8 · One query recovers most of the gain · Connie · 6:30–7:45

> [!IMPORTANT]
> 🟪 **Chunk 3** · deck slide 8 · 4 × ▶ press →

So, does it work? Pretty convincingly. **▶ press → (bars grow)** In math, one question gets 72 percent of the full-data gain after a thousand steps. **▶ press → (other tasks)** In coding, instruction following and tool use, it closes about two-thirds to three-quarters of the gap to the teacher. It works for Qwen *(Chwen)*, Llama *(Lah-mah)* and OLMo *(Ol-mo)* models. **▶ press → (difficulty)** And here’s the part I found most interesting: the question’s difficulty doesn’t matter. Even a question the student never gets right works, because the feedback is about each token, not the final answer. **▶ press → (surprises)** Two more surprises: an empty prompt or random chat messages work almost as well, and OPD *(O-P-D)* improves more than twice as much as reinforcement learning on the same question. **▶ press → (next slide)**

### Slide 9 · Variety of states matters · Connie · 7:45–8:45

> [!IMPORTANT]
> 🟪 **Chunk 3** · deck slide 9 · 3 × ▶ press →

So why does one question go so far? The authors measure what they call state coverage. They group all the states from full-data training into 200 clusters, then check what share of those clusters a run reaches. **▶ press → (coverage bars)** On the left, one question already reaches about 71 percent, mostly in the first hundred steps. Sixteen diverse questions reach almost 99. **▶ press → (accuracy dots)** On the right, accuracy follows the same pattern. **▶ press → (the control)** The key test is at the bottom: sixteen questions from one topic only reach about 77 percent, and score lower. Same number of questions, less variety, worse result. Steven? **▶ press → (next slide)**

> [!IMPORTANT]
> ⏹️ **Stop recording Chunk 3**

### Slide 10 · Data-overfed, algorithm-starved · Steven · 8:45–9:45

> [!WARNING]
> ⏺️ **Start recording Chunk 4**  
> 🟨 **Chunk 4** · deck slide 10 · 3 × ▶ press →

Now we can unpack that phrase. **▶ press → (grid fills)** “Data-overfed” means one question’s answers already reach most of the states the full dataset does, so the data gives more feedback than the student can use. **▶ press → (curves)** “Algorithm-starved” is about learning speed. Each update closes a smaller and smaller share of the remaining gap, and that slowdown looks the same with one question or seventeen thousand. **▶ press → (~80%)** Between steps 30 and 300, every run closes about 80 percent of its remaining gap. So the bottleneck isn’t data. It’s how fast the student can learn. **▶ press → (next slide)**

## 4. Demo and critique

### Slide 11 · Try it: the playground · Steven · 9:45–11:45

> [!WARNING]
> 🟨 **Chunk 4** · deck slide 11 · 6 × ▶ press →

We wanted you to see this for yourself, so we built a small playground. It has a tiny teacher and student over 24 tokens in 6 topics, and a state is just the last two tokens. Before I run it, take a guess: how much of the full-data gain will one prompt get? (click a guess, e.g. 70%) **▶ press → (click Run, or press →)** One prompt gets about 61 percent of the gain and reaches about 71 percent of the states. **▶ press → (6-prompt lines)** Now compare the two six-prompt settings. Six prompts from six topics basically match full data. Six from the same topic stall around 80 percent: that’s the variety effect again. **▶ press → (dashed line)** The dashed line reuses fixed answers, and its coverage stays flat. **▶ press → (distance chart)** In the distance chart, every line bends the same way, which is the algorithm-starved part. **▶ press → (seed 1 + Run (→ does both))** Let me try a different random world. The exact numbers move, but diverse prompts still match full data and fixed answers still come last. **▶ press → (caveat)** One caveat: these are tiny lookup tables, not transformers, so this shows the idea, not the paper’s experiment. **▶ press → (next slide)**

### Slide 12 · What holds up, and what is still open · Steven · 11:45–12:50

> [!WARNING]
> 🟨 **Chunk 4** · deck slide 12 · 2 × ▶ press →

So how much should we trust this? **▶ press → (holds up)** A lot of it holds up. The result repeats across four kinds of tasks and three model families, and the diversity test is a clean control. **▶ press → (limits)** But there are real limits. Coverage is measured against a full-data run, so you’d need the expensive training first before you could use it to pick data. Every cluster counts the same, however often it’s visited. They only tested small models, up to seven billion parameters, with teachers that are close to their students. It saves data, not compute. And the paper shows that learning slows down, but not why. Connie will wrap up with a question. **▶ press → (next slide)**

> [!WARNING]
> ⏹️ **Stop recording Chunk 4**

## 5. Question, answer and wrap-up

### Slide 13 · Question for you · Connie · 12:50–13:35

> [!CAUTION]
> ⏺️ **Start recording Chunk 5**  
> 🟥 **Chunk 5** · deck slide 13 · 1 × ▶ press →

Now it’s your turn. Normally the student writes fresh answers every step. What if we sampled 64 answers once, at the start, and reused them for every update? Would that do better, the same, or worse? And why? Here’s a hint: think about what OPD *(O-P-D)* actually learns from. **▶ press → (15-second timer)** Pause the video and think it through. (wait for the timer) **▶ press → (next slide)**

### Slide 14 · It helps at first, then stalls · Connie · 13:35–14:15

> [!CAUTION]
> 🟥 **Chunk 5** · deck slide 14 · 2 × ▶ press →

Here’s the answer. Reusing answers helps at first, but it improves for about 200 steps and then stops, while fresh answers keep going. **▶ press → (accuracy dots)** And reusing just one answer is clearly worse: about 61 percent, compared with 67. **▶ press → (states box)** It comes back to states. Fixed answers mean a fixed set of states. As the student learns, it would start writing new text and reaching new states, but it never trains on them. You saw this in the demo, where the fixed-answer line’s coverage stayed flat. **▶ press → (next slide)**

### Slide 15 · Takeaways · Both · 14:15–15:00

> [!CAUTION]
> 🟥 **Chunk 5** · deck slide 15 · 1 × ▶ press →

**Connie:** To sum up: OPD *(O-P-D)* gets more teacher feedback than it can use. What matters is which states your prompts lead to, not how many prompts you have. So with a strong teacher and little data, a few varied prompts may be all you need. **▶ press → (Steven’s line)**

**Steven:** And the big open question is how to make the student learn faster from the feedback it already gets. The code and the playground are in our repo. Thanks for watching!

> [!CAUTION]
> ⏹️ **Stop recording Chunk 5**

## How to say the terms

| Written | Say | Meaning |
| --- | --- | --- |
| OPD | O-P-D | on-policy distillation |
| RL / RLHF | R-L / R-L-H-F | reinforcement learning (from human feedback) |
| SFT | S-F-T | supervised fine-tuning |
| KL | K-L | Kullback–Leibler divergence |
| KV cache | K-V cache | key-value cache |
| logits | loh-jits | raw scores before softmax |
| softmax | soft-max | turns scores into probabilities |
| top-k / top 16 | top K / top sixteen | keep the K most likely tokens |
| pseudocode | soo-doh-code | plain-language code |
| PyTorch | pie-torch | deep learning library |
| Qwen · Llama · OLMo | Chwen · Lah-mah · Ol-mo | model families |
| DeepSeek-V4 | Deep Seek V four | model |
| W_u (if it comes up) | W sub u | the unembedding (output) matrix |
| 1.5B / 7B | one point five billion / seven billion | parameters |
