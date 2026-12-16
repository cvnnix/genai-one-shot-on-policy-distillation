// Toy on-policy distillation (OPD) simulator.
// Teacher and student are small next-token models over 24 tokens.
// A "state" is the context the model sees: the last two tokens (576 states).
// Tokens are split into 6 topics of 4 tokens; both models tend to stay in a topic,
// so a prompt mostly leads to states from its own topic.

function makeRng(seed) {
  let s = seed >>> 0;
  return function () {
    s = (s + 0x6D2B79F5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(rng) {
  const u = Math.max(rng(), 1e-12), v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

const V = 24, TOPICS = 6, NS = V * V, GEN_LEN = 10, BATCH = 64;
const topic = (v) => Math.floor(v / 4);
const ctx = (a, b) => a * V + b;

function softmax(logits, off) {
  const p = new Float64Array(V);
  let m = -Infinity;
  for (let v = 0; v < V; v++) m = Math.max(m, logits[off + v]);
  let z = 0;
  for (let v = 0; v < V; v++) { p[v] = Math.exp(logits[off + v] - m); z += p[v]; }
  for (let v = 0; v < V; v++) p[v] /= z;
  return p;
}

// Build the world: teacher logits, starting student logits, prompts.
function makeWorld(seed = 7, stick = 5.0) {
  const rng = makeRng(seed);
  const T = new Float64Array(NS * V), S0 = new Float64Array(NS * V);
  for (let a = 0; a < V; a++) for (let b = 0; b < V; b++) {
    const c = ctx(a, b);
    for (let v = 0; v < V; v++) {
      const same = topic(v) === topic(b) ? stick : 0;
      T[c * V + v] = 1.5 * gauss(rng) + same;
      S0[c * V + v] = T[c * V + v] + 1.6 * gauss(rng); // student = teacher + error
    }
  }
  // 36 training prompts (6 per topic) and 12 test prompts (2 per topic).
  const train = [], test = [];
  for (let k = 0; k < TOPICS; k++) {
    const toks = [4 * k, 4 * k + 1, 4 * k + 2, 4 * k + 3];
    const pairs = [];
    for (const a of toks) for (const b of toks) pairs.push([a, b]);
    train.push(...pairs.slice(0, 6));
    test.push(...pairs.slice(6, 8));
  }
  const Tp = [];
  for (let c = 0; c < NS; c++) Tp.push(softmax(T, c * V));
  return { T, Tp, S0, train, test };
}

function sample(p, rng) {
  let r = rng(), acc = 0;
  for (let v = 0; v < V; v++) { acc += p[v]; if (r < acc) return v; }
  return V - 1;
}

// One rollout from the student: returns list of [state, token].
function rollout(S, prompt, rng) {
  let a = prompt[0], b = prompt[1];
  const out = [];
  for (let i = 0; i < GEN_LEN; i++) {
    const c = ctx(a, b);
    const y = sample(softmax(S, c * V), rng);
    out.push([c, y]);
    a = b; b = y;
  }
  return out;
}

// Held-out score: average total-variation gap to the teacher on states the
// student visits when answering the test prompts (fixed seed => low noise).
function testGap(world, S) {
  const rng = makeRng(12345);
  let sum = 0, n = 0;
  for (const pr of world.test) for (let r = 0; r < 16; r++) {
    for (const [c] of rollout(S, pr, rng)) {
      const p = softmax(S, c * V), q = world.Tp[c];
      let tv = 0;
      for (let v = 0; v < V; v++) tv += Math.abs(p[v] - q[v]);
      sum += tv / 2; n++;
    }
  }
  return sum / n;
}

// Pick which training prompts a setting uses.
function promptSet(world, name) {
  const t = world.train; // index 6k..6k+5 = topic k
  if (name === "1") return [t[0]];
  if (name === "6-diverse") return [0, 6, 12, 18, 24, 30].map((i) => t[i]); // one per topic
  if (name === "6-same") return t.slice(0, 6); // all from topic 0
  return t; // "all" = full data (36 prompts)
}

// Run OPD. Options: prompts (name), steps, lr, offPolicy, refStates (Set for coverage).
function runOPD(world, opts) {
  const { prompts = "1", steps = 300, lr = 2.0, offPolicy = false, seed = 1, refStates = null, evalEvery = 10 } = opts;
  const rng = makeRng(seed);
  const S = Float64Array.from(world.S0);
  const P = promptSet(world, prompts);
  const seen = new Set();
  const gap0 = testGap(world, S);
  const res = { step: [], gapClosed: [], coverage: [], distance: [], seen };
  let fixed = null;
  if (offPolicy) { // sample 64 rollouts once from the starting student, reuse forever
    fixed = [];
    for (let r = 0; r < BATCH; r++) fixed.push(rollout(S, P[r % P.length], rng));
  }
  for (let t = 0; t <= steps; t++) {
    const batch = offPolicy ? fixed : [];
    if (!offPolicy) for (let r = 0; r < BATCH; r++) batch.push(rollout(S, P[r % P.length], rng));
    // Per-token OPD signal and reverse-KL gradient on each visited state.
    const grad = new Float64Array(NS * V);
    let dist = 0, ntok = 0;
    for (const ro of batch) for (const [c, y] of ro) {
      seen.add(c);
      const p = softmax(S, c * V), q = world.Tp[c];
      dist += Math.abs(Math.log(q[y]) - Math.log(p[y])); // |A_i| from Eq. 2
      let kl = 0;
      for (let v = 0; v < V; v++) kl += p[v] * (Math.log(p[v]) - Math.log(q[v]));
      for (let v = 0; v < V; v++) grad[c * V + v] += p[v] * (Math.log(p[v]) - Math.log(q[v]) - kl);
      ntok++;
    }
    if (t % evalEvery === 0) {
      res.step.push(t);
      res.gapClosed.push(1 - testGap(world, S) / gap0);
      res.distance.push(dist / ntok);
      if (refStates) {
        let hit = 0;
        for (const c of seen) if (refStates.has(c)) hit++;
        res.coverage.push(hit / refStates.size);
      }
    }
    if (t === steps) break;
    const scale = lr / ntok; // token-mean loss
    for (let i = 0; i < grad.length; i++) S[i] -= scale * grad[i];
  }
  return res;
}

if (typeof module !== "undefined") module.exports = { makeWorld, runOPD };
