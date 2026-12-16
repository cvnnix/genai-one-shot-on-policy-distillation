"""
Core step of one-shot on-policy distillation (OPD), written in PyTorch.

Paper: Fu, He, Zuo et al. (2026). "Rethinking On-Policy Distillation of Large
Language Models II: One Training Example." arXiv:2609.04172.

What is here
  1. TinyGPT                - a small decoder-only transformer (stands in for an LLM)
  2. sample_rollouts        - the student writes its own answers   (on-policy)
  3. opd_loss               - per-token teacher signal, Eq. 2 and Eq. 3
  4. distance / absorption  - the paper's alignment metrics, Eq. 6 and Eq. 7
  5. state_coverage         - the paper's coverage metric, Eq. 5
  6. main()                 - one-shot OPD on a single prompt, end to end

Run:  python code/opd_core.py      (CPU, about a minute)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

torch.manual_seed(0)
VOCAB, CTX = 32, 40


# 1. A tiny decoder-only transformer --------------------------------------------
class TinyGPT(nn.Module):
    def __init__(self, d=64, layers=2, heads=4):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d)
        self.pos = nn.Embedding(CTX, d)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True)
        self.body = nn.TransformerEncoder(block, layers)
        self.head = nn.Linear(d, VOCAB)

    def forward(self, x, return_hidden=False):
        L = x.shape[1]
        h = self.tok(x) + self.pos(torch.arange(L))
        causal = nn.Transformer.generate_square_subsequent_mask(L)  # each token sees only its prefix
        h = self.body(h, mask=causal, is_causal=True)
        logits = self.head(h)                                       # next-token logits at every prefix
        return (logits, h) if return_hidden else logits


# 2. On-policy rollouts: the STUDENT writes the answers ---------------------------
@torch.no_grad()
def sample_rollouts(student, prompt, n=64, gen_len=24, temperature=1.0):
    """Repeat ONE prompt n times and let the student continue it.
    Every generated position i gives a state s_i = (prompt, y_<i)."""
    x = prompt.repeat(n, 1)
    for _ in range(gen_len):
        probs = F.softmax(student(x)[:, -1] / temperature, dim=-1)
        x = torch.cat([x, torch.multinomial(probs, 1)], dim=1)
    return x  # shape (n, prompt_len + gen_len)


# 3. The OPD loss ---------------------------------------------------------------
def opd_loss(student, teacher, seqs, prompt_len, top_k=0):
    """
    top_k = 0 : sampled-token form (Eq. 2)
        A_i = log pi_T(y_i | s_i) - log pi_theta(y_i | s_i)
        loss = - mean_i  A_i.detach() * log pi_theta(y_i | s_i)
        This is a policy-gradient estimate of reverse KL(pi_theta || pi_T) (Eq. 1),
        with the teacher's log-prob acting as a per-token reward.
    top_k > 0 : top-k form (Eq. 3)
        Keep the student's k most likely tokens at each state, renormalize, and
        compute KL on that set exactly (lower variance, drops the tail).
    """
    inp, tgt = seqs[:, :-1], seqs[:, 1:]
    s_logp = F.log_softmax(student(inp), dim=-1)
    with torch.no_grad():
        t_logp = F.log_softmax(teacher(inp), dim=-1)
    mask = torch.zeros_like(tgt, dtype=torch.bool)
    mask[:, prompt_len - 1:] = True                 # only score the generated tokens

    if top_k == 0:
        s_y = s_logp.gather(-1, tgt[..., None]).squeeze(-1)
        t_y = t_logp.gather(-1, tgt[..., None]).squeeze(-1)
        adv = (t_y - s_y).detach()                  # Eq. 2
        per_token = -adv * s_y
    else:
        idx = s_logp.topk(top_k, dim=-1).indices
        s_k, t_k = s_logp.gather(-1, idx), t_logp.gather(-1, idx)
        p_tilde = F.softmax(s_k, dim=-1)            # student renormalized on its top-k
        per_token = (p_tilde * (s_k - t_k)).sum(-1) # Eq. 3 (as a loss: minimize)
        adv = -per_token.detach()
    loss = per_token[mask].mean()                   # token-mean, as in the paper
    return loss, adv[mask]


# 4. Alignment metrics -----------------------------------------------------------
def distance(adv):
    """Eq. 6: average size of the per-token teacher-student gap on visited tokens."""
    return adv.abs().mean().item()

def absorption_rate(d_t, d_next):
    """Eq. 7: share of the remaining gap closed by one update."""
    return (d_t - d_next) / d_t


# 5. State coverage --------------------------------------------------------------
@torch.no_grad()
def teacher_signatures(teacher, seqs, positions=8):
    """Teacher's last-layer hidden vector at 8 evenly spaced positions per rollout."""
    _, h = teacher(seqs, return_hidden=True)
    cols = torch.linspace(0, seqs.shape[1] - 1, positions).long()
    return h[:, cols].reshape(-1, h.shape[-1]).numpy()

def fit_reference_clusters(full_data_signatures, K=200):
    """Cluster the states that FULL-DATA OPD visits (the reference space)."""
    return KMeans(n_clusters=K, n_init=3, random_state=0).fit(full_data_signatures)

def state_coverage(kmeans, signatures):
    """Eq. 5: fraction of the K reference clusters that these states land in."""
    return len(set(kmeans.predict(signatures))) / kmeans.n_clusters


# 6. One-shot OPD, end to end ----------------------------------------------------
def main(steps=60, top_k=0):
    teacher, student = TinyGPT(), TinyGPT()
    teacher.eval()
    opt = torch.optim.AdamW(student.parameters(), lr=1e-3)  # paper: 1e-6 on real LLMs
    prompt = torch.tensor([[1, 2, 3]])                        # the ONE training query

    all_seqs, d = [], []
    for t in range(steps):
        seqs = sample_rollouts(student, prompt)              # fresh on-policy states each step
        loss, adv = opd_loss(student, teacher, seqs, prompt_len=prompt.shape[1], top_k=top_k)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        d.append(distance(adv)); all_seqs.append(seqs)
        if t % 10 == 0:
            print(f"step {t:3d}  distance {d[-1]:.3f}")

    print(f"distance left after {steps} steps: {d[-1] / d[0]:.2f} of the start")
    print(f"absorption rate, early: {absorption_rate(d[0], d[10]) / 10:.3f} per step,"
          f" late: {absorption_rate(d[-11], d[-1]) / 10:.3f} per step")

    # Coverage demo: reference = clusters fit on early rollouts, then measure later ones.
    sig = teacher_signatures(teacher, torch.cat(all_seqs))
    km = fit_reference_clusters(sig[: len(sig) // 2], K=50)
    print(f"coverage of later rollouts on the early-rollout clusters: "
          f"{state_coverage(km, sig[len(sig) // 2:]):.2f}")


if __name__ == "__main__":
    main()
