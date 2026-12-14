"""A Transformer baseline on the prim_rules atoms (2026-12-11; fair baselines of the confounding benchmark).

The AtomFormer (`atom_former.py`) reads the step 05 atoms; on the confounding benchmark the rules and the GBM read
the prim_rules atoms, with the perception noise (--pr_bk_noise / --pr_obj_drop) and the do-pair rows applied there.
This model reads exactly the GBM's columns, so all baselines see the same inputs and are evaluated the same way
(val thresholds at the FA/min budgets; `--pr_baseline_model former` puts it in the GBM's place).

Tokens: one per time window of the atoms. An atom name is `<base>@<window>` (no window: "now"); the base (an atom
family with its cut, or a label atom) indexes the token dimension, so token w holds the values of every base in
window w (0 where the base has no atom in w). Each token: Linear(bases -> d) + a learned window embedding; pre-norm
Transformer blocks over the window tokens (the AtomFormer's "time" attention: the frame's own history); mean pool;
logit. Trained with weighted BCE (the GBM's sample weights), AdamW.
"""
import numpy as np
import torch
import torch.nn.functional as F


def window_tokens(names):
    """(window list, base list, per column (window index, base index)) from atom names `<base>@<window>`."""
    wins, bases, pos = {}, {}, []
    for n in names:
        neg = n.startswith("!")
        b, _, w = n.lstrip("!").partition("@")
        b = ("!" if neg else "") + b
        w = w or "now"
        pos.append((wins.setdefault(w, len(wins)), bases.setdefault(b, len(bases))))
    return list(wins), list(bases), np.array(pos, np.int64).reshape(-1, 2)


class _Net(torch.nn.Module):
    def __init__(self, n_win, n_base, d, layers, heads, dropout):
        super().__init__()
        self.emb = torch.nn.Linear(n_base, d)
        self.win = torch.nn.Parameter(torch.zeros(n_win, d))
        torch.nn.init.normal_(self.win, std=0.02)
        self.blocks = torch.nn.TransformerEncoder(
            torch.nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu", batch_first=True,
                                             norm_first=True), layers, enable_nested_tensor=False)
        self.norm = torch.nn.LayerNorm(d)
        self.out = torch.nn.Linear(d, 1)

    def forward(self, tok):                       # (B, W, bases) -> (B,) logits
        h = self.blocks(self.emb(tok) + self.win)
        return self.out(self.norm(h).mean(1)).squeeze(-1)


class PrimFormer:
    """sklearn-like: fit(X, y, sample_weight), predict_proba(X) on the columns given at construction."""

    def __init__(self, names, d=64, layers=2, heads=4, dropout=0.1, epochs=15, batch=1024, lr=1e-3, wd=1e-2,
                 threads=8, seed=0):
        self.wins, self.bases, self.pos = window_tokens(names)
        self.kw = dict(d=d, layers=layers, heads=heads, dropout=dropout)
        self.epochs, self.batch, self.lr, self.wd, self.threads, self.seed = epochs, batch, lr, wd, threads, seed
        self.net = None
        self.flat = torch.as_tensor(self.pos[:, 0] * len(self.bases) + self.pos[:, 1])
        # (2026-12-14) a GPU when the container has one (run_roadpp_docker.sh --gpu N): g100 on the CPU ran > 14 h
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _tokens(self, X):
        X = torch.as_tensor(np.asarray(X, np.float32))
        tok = torch.zeros(len(X), len(self.wins) * len(self.bases))
        tok[:, self.flat] = X
        return tok.view(len(X), len(self.wins), len(self.bases)).to(self.dev)

    def fit(self, X, y, sample_weight=None):
        torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.net = _Net(len(self.wins), len(self.bases), **self.kw).to(self.dev)
        print(f"[Prim] former on {self.dev}", flush=True)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        y = np.asarray(y, np.float32)
        sw = np.ones(len(y), np.float32) if sample_weight is None else np.asarray(sample_weight, np.float32)
        sw = sw / sw.mean()
        steps = self.epochs * int(np.ceil(len(y) / self.batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=max(steps, 1))
        self.net.train()
        for ep in range(self.epochs):
            perm, tot = rng.permutation(len(y)), 0.0
            for i in range(0, len(y), self.batch):
                b = perm[i:i + self.batch]
                logit = self.net(self._tokens(X[b]))
                loss = (F.binary_cross_entropy_with_logits(logit, torch.as_tensor(y[b], device=self.dev),
                                                           reduction="none")
                        * torch.as_tensor(sw[b], device=self.dev)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(b)
            print(f"[Prim] former epoch {ep + 1}/{self.epochs}: loss {tot / len(y):.4f}", flush=True)
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        torch.set_num_threads(self.threads)
        # (2026-12-14) 1024 rows per batch (was 4096): g60 fban eps 0.1 ran out of GPU memory with 6 runs on one GPU
        p = np.concatenate([torch.sigmoid(self.net(self._tokens(X[i:i + 1024]))).cpu().numpy()
                            for i in range(0, len(X), 1024)]) if len(X) else np.zeros(0, np.float32)
        return np.stack([1 - p, p], 1)
