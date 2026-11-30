"""Selective softmax (each class competes only with classes it does not co-occur with) in PIAA's PAA.
Compatibility graph from (a) train LABELS (oracle/ablation) or (b) label-free pseudo-labels on train."""
import sys, torch, torch.nn.functional as F
from explore.calib import load
from piaa_ext import aggregate as agg
from piaa_ext.metrics import ap_per_class

def sel_softmax(x, T, M):
    """M[k,c]=1 if k competes with c (incompatible). s_c = e_c / (e_c + sum_k M[k,c] e_k)."""
    e = torch.exp(T * (x - x.amax(1, keepdim=True)))
    return e / (e + e @ M)

def graph(Y, tau):
    """Y [N,C] binary (pseudo)labels -> M incompatible if lift <= tau (and k != c)."""
    Y = Y.float(); N = Y.shape[0]
    p = Y.mean(0).clamp_min(1e-6); pj = (Y.T @ Y) / N
    lift = pj / (p[:, None] * p[None, :])
    M = (lift <= tau).float(); M.fill_diagonal_(0)
    return M

def pseudo(S, c, m):
    s = 0.9 * F.softmax(S["pmax"] * 200, 1) + 0.1 * F.softmax(c * 80, 1)
    Y = torch.zeros_like(s); Y.scatter_(1, s.topk(m, 1).indices, 1); return Y

ev = lambda x, y: float(ap_per_class(x, y).nanmean())

if __name__ == '__main__':
  for ds in sys.argv[1:]:
      Str, ctr, ytr = load(ds, "train"); Ste, cte, yte = load(ds, "test")
      t = agg.UPSTREAM_TEST_TEMPS[ds]; C = yte.shape[1]
      full = torch.ones(C, C, device="cuda") - torch.eye(C, device="cuda")
      def fuse(S, c, Mp, Mc, Tp=200, Tc=80, a=0.9):
          return a * sel_softmax(S["pmax"], Tp, Mp) + (1 - a) * sel_softmax(c, Tc, Mc)
      print(f"\n{ds}: tuned U={ev(0.9*F.softmax(Ste['pmax']*t['patch'],1)+0.1*F.softmax(cte*t['cls'],1), yte):.2f}"
            f"  single U1={ev(fuse(Ste,cte,full,full), yte):.2f}  (check sel_softmax(full)==softmax? "
            f"{ev(0.9*F.softmax(Ste['pmax']*200,1)+0.1*F.softmax(cte*80,1), yte):.2f})")
      srcs = {"LABELS(oracle)": ytr}
      for m in (1, 2, 3):
          srcs[f"pseudo top{m}"] = pseudo(Str, ctr, m)
      for name, Y in srcs.items():
          for tau in (0.5, 1.0, 2.0):
              M = graph(Y, tau)
              r = [ev(fuse(S_, c_, M, M), y_) for S_, c_, y_ in ((Str, ctr, ytr), (Ste, cte, yte))]
              rc = ev(fuse(Ste, cte, full, M), yte)  # selective only on CLS branch
              print(f"  {name:15s} lift<={tau:3.1f} incompat={float(M.mean()):.2f}  both: train={r[0]:6.2f} test={r[1]:6.2f}   cls-only-selective test={rc:6.2f}")
