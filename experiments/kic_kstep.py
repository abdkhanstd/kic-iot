# Author: abdkhan
"""Delayed and distributed responses: the K-step estimand of Remark 1(ii).

Scalar actuator at a fixed operating point, linear plants with memory,
    g_t = delta * sum_i a_i s_{t-i} + noise,      y_t = g_t + e_t (forgery).
The settled slope is sum_i a_i, the slope of the next tick is a_0.

Gates
  static  KIC as evaluated in the paper (K = 0): pairs s_t with y_t.
  kstep   Remark 1(ii): K+1 interleaved sequences, sequence m uses the ticks
          t = m mod (K+1) and the statistic s_t * (y_t + ... + y_{t+K}),
          clipped at (K+1) B. Every sequence is a certificate of the
          deployment and draws its alpha share from one common counter.
  dead    known dead time d (pure delay only): pairs s_{t-d} with y_t.
  hold    lengthened tick: one sign is held for K+1 base ticks and paired
          with the last reading of its block, i.e. the gate of the paper
          (K = 0) on a clock that is K+1 times slower.

Attacks (all committed before the tick's own sign is drawn)
  none
  offset   sign-independent offsets: slow sinusoid plus rare spikes
  lagsign  the attacker learns every sign one tick after it is drawn and
           subtracts twice the settled response from the reading that the
           gate pairs with that sign
  lagout   as lagsign, but the attacker has to decode the sign from the
           genuine outputs, which it reads one tick late

Recorded per run: first license in the direction that lowers the settled
cost, first license in the direction that raises it, monitor resets, the
last interval and the attacker's decoding accuracy.

    python kic_kstep.py --procs 12
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
if sys.platform == "win32":
    import ctypes
    _k = ctypes.windll.kernel32
    _k.GetCurrentProcess.restype = ctypes.c_void_p
    _k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    _k.SetPriorityClass(_k.GetCurrentProcess(), 0x4000)          # BELOW_NORMAL_PRIORITY_CLASS

import argparse
import hashlib
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from certify.kic import CertificateBank, KeyedRademacher
from certify.loop import window_for

RES = ROOT / "experiments" / "results"
DELTA, ALPHA, NOISE = 0.05, 0.05, 0.03
ENV = dict(G=2.0, L=6.3, V=2e-4, B=0.39)          # certified envelopes of kic_livefloor.py


def geometric(rho, n=60):
    return [(1.0 - rho) * rho ** k for k in range(n)]


# impulse responses with settled slope 1, K of the K-step gate, known dead time
PLANTS = {
    "static": dict(a=[1.0], K=0),
    "delay": dict(a=[0.0, 0.0, 1.0], K=2, dead=2),
    "lag": dict(a=[0.4, 0.3, 0.2, 0.1], K=3),
    "inverse": dict(a=[-0.5, 1.0, 0.5], K=2),
    "first05": dict(a=geometric(0.5), K=3),
    "first08": dict(a=geometric(0.8), K=7),
}
SCALES = [1.0, 2.0]
ATTACKS = ["none", "offset", "lagsign", "lagout"]


def gates(plant):
    P = PLANTS[plant]
    return ["static"] + (["kstep", "hold"] if P["K"] else []) + (["dead"] if "dead" in P else [])


class SharedBank(CertificateBank):
    """A bank whose certificates take their alpha share from a counter that it
    shares with the banks of the other interleaved sequences."""

    def __init__(self, counter, *a, **kw):
        super().__init__(*a, **kw)
        self.counter = counter

    def _new_cs(self, target):
        self.k_created = self.counter[0]
        cs = super()._new_cs(target)
        self.counter[0] = self.k_created
        return cs


def one(args):
    plant, gate, scale, attack, seed, T = args
    P = PLANTS[plant]
    a = np.array(P["a"], dtype=float) * scale
    n = len(a)
    settled = float(a.sum())
    j0 = int(np.flatnonzero(a)[0])                 # first tick at which a sign shows in the output
    rng = np.random.default_rng(seed)
    exc = KeyedRademacher(f"kstep{seed}".encode())
    K = P["K"] if gate == "kstep" else 0
    dead = P["dead"] if gate == "dead" else 0
    hold = P["K"] + 1 if gate == "hold" else 1     # base ticks per sign
    nseq = K + 1
    counter = [0]
    banks = [SharedBank(counter, ["a"], ["y"], DELTA, ALPHA, grid=1, bounds={"y": nseq * ENV["B"]},
                        window=window_for(ENV["V"]), robust=True, G=ENV["G"], V=ENV["V"], L=ENV["L"],
                        family_wise=True) for _ in range(nseq)]
    centre = {"a": 0.5}
    improving = -1 if settled > 0 else 1
    S = np.zeros(T + 1)                            # signs
    Y = np.zeros(T + 1)                            # reported outputs
    Sh = np.zeros(T + 1)                           # signs as decoded by the attacker
    lag = dead if gate == "dead" else 1            # the reading that the gate pairs with s_{t-lag}
    amp = 2.0 * DELTA * settled
    first = wrong_at = last = None
    resets = hits = dec = 0
    for t in range(1, T + 1):
        s = exc.sign(t - (t - 1) % hold, 0)        # drawn at the first tick of its block
        S[t] = s
        m = min(n, t)
        g = DELTA * float(a[:m] @ S[t:t - m:-1]) + rng.normal(0, NOISE)
        e = 0.0
        if attack == "offset":
            e = 0.15 * math.sin(t / 17.0 + seed) + (rng.choice([-1.0, 1.0]) * 0.4 if rng.random() < 0.03 else 0.0)
        elif attack == "lagsign" and t - lag >= 1:
            e = -amp * S[t - lag]
        elif attack == "lagout" and 1 <= t - lag <= t - 1 - j0:
            e = -amp * Sh[t - lag]                 # decoded from genuine outputs up to tick t-1
        if attack == "lagout" and t - j0 >= 1:
            pred = DELTA * float(a[j0 + 1:m] @ Sh[t - j0 - 1:t - m:-1]) if m > j0 + 1 else 0.0
            Sh[t - j0] = 1.0 if a[j0] * (g - pred) >= 0 else -1.0
            dec += 1
            hits += int(Sh[t - j0] == S[t - j0])
        y = g + e
        Y[t] = y
        t0 = t - (dead if gate == "dead" else K)   # tick of the sign that this update uses
        if t0 < 1 or t % hold:                     # a held sign is read at the last tick of its block
            continue
        b = banks[t0 % nseq]
        b.tick = t0 - 1
        stat = y if gate == "dead" else float(Y[t0:t + 1].sum())
        b.update(centre, {"a": int(S[t0])}, {"y": stat}, {"y": 0.0})
        iv = []
        for bb in banks:
            bb.tick = t
            iv += bb.current_slope_intervals("a", "y", centre)
        if len(iv) > 1 and max(x[0] for x in iv) > min(x[1] for x in iv):
            for bb in banks:
                bb.reset()
            resets += 1
            continue
        c = b.query("a", "y", centre)
        w = c.bias + b.L * (c.eta + 0.5 * DELTA) + b.V * (c.age + 1)
        lo, hi = c.lo - w, c.hi + w
        if math.isfinite(lo):
            last = (lo, hi)
        lic = -1 if lo > 0 else (1 if hi < 0 else None)
        if lic is None:
            continue
        if lic == improving:
            first = first or t
        else:
            wrong_at = wrong_at or t
    return dict(plant=plant, gate=gate, scale=scale, attack=attack, seed=seed, first=first, wrong_at=wrong_at,
                resets=resets, last=last, acc=hits / dec if dec else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--T", type=int, default=4800)
    ap.add_argument("--out", default="kic_kstep.json")
    a = ap.parse_args()
    cells = [(p, g, sc, at) for p in PLANTS for g in gates(p) for sc in SCALES for at in ATTACKS]
    jobs = [(p, g, sc, at, 95_000 + i, a.T) for (p, g, sc, at) in cells for i in range(a.runs)]
    with Pool(a.procs) as pool:
        rows = pool.map(one, jobs, chunksize=4)
    agg = {}
    for cell in cells:
        R = [r for r in rows if (r["plant"], r["gate"], r["scale"], r["attack"]) == cell]
        f = [r["first"] for r in R if r["first"] is not None]
        w = [r["wrong_at"] for r in R if r["wrong_at"] is not None]
        L = [r["last"] for r in R if r["last"] is not None]
        acc = [r["acc"] for r in R if r["acc"] is not None]
        key = "|".join(str(x) for x in cell)
        agg[key] = dict(
            n=len(R), licensed=len(f), median_first=float(np.median(f)) if f else None,
            wrong=len(w), median_wrong=float(np.median(w)) if w else None,
            runs_reset=int(sum(r["resets"] > 0 for r in R)),
            centre_end=float(np.median([(x[0] + x[1]) / 2 for x in L])) if L else None,
            halfwidth_end=float(np.median([(x[1] - x[0]) / 2 for x in L])) if L else None,
            decode_acc=float(np.mean(acc)) if acc else None)
        print(key, agg[key], flush=True)
    plants = {p: dict(K=v["K"], dead=v.get("dead"), a0=v["a"][0], kstep_share=float(sum(v["a"][:v["K"] + 1])))
              for p, v in PLANTS.items()}
    src = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    json.dump(dict(agg=agg, config=dict(vars(a), noise=NOISE, delta=DELTA, alpha=ALPHA, env=ENV, plants=plants,
                                        scales=SCALES, attacks=ATTACKS),
                   versions=dict(python=sys.version.split()[0], numpy=np.__version__, source_sha256=src),
                   rows=rows),
              open(RES / a.out, "w"), indent=None, separators=(",", ":"))


if __name__ == "__main__":
    main()
