"""Compare SpikeBill's network term with the cycle-level network simulator BookSim2 (the white paper's BookSim2 check).

    python examples/booksim_compare.py --booksim /path/to/booksim2/src/booksim [OUT_DIR] [--quick] [--workers 8]

BookSim2 (Jiang et al., ISPASS 2013; https://github.com/booksim/booksim2) is not a dependency of SpikeBill; build it
yourself and pass the binary with --booksim or the BOOKSIM environment variable. Steps:
(1) zero-load calibration: BookSim latency mode at injection 0.002 on several patterns and mesh sizes; fit packet
    latency = a + b x hops by least squares;
(2) loaded runs: BookSim batch mode for every (mesh size k, traffic pattern, packets per node, buffer depth, seed,
    virtual channels);
(3) the network term on the same grid: max(injection, busiest link) + a + b x longest route, from expected XY link
    loads;
(4) the packet-level simulator (spikebill.packetsim, infinite buffers) on sampled packets of the same patterns.
Prints, per (virtual channels, buffer depth), the fraction of configurations within 20% of BookSim2 (patterns
uniform, bitcomp, transpose, neighbor; "hot1", every packet to one node, is a diagnostic of the ejection port, which
the network term does not model). The white paper reports 30 / 36 within 20% with two virtual channels and 64-flit
buffers, 15 / 36 with one virtual channel. Full grid: k = 8, 16, 32, a few minutes with 32 workers; --quick: k = 8.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from spikebill import packetsim

KS, PATTERNS, BATCHES, BUFS, SEEDS = (8, 16, 32), ("uniform", "bitcomp", "transpose", "neighbor", "hot1"), \
    (4, 16, 64), (64, 16, 4), (1, 2, 3)
SCORED = ("uniform", "bitcomp", "transpose", "neighbor")
VCS = (2, 1)
BASE = dict(topology="mesh", n=2, routing_function="dim_order", num_vcs=1, wait_for_tail_credit=0,
            vc_allocator="separable_input_first", sw_allocator="separable_input_first", alloc_iters=1, credit_delay=1,
            routing_delay=0, vc_alloc_delay=1, sw_alloc_delay=1, st_final_delay=1, input_speedup=1, output_speedup=1,
            internal_speedup=1.0, packet_size=1, xr=1)


def hot_node(k):
    return k // 2 + k * (k // 2)


def traffic_str(pattern, k):
    return "hotspot({%d})" % hot_node(k) if pattern == "hot1" else pattern


def booksim(binary, out, cfg, tag):
    path = os.path.join(out, "cfg", tag + ".cfg")
    with open(path, "w") as f:
        for key, v in cfg.items():
            f.write(f"{key} = {v};\n")
    r = subprocess.run([binary, path], capture_output=True, text=True, timeout=3600)
    with open(os.path.join(out, "log", tag + ".log"), "w") as f:
        f.write(r.stdout[-4000:])
    if r.returncode not in (0, 255) or "Total run time" not in r.stdout:   # BookSim2's main returns -1 on success
        raise RuntimeError(f"{tag}: booksim failed ({r.returncode}): {r.stderr[-500:]}")
    return r.stdout


def _num(pat, text):
    m = re.findall(pat + r"\s*=\s*([-\d.eE+]+)", text)
    return float(m[-1]) if m else None


def zero_load(args):
    binary, out, k, pattern, seed = args
    cfg = dict(BASE, k=k, traffic=traffic_str(pattern, k), sim_type="latency", injection_rate=0.002, vc_buf_size=64,
               seed=seed, sample_period=10000, warmup_periods=1, max_samples=3)
    text = booksim(binary, out, cfg, f"zl_k{k}_{pattern}_s{seed}")
    return dict(k=k, pattern=pattern, seed=seed, latency=_num("Packet latency average", text),
                hops=_num("Hops average", text))


def batch_run(args):
    binary, out, k, pattern, batch, buf, seed, vcs = args
    cfg = dict(BASE, k=k, traffic=traffic_str(pattern, k), sim_type="batch", batch_size=batch, batch_count=1,
               max_outstanding_requests=0, injection_rate=1.0, vc_buf_size=buf, seed=seed, num_vcs=vcs)
    text = booksim(binary, out, cfg, f"b_k{k}_{pattern}_n{batch}_B{buf}_v{vcs}_s{seed}")
    return dict(k=k, pattern=pattern, batch=batch, buf=buf, seed=seed, vcs=vcs,
                duration=_num("Overall min batch duration", text), hops=_num("Hops average", text))


def dest_probs(pattern, k):
    """P[s, d]: probability that a packet of source s goes to d (BookSim's definitions; node = x + k y)."""
    N = k * k
    P = np.zeros((N, N))
    s = np.arange(N)
    x, y = s % k, s // k
    if pattern == "uniform":
        P[:] = 1.0 / N                               # BookSim's uniform includes the source itself
    elif pattern == "bitcomp":
        P[s, ~s & (N - 1)] = 1
    elif pattern == "transpose":
        P[s, y + k * x] = 1
    elif pattern == "neighbor":
        P[s, (x + 1) % k + k * ((y + 1) % k)] = 1
    elif pattern == "hot1":
        P[:, hot_node(k)] = 1
    else:
        raise ValueError(f"unknown pattern {pattern!r}")
    return P


def model(pattern, k, batch, a, b):
    """The network term: max(injection, busiest link) + a + b * longest route; links loaded by expected XY traffic."""
    P = dest_probs(pattern, k) * batch
    N = k * k
    east, west = np.zeros((k, k)), np.zeros((k, k))     # [y, x]: link x -> x+1 (east) / x+1 -> x (west) in row y
    north, south = np.zeros((k, k)), np.zeros((k, k))   # [x, y]: link y -> y+1 / y+1 -> y in column x
    hmax = 0
    for s_ in range(N):
        sx, sy = s_ % k, s_ // k
        d = np.flatnonzero(P[s_]); p = P[s_, d]
        dx, dy = d % k, d // k
        for xi, pi in zip(dx, p):                       # X first, in row sy
            if xi > sx:
                east[sy, sx:xi] += pi
            elif xi < sx:
                west[sy, xi:sx] += pi
        for xi, yi, pi in zip(dx, dy, p):               # then Y, in column dx
            if yi > sy:
                north[xi, sy:yi] += pi
            elif yi < sy:
                south[xi, yi:sy] += pi
        if len(d):
            hmax = max(hmax, int(np.max(np.abs(dx - sx) + np.abs(dy - sy))))
    link = max(east.max(), west.max(), north.max(), south.max())
    inject = float(batch)
    return dict(t=max(inject, link) + a + b * hmax, link=float(link), inject=inject, hmax=hmax,
                eject=float(P.sum(0).max()))


def packet_run(args):
    pattern, k, batch, seed, a, b = args
    rng = np.random.default_rng(seed)
    P = dest_probs(pattern, k)
    net = packetsim.Net(k, k, k, k, 1.0, 1.0, t_hop=b - 1.0)
    pk = []
    for s_ in range(k * k):
        dst = rng.choice(k * k, size=batch, p=P[s_])
        for i, d in enumerate(dst):
            pk.append((s_, float(i), (s_ % k, s_ // k), [(int(d) % k, int(d) // k)]))
    t, _ = packetsim.simulate(net, pk, b - 1.0)
    return dict(pattern=pattern, k=k, batch=batch, seed=seed, t=float(t) + a)


def summarize(rows):
    summ = {}
    for v in VCS:
        for B in BUFS:
            r = [x for x in rows if x["buf"] == B and x["vcs"] == v and x["pattern"] in SCORED]
            if not r:
                continue
            summ[f"vcs{v}_buf{B}"] = dict(
                n=len(r), within20_model=float(np.mean([abs(x["err_model"]) <= 0.2 for x in r])),
                within20_packetsim=float(np.mean([abs(x["err_packetsim"]) <= 0.2 for x in r])),
                median_err_model=float(np.median([x["err_model"] for x in r])),
                worst_model=max((x["err_model"] for x in r), key=abs))
    return summ


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", nargs="?", default="booksim_out")
    ap.add_argument("--booksim", default=os.environ.get("BOOKSIM"), help="BookSim2 binary (or env BOOKSIM)")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--quick", action="store_true", help="k = 8 only")
    args = ap.parse_args()
    if not args.booksim or not os.path.exists(args.booksim):
        sys.exit("BookSim2 binary not found: pass --booksim /path/to/booksim2/src/booksim or set BOOKSIM")
    ks = (8,) if args.quick else KS
    for d in ("cfg", "log"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    bk = (args.booksim, args.out)
    with ProcessPoolExecutor(args.workers) as ex:
        zl = list(ex.map(zero_load, [bk + (k, p, 1) for k in ks for p in SCORED]))
        H = np.array([[1.0, r["hops"]] for r in zl]); L = np.array([r["latency"] for r in zl])
        (a, b), *_ = np.linalg.lstsq(H, L, rcond=None)
        print(f"zero-load fit: latency = {a:.3f} + {b:.3f} hops", flush=True)
        grid = [(k, p, n, B, s, v) for v in VCS for k in ks for p in PATTERNS for n in BATCHES for B in BUFS
                for s in SEEDS]
        bs = list(ex.map(batch_run, [bk + g for g in grid]))
        ps = list(ex.map(packet_run, [(p, k, n, s, a, b) for k in ks for p in PATTERNS for n in BATCHES
                                      for s in SEEDS]))
    rows = []
    for v in VCS:
        for k in ks:
            for p in PATTERNS:
                for n in BATCHES:
                    m = model(p, k, n, a, b)
                    pkt = float(np.mean([r["t"] for r in ps if (r["pattern"], r["k"], r["batch"]) == (p, k, n)]))
                    for B in BUFS:
                        d = [r["duration"] for r in bs
                             if (r["k"], r["pattern"], r["batch"], r["buf"], r["vcs"]) == (k, p, n, B, v)]
                        ref = float(np.mean(d))
                        rows.append(dict(vcs=v, k=k, pattern=p, batch=n, buf=B, booksim=ref, model=m["t"],
                                         packetsim=pkt, err_model=m["t"] / ref - 1, err_packetsim=pkt / ref - 1))
    summ = summarize(rows)
    with open(os.path.join(args.out, "booksim_compare.json"), "w") as f:
        json.dump(dict(fit=dict(a=a, b=b), rows=rows, summary=summ), f, indent=1)
    for key, v in summ.items():
        print(f"{key}: {v['n']} configurations, {v['within20_model']:.0%} within 20% "
              f"(median error {v['median_err_model']:+.1%}; packet-level {v['within20_packetsim']:.0%})")


if __name__ == "__main__":
    main()
