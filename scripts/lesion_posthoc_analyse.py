"""Step 2 of the post-hoc lesion study: score every method on the cached CT-Mamba outputs.

Reads results/lesion_posthoc/cache/*.npz (scripts/lesion_posthoc_cache.py) and writes
results/lesion_posthoc/{metrics_<split>.csv, confirmatory.md}. See
docs/success_criteria_lesion_posthoc.md for the rules (fixed before the test split was scored).

Usage:  python scripts/lesion_posthoc_analyse.py tune      # exploratory, choose settings
        python scripts/lesion_posthoc_analyse.py test --m1-tau X --sos-rho R   # confirmatory
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ldct.lesion import data as D, methods as M, observers as O   # noqa: E402

ROOT = "results/lesion_posthoc"
BLEND_T = np.round(np.arange(0, 1.0001, 0.05), 2)
TAUS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
PRIMARY = [(2, -20), (3, -20), (4, -20)]
GATE_K = (0.5, 1.0, 1.5, 2.0)
GATE_LAMS = (0.0, 0.01, 0.02, 0.05)
WIN = (-160.0, 240.0)


def load(split):
    fs = sorted(glob.glob(f"{ROOT}/cache/{split}_*.npz"))
    zs = [np.load(f) for f in fs]
    conds = [tuple(int(v) for v in c) for c in zs[0]["conds"]]
    full = np.stack([z["full"] for z in zs]).astype(np.float64)
    quarter = np.stack([z["quarter"] for z in zs]).astype(np.float64)
    out = np.stack([z["out"] for z in zs]).astype(np.float64)           # (n, 1+18, 64, 64)
    sos = np.stack([z["sos"] for z in zs]).astype(np.float64)           # (n, R*4, 64, 64)
    prim_idx = list(zs[0]["prim_idx"]); rhos = list(zs[0]["rhos"])
    slices = np.array([int(os.path.basename(f).split("_")[1]) for f in fs])
    return dict(full=full, quarter=quarter, out=out, sos=sos, conds=conds, prim_idx=prim_idx,
                rhos=rhos, slices=slices, n=len(fs))


def inputs(S, ci):
    """noisy input for condition index ci (0 = lesion absent)."""
    if ci == 0:
        return S["quarter"]
    s, c = S["conds"][ci - 1]
    return S["quarter"] + D.lesion(s, c)[None]


def psnr(x, ref):
    x = np.clip(x, *WIN); ref = np.clip(ref, *WIN)
    mse = ((x - ref) ** 2).mean((1, 2))
    return 10 * np.log10((WIN[1] - WIN[0]) ** 2 / mse)


def noise_std(xB, full):
    return float((xB - full)[:, 8:-8, 8:-8].std())


def score(A, B, full, d_mm, c_hu, folds):
    m = D.disc_mask(d_mm)
    kept = float(((A - B)[:, m].mean(1) / c_hu).mean())
    a = O.channel_width(d_mm)
    _, _, d_cho, auc_cho = O.cho(A, B, a, fold_idx=folds)
    _, _, d_npw, _ = O.npw(A, B, fold_idx=folds)
    return dict(kept=kept, d_cho=d_cho, auc_cho=auc_cho, d_npw=d_npw)


def method_outputs(S, stats):
    """Yield (method, knob, fn(ci) -> output images) for every setting."""
    for t in BLEND_T:
        yield "blend", float(t), (lambda ci, t=t: M.blend(inputs(S, ci), S["out"][:, ci], t))
    for tau in TAUS:
        yield "mf_gate", tau, (lambda ci, tau=tau: M.mf_gate(inputs(S, ci), S["out"][:, ci], tau, stats))
    R = len(S["rhos"])
    for ri, rho in enumerate(S["rhos"]):
        def f(ci, ri=ri, rho=rho):
            if ci not in S["prim_idx"]:
                return None
            j = S["prim_idx"].index(ci)
            return S["sos"][:, ri * len(S["prim_idx"]) + j] - rho * S["out"][:, ci]
        yield "sos", float(rho), f
    for lam in GATE_LAMS:
        corr = gate_corrections(S, lam)
        if corr is None:
            continue
        for kk in GATE_K:
            # knob encodes both: lam * 1000 + k  (e.g. 50.5 = lam 0.05, k 0.5; 1.0 = lam 0, k 1)
            yield "gate", round(lam * 1000 + kk, 3), (lambda ci, kk=kk, corr=corr: S["out"][:, ci] + kk * corr[:, ci])
    yield "input", 0.0, (lambda ci: inputs(S, ci))


_GATE_CACHE = {}


def gate_corrections(S, lam):
    """M3: learned correction g([y, out, y-out]) for every patch and condition (frozen, CPU)."""
    fn = f"{ROOT}/gate_lam{lam}.pt"
    if not os.path.exists(fn):
        return None
    key = (fn, id(S))
    if key not in _GATE_CACHE:
        import torch
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from lesion_gate_train import Gate
        g = Gate(); g.load_state_dict(torch.load(fn)); g.eval()
        nc = S["out"].shape[1]
        Y = np.stack([inputs(S, ci) for ci in range(nc)], 1)
        with torch.no_grad():
            y = torch.tensor(Y.reshape(-1, 1, 64, 64), dtype=torch.float32)
            o = torch.tensor(S["out"].reshape(-1, 1, 64, 64), dtype=torch.float32)
            c = (g(y, o) - o).numpy().reshape(S["out"].shape).astype(np.float64)
        _GATE_CACHE[key] = c
    return _GATE_CACHE[key]


def evaluate(split, stats=None):
    S = load(split)
    if stats is None:
        stats = M.residual_stats(S["quarter"] - S["out"][:, 0])
    folds = O.folds(S["n"], seed=0)
    rows = []
    for meth, knob, fn in method_outputs(S, stats):
        B = fn(0)
        base = dict(method=meth, knob=knob, noise_std=noise_std(B, S["full"]),
                    psnr=float(psnr(B, S["full"]).mean()))
        if meth == "mf_gate":
            _, g = M.mf_gate(S["quarter"], S["out"][:, 0], knob, stats, return_gate=True)
            base["fp_gate_frac"] = float((g > 0.5).mean())
        for ci, (s, c) in enumerate(S["conds"], start=1):
            A = fn(ci)
            if A is None:
                continue
            rows.append(dict(base, size_mm=s, contrast=c, **score(A, B, S["full"], s, c, folds)))
    return rows, S, stats


def per_slice_bootstrap(split, stats, meth, knob, t_matched, n_boot=2000, seed=0):
    """Paired slice-cluster bootstrap of primary d'(method) - d'(blend at t_matched)."""
    S = load(split)
    fns = {m: (k, f) for m, k, f in method_outputs(S, stats) if (m == meth and k == knob)}
    _, fm = fns[meth]
    Bm = fm(0)
    Bb = M.blend(S["quarter"], S["out"][:, 0], t_matched)
    uniq = np.unique(S["slices"])
    rng = np.random.default_rng(seed)
    pairs = []
    for s, c in PRIMARY:
        ci = S["conds"].index((s, c)) + 1
        Am = fm(ci)
        Ab = M.blend(inputs(S, ci), S["out"][:, ci], t_matched)
        pairs.append((s, Am, Ab))
    base_folds = O.folds(S["n"], seed=0)
    in_f1 = np.zeros(S["n"], bool); in_f1[base_folds[0]] = True

    def diff(idx):
        # every copy of a patch stays in its original fold, so a duplicated patch never sits in both
        # the template-training and the scoring half
        pos = np.arange(len(idx))
        folds = (pos[in_f1[idx]], pos[~in_f1[idx]])
        dm = [O.cho(Am[idx], Bm[idx], O.channel_width(s), fold_idx=folds)[2] for s, Am, _ in pairs]
        db = [O.cho(Ab[idx], Bb[idx], O.channel_width(s), fold_idx=folds)[2] for s, _, Ab in pairs]
        return np.array(dm) - np.array(db)
    point = diff(np.arange(S["n"]))
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.nonzero(S["slices"] == u)[0] for u in pick])
        boots.append(diff(idx).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def matched_blend(rows, noise, key, size, contrast):
    """Blend's metric at the same noise std (linear interpolation on the blend curve)."""
    bl = sorted([r for r in rows if r["method"] == "blend" and r["size_mm"] == size and r["contrast"] == contrast],
                key=lambda r: r["noise_std"])
    xs = np.array([r["noise_std"] for r in bl]); ys = np.array([r[key] for r in bl]); ts = np.array([r["knob"] for r in bl])
    if noise < xs[0] or noise > xs[-1]:
        return np.nan, np.nan
    return float(np.interp(noise, xs, ys)), float(np.interp(noise, xs, ts))


def write_csv(rows, fn):
    keys = sorted({k for r in rows for k in r})
    with open(fn, "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["tune", "test"])
    ap.add_argument("--m1-tau", type=float)
    ap.add_argument("--sos-rho", type=float)
    ap.add_argument("--m3-knob", type=float, help="gate knob = lam*1000 + k, chosen on tune")
    a = ap.parse_args()
    tune_stats = M.residual_stats(load("tune")["quarter"] - load("tune")["out"][:, 0])
    rows, S, stats = evaluate(a.split, tune_stats)   # residual noise model always from TUNE
    for r in rows:
        r["blend_d_cho_matched"], r["blend_t_matched"] = matched_blend(rows, r["noise_std"], "d_cho", r["size_mm"], r["contrast"])
        r["blend_kept_matched"], _ = matched_blend(rows, r["noise_std"], "kept", r["size_mm"], r["contrast"])
        r["gain_d_cho"] = r["d_cho"] - r["blend_d_cho_matched"]
        r["gain_kept"] = r["kept"] - r["blend_kept_matched"]
    write_csv(rows, f"{ROOT}/metrics_{a.split}.csv")
    print(f"{a.split}: n = {S['n']} patches, {len(np.unique(S['slices']))} slices; wrote metrics_{a.split}.csv")
    # primary summary per setting
    print("method knob noise_std | primary d_cho  blend@same-noise  gain | kept gain")
    for meth in ("blend", "mf_gate", "sos", "gate", "input"):
        for knob in sorted({r["knob"] for r in rows if r["method"] == meth}):
            pr = [r for r in rows if r["method"] == meth and r["knob"] == knob and (r["size_mm"], r["contrast"]) in PRIMARY]
            if not pr:
                continue
            print(f"{meth:8s} {knob:5.2f} {pr[0]['noise_std']:6.2f} | {np.mean([r['d_cho'] for r in pr]):.3f} "
                  f"{np.nanmean([r['blend_d_cho_matched'] for r in pr]):.3f} {np.nanmean([r['gain_d_cho'] for r in pr]):+.3f} "
                  f"| {np.nanmean([r['gain_kept'] for r in pr]):+.3f}")
    if a.split == "test" and (a.m1_tau is not None or a.sos_rho is not None or a.m3_knob is not None):
        out = ["# Confirmatory result (test slices 470-530)\n"]
        for meth, knob in (("mf_gate", a.m1_tau), ("sos", a.sos_rho), ("gate", a.m3_knob)):
            if knob is None:
                continue
            pr = [r for r in rows if r["method"] == meth and r["knob"] == knob and (r["size_mm"], r["contrast"]) in PRIMARY]
            t_m = float(np.nanmean([r["blend_t_matched"] for r in pr]))
            point, lo, hi = per_slice_bootstrap("test", tune_stats, meth, knob, t_m)
            wins = int((point > 0).sum())
            verdict = point.mean() > 0 and lo > 0 and wins >= 2
            out.append(f"## {meth} (setting {knob}, chosen on tune)\n")
            out.append(f"- noise std {pr[0]['noise_std']:.2f} HU; blend at the same noise: t = {t_m:.3f}\n")
            out.append("- CHO d' gain over blend, 2 / 3 / 4 mm at -20 HU: " + " / ".join(f"{p:+.3f}" for p in point) + "\n")
            out.append(f"- mean gain {point.mean():+.3f}, slice-bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}], sizes with gain > 0: {wins}/3\n")
            out.append(f"- **verdict: {'BETTER than blending' if verdict else 'NOT better than blending'}**\n\n")
        open(f"{ROOT}/confirmatory.md", "w").write("".join(out))
        print("".join(out))


if __name__ == "__main__":
    main()
