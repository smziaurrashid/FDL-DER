"""v4.3 R05 - paired source-day bootstrap comparison intervals (fast, count-based).
Independent unit = source day; SAME resampled days for both members (paired). Detection
macro-F1 is bootstrapped from per-day per-class TP/FP/FN counts (identical to recomputing
F1, but vectorized). Mitigation uses per-day deviation-reduction. 95% CI + P(diff>0)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from v43common import V42, V43, OUT42
OUT = V43 / "outputs"; TAB = V43 / "tables"
B = 2000; RNG = np.random.default_rng(20260101); K = 7
DET_PAIRS = [("weighted_soft", "centralized_rf"), ("weighted_soft", "uniform_soft"),
             ("weighted_soft", "weighted_hard"), ("weighted_soft", "splitnn_avgpool"),
             ("centralized_rf", "splitnn_avgpool")]
POL_PAIRS = [("always_local", "predicted_optimized"), ("always_local", "oracle"),
             ("oracle", "predicted_optimized"), ("predicted_ungated", "predicted_optimized"),
             ("always_local", "predicted_ungated")]


def day_counts(sub):
    """per-class TP,FP,FN for one (config, day) frame."""
    y = sub.label.to_numpy(); p = sub.pred.to_numpy()
    tp = np.zeros(K); fp = np.zeros(K); fn = np.zeros(K)
    for c in range(K):
        tp[c] = np.sum((p == c) & (y == c)); fp[c] = np.sum((p == c) & (y != c)); fn[c] = np.sum((p != c) & (y == c))
    return tp, fp, fn


def macro_f1_from_counts(tp, fp, fn):
    denom = 2 * tp + fp + fn
    f1 = np.where(denom > 0, 2 * tp / denom, 0.0)
    return f1.mean()


def paired_ci(days, fa, fb):
    diffs = np.array([fa(RNG.choice(days, len(days), replace=True)) - fb(_) for _ in [None] * 0]) if False else None
    d = np.empty(B)
    for i in range(B):
        pick = RNG.choice(days, size=len(days), replace=True)
        d[i] = fa(pick) - fb(pick)
    return float(np.median(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def main():
    full = pd.read_parquet(OUT / "test_prediction_scores_full.parquet")
    det_rows = []
    for dom, gd in full.groupby("domain"):
        # precompute per-config per-day counts
        counts = {}
        for cfg in set([c for pr in DET_PAIRS for c in pr]):
            cc = {}
            sub = gd[gd.config == cfg]
            for d, g in sub.groupby("source_day"):
                cc[d] = day_counts(g)
            counts[cfg] = cc
        for ca, cb in DET_PAIRS:
            days = np.array(sorted(counts[ca].keys()))
            def mk(cfg):
                A = counts[cfg]
                def f(pick):
                    tp = np.zeros(K); fp = np.zeros(K); fn = np.zeros(K)
                    for d in pick:
                        t, p, n = A[d]; tp += t; fp += p; fn += n
                    return macro_f1_from_counts(tp, fp, fn)
                return f
            md, lo, hi, pg = paired_ci(days, mk(ca), mk(cb))
            det_rows.append({"domain": dom, "metric": "macro_f1", "model_a": ca, "model_b": cb,
                             "median_diff": round(md, 4), "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                             "P(a>b)": round(pg, 3), "n_days": int(len(days))})
    pd.DataFrame(det_rows).to_csv(TAB / "paired_model_comparison.csv", index=False)

    ps = pd.read_csv(OUT42 / "mitigation/policy_summary.csv")
    epi = pd.read_csv(V42 / "manifests/episodes.csv")[["episode_id", "source_day"]]
    ps = ps.merge(epi, on="episode_id", how="left")
    att = ps[ps.cls != 0]
    pol_rows = []
    for dom, gd in att.groupby("domain"):
        base = gd[gd.policy == "attacked_no_mitigation"].groupby("source_day")["mean_abs_dev_from_clean"].mean()
        def redfn(pol):
            sub = gd[gd.policy == pol].groupby("source_day")["mean_abs_dev_from_clean"].mean()
            return {d: (100 * (1 - sub[d] / base[d]) if base.get(d, 0) else np.nan) for d in base.index}
        for pa, pb in POL_PAIRS:
            ra, rb = redfn(pa), redfn(pb)
            days = np.array([d for d in base.index if not (np.isnan(ra[d]) or np.isnan(rb[d]))])
            if len(days) < 2:
                continue
            md, lo, hi, pg = paired_ci(days, lambda pk: np.mean([ra[d] for d in pk]), lambda pk: np.mean([rb[d] for d in pk]))
            pol_rows.append({"domain": dom, "metric": "dev_reduction_pct", "policy_a": pa, "policy_b": pb,
                             "median_diff": round(md, 2), "ci95_lo": round(lo, 2), "ci95_hi": round(hi, 2),
                             "P(a>b)": round(pg, 3), "n_days": int(len(days))})
    pd.DataFrame(pol_rows).to_csv(TAB / "paired_policy_comparison.csv", index=False)
    print("Paired MODEL comparison (macro-F1 diff a-b, 95% CI):")
    print(pd.DataFrame(det_rows)[["domain", "model_a", "model_b", "median_diff", "ci95_lo", "ci95_hi", "P(a>b)"]].to_string(index=False))
    print("\nPaired POLICY comparison (dev-reduction diff a-b, 95% CI):")
    print(pd.DataFrame(pol_rows)[["domain", "policy_a", "policy_b", "median_diff", "ci95_lo", "ci95_hi", "P(a>b)"]].to_string(index=False))


if __name__ == "__main__":
    main()
