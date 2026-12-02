"""Evaluate eight pre-specified response-estimator variants on held-out physical blocks."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "runs" / "s1_v1" / "limited"
BITS = tuple(itertools.product((0, 1), repeat=3))
FACTORS = ("E", "M", "K")
METRICS = ("target", "flicker", "oracle_position")
TRUTH = np.arange(200)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digit(bits):
    return "".join(str(i) for i in bits)


def with_value(bits, idx, value):
    return tuple(value if i == idx else v for i, v in enumerate(bits))


def fcsv(path, rows):
    tmp = path.with_suffix(".partial")
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        table = csv.DictWriter(handle, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    tmp.replace(path)


def top_counts(s):
    if s.shape != (200, 200) or not np.isfinite(s).all():
        raise ValueError("Invalid score matrix")
    winner = np.argmax(s, axis=1)
    oracle = np.stack([s[y, (y//5)*5:(y//5)*5+5] for y in range(200)]).argmax(axis=1)
    counts = [np.sum(winner == TRUTH), np.sum(winner//5 == TRUTH//5), np.sum(oracle == TRUTH%5)]
    ties = int(((s == s.max(axis=1,keepdims=True)).sum(axis=1) > 1).sum())
    return np.asarray(counts, dtype=int), winner, ties


def get_contribution(counts, idx):
    gains = []
    for order in itertools.permutations(range(3)):
        before = tuple(int(order.index(i) < order.index(idx)) for i in range(3))
        after = with_value(before, idx, 1)
        gains.append(counts[after] - counts[before])
    return np.array(gains).mean(axis=0)


def evaluate(window, root, qa):
    totals = {bits: np.zeros((18,3), dtype=int) for bits in BITS}
    stats, fold_rows, marginals, shapley, interactions, paths = [], [], [], [], [], []
    qaw = {}
    qa[str(window)] = qaw
    for b in range(1,19):
        n = f"T{window:03}_block{b:02}.npz"
        p = root / n
        orig = ARCHIVE / n
        expected_cal = [b % 18 + 1, (b+1)%18 + 1]
        m = json.loads(orig.with_suffix(".json").read_text(encoding="utf-8"))
        if sha(orig) != m["scores_sha256"] or m["train_blocks_one_based"] != expected_cal or m["test_block_one_based"] != b:
            raise ValueError("Original study split/hash differs")
        new_sha = sha(p)
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        if new_sha != meta["sha256"] or meta["train_blocks_one_based"] != expected_cal or meta["test_block_one_based"] != b:
            raise ValueError("Factorial study split/hash differs")
        rec = {"new_sha256":new_sha,"original_sha256":m["scores_sha256"],
               "train_blocks":expected_cal,"test_block":b,"endpoint":{}}
        qaw[str(b)] = rec
        with np.load(p, allow_pickle=False) as a, np.load(orig, allow_pickle=False) as z:
            if set(a.files) != {digit(bits) for bits in BITS}:
                raise ValueError(f"Unexpected score keys: {a.files}")
            for bits in BITS:
                s = a[digit(bits)]
                count, pred, ties = top_counts(s)
                totals[bits][b-1] = count
                if bits in ((0,0,0),(1,1,1)):
                    key = "original" if bits[0] == 0 else "adapted"
                    other = z[key]
                    mismatch = int((pred != other.argmax(axis=1)).sum())
                    delta = float(np.abs(s-other).max())
                    rec["endpoint"][key]={"max_abs":delta,"different_argmax":mismatch}
                    if mismatch or not np.allclose(s,other,rtol=2e-5,atol=3e-5):
                        raise ValueError(f"Reproduction mismatch {p} {bits} {delta} {mismatch}")
                fold_rows.append(dict(samples=window,physical_test_block=b,E=bits[0],M=bits[1],K=bits[2],
                                   n=200,correct_target=int(count[0]),correct_flicker=int(count[1]),
                                   correct_oracle_position=int(count[2]),tied_rows=ties))
    for bits in BITS:
        counts = totals[bits].sum(0)
        stats.append(dict(samples=window,E=bits[0],M=bits[1],K=bits[2],n=3600,
                          **{f"correct_{m}":int(v) for m,v in zip(METRICS,counts)},
                          **{f"percent_{m}":float(v/36) for m,v in zip(METRICS,counts)}))
    attrs = np.stack([get_contribution(totals,idx) for idx in range(3)])
    np.testing.assert_allclose(attrs.sum(0),totals[(1,1,1)]-totals[(0,0,0)],rtol=0,atol=2e-10)
    for idx, factor in enumerate(FACTORS):
        gains = []
        for state in (s for s in BITS if not s[idx]):
            end = with_value(state,idx,1)
            d = totals[end] - totals[state]
            gains.append(d.sum(axis=0)/36)
            for j,m in enumerate(METRICS):
                v = d[:,j]
                marginals.append(dict(samples=window,metric=m,factor=factor,
                                   before=digit(state),after=digit(end),net_correct=int(v.sum()),
                                   pp=float(v.sum()/36),positive_blocks=int((v>0).sum()),
                                   equal_blocks=int((v==0).sum()),negative_blocks=int((v<0).sum())))
        edges = np.stack(gains)
        for j, m in enumerate(METRICS):
            v = attrs[idx,:,j]
            shapley.append(dict(samples=window,metric=m,factor=factor,
                             shapley_pp=float(v.sum()/36),min_edge_pp=float(edges[:,j].min()),
                             max_edge_pp=float(edges[:,j].max()),balanced_mean_edge_pp=float(edges[:,j].mean()),
                             min_block_shapley_pp=float(v.min()/2),max_block_shapley_pp=float(v.max()/2),
                             positive_blocks=int((v>1e-10).sum()),negative_blocks=int((v< -1e-10).sum()),
                             tied_for_first_or_sole_first_blocks=int(np.isclose(v,attrs[:,:,j].max(0),atol=1e-10,rtol=0).sum()),
                             sole_first_blocks=int((v>np.delete(attrs[:,:,j],idx,axis=0).max(0)+1e-10).sum()),
                             from_B_remove_factor_drop_pp=float((totals[(1,1,1)]-totals[with_value((1,1,1),idx,0)])[:,j].sum()/36)))
    # Exact factorial pair contrasts at fixed third switch; the third-order
    # contrast is the change in each 2-switch interaction between third=0/1.
    for i,k in itertools.combinations(range(3),2):
        third = 3-i-k
        diffs = []
        for fixed in (0,1):
            d = np.zeros(3,dtype=int)
            for bits in BITS:
                if bits[third]==fixed:
                    sign = 1 if bits[i]==bits[k] else -1
                    d += sign*totals[bits].sum(0)
            diffs.append(d)
            for j,m in enumerate(METRICS):
                interactions.append(dict(samples=window,metric=m,contrast=FACTORS[i]+FACTORS[k],
                                         fixed_factor=FACTORS[third],fixed=fixed,
                                         change_in_change_pp=float(d[j]/36)))
        if i==0 and k==1:
            for j,m in enumerate(METRICS):
                interactions.append(dict(samples=window,metric=m,contrast="EMK",fixed_factor="",fixed="",
                                         change_in_change_pp=float((diffs[1]-diffs[0])[j]/36)))
    for order in itertools.permutations(range(3)):
        state = (0,0,0)
        taken = []
        for i in order:
            new = with_value(state,i,1)
            taken.append((totals[new]-totals[state]).sum(axis=0)/36)
            state = new
        for j,m in enumerate(METRICS):
            paths.append(dict(samples=window,metric=m,order="".join(FACTORS[i] for i in order),
                              **{FACTORS[idx]:float(taken[t][j]) for t,idx in sorted(enumerate(order),key=lambda x:x[1])}))
    return stats,fold_rows,marginals,shapley,interactions,paths


def main():
    root = HERE / "folds"
    dest = HERE / "evaluation"
    dest.mkdir(exist_ok=True)
    tables = [[] for i in range(6)]
    checks={}
    for w in (125,50):
        for table, part in zip(tables,evaluate(w,root,checks)):
            table.extend(part)
    names=("cells.csv","folds.csv","edges.csv","shapley.csv","interactions.csv","paths.csv")
    for fname,table in zip(names,tables):
        fcsv(dest/fname,table)
    report=dict(factors={"E":"position-aware early scan plus alignment", "M":"within-position center in final field",
                        "K":"same-position donor Gaussian in final harmonic fit"}, folds=checks,
                source_sha256=sha(Path(__file__)), n_new_candidate_scores=2*18*8*200*200,
                n_reference_candidate_scores_checked=2*18*2*200*200, unique_physical_trials_per_window=3600,
                all_288_matrices_finite=True, all_36_train_test_splits_match=True,
                attribution_definition="mean marginal change over all 6 orders from 000 to 111; original and adapted endpoints checked on all 200 scores per trial",
                uncertainty="Within S1, repeated folds share calibration blocks; no population significance test.")
    (dest/"verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Validated {len(tables[1])} fold-methods, {len(tables[0])} summary cells")
    for row in tables[3]:
        if row["metric"]=="target":
            print(row)


if __name__ == "__main__":
    main()
