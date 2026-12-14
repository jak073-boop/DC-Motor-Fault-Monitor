"""ECE 116 motor fault monitor - training and development evaluation.

Usage:  python3 train.py <data_dir> <out_dir>

- Loads dev runs, keeps steady RUN windows, drops stalled windows.
- Leave-one-cycle-out cross-validation (whole runs held out, never split).
- Small MLP (12 -> 16 -> 16 -> 3), int8 weights + int8 activations.
- Rule baselines for comparison.
- Out-of-fold scores -> confusion matrix, one-vs-rest ROC/AUC, P/R/FPR,
  event-policy candidates (threshold x confirmation windows).
- Final model trained on all dev runs, exported as model_weights.h.
"""
import sys, os, glob, json
import numpy as np, pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import roc_curve, auc, confusion_matrix

DATA, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)

CLASSES = ["normal", "mech", "elec"]          # 0 = other/background
BANDS = [f"b{i}" for i in range(8)]
RBANDS = [f"r{i}" for i in range(8)]
FEATS = ["spd", "log_vib", "pk_hz", "cent_hz"] + RBANDS   # v2: relative (amplitude-normalized) band powers
WIN_S = 0.256
SETTLE_S = 1.0          # ignore the first second after the kick
STALL_MG = 60.0         # vib below this while RUN = wheel not turning

def cycle_of(run):
    if run <= 4:  return "check"
    if run <= 10: return "A"
    if run <= 16: return "B"
    if run <= 23: return "C"
    if run <= 31: return "D"
    return "M2a" if run in (32, 33, 34, 38, 39, 40, 46, 47, 50) else "M2b"   # mount-2 runs, split into two folds

# ---------------------------------------------------------------- load + clean
man = pd.read_csv(os.path.join(DATA, "manifest.csv"))
frames, log = [], []
for f in sorted(glob.glob(os.path.join(DATA, "dev", "run*.csv"))):
    d = pd.read_csv(f)
    d = d[(d.state == 3) & (d.run_ok == 1)].copy()
    d = d[d.t_run_s >= SETTLE_S].reset_index(drop=True)
    stall = d.vib_mg < STALL_MG
    drop = stall | stall.shift(1, fill_value=False) | stall.shift(-1, fill_value=False)
    n_stall = int(stall.sum()); n_drop = int(drop.sum())
    d["dropped"] = drop
    log.append(dict(run=int(d.run_id.iloc[0]), label=d.label.iloc[0],
                    variant=d.variant.iloc[0], speed=d.speed.iloc[0],
                    windows=len(d), stall_windows=n_stall, dropped=n_drop))
    frames.append(d)
raw = pd.concat(frames, ignore_index=True)
raw["spd"] = (raw.speed == "hi").astype(float)
raw["log_vib"] = np.log10(raw.vib_mg.clip(lower=1.0))
_S = 10 ** raw[BANDS].values - 1.0                     # undo log10(1+s) -> band power sums
_T = _S.sum(1, keepdims=True)
for _i in range(8):
    raw[f"r{_i}"] = np.log10(np.clip(_S[:, _i], 0, None) / _T[:, 0] + 1e-6)
raw["mount"] = np.where(raw.run_id >= 32, 2, 1)
raw["y"] = raw.label.map({c: i for i, c in enumerate(CLASSES)})
raw["cycle"] = raw.run_id.map(cycle_of)
raw["variant"] = raw.variant.str.lower()
clean_log = pd.DataFrame(log)
clean_log.to_csv(os.path.join(OUT, "dev_cleaning_log.csv"), index=False)
df = raw[~raw.dropped].reset_index(drop=True)

# ---------------------------------------------------------------- int8 model
def quantize_model(mlp, mu, sd, Xtr_std):
    """Symmetric per-tensor int8 weights; int8 activations with calibrated scales."""
    q = dict(mu=mu, sd=sd, W=[], b=[], sw=[], sx=[])
    a = Xtr_std
    for li, (W, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
        sx = max(np.abs(a).max(), 1e-6) / 127.0
        sw = max(np.abs(W).max(), 1e-9) / 127.0
        q["sx"].append(float(sx)); q["sw"].append(float(sw))
        q["W"].append(np.clip(np.round(W / sw), -127, 127).astype(np.int8))
        q["b"].append(b.astype(np.float32))
        a = a @ W + b
        if li < len(mlp.coefs_) - 1:
            a = np.maximum(a, 0)
    return q

def q_forward(q, X):
    """Exactly the arithmetic the C code does (int8 x int8 -> int32, float rescale)."""
    a = ((X - q["mu"]) / q["sd"]).astype(np.float32)
    L = len(q["W"])
    for li in range(L):
        qa = np.clip(np.round(a / np.float32(q["sx"][li])), -127, 127).astype(np.int32)
        acc = qa @ q["W"][li].astype(np.int32)
        a = acc.astype(np.float32) * np.float32(q["sx"][li] * q["sw"][li]) + q["b"][li]
        if li < L - 1:
            a = np.maximum(a, 0)
    e = np.exp(a - a.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def fit(Xtr, ytr, seed=0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Z = (Xtr - mu) / sd
    m = MLPClassifier(hidden_layer_sizes=(16, 16), activation="relu", alpha=1e-3,
                      learning_rate_init=3e-3, max_iter=3000, random_state=seed)
    m.fit(Z, ytr)
    return m, mu, sd, quantize_model(m, mu, sd, Z)

# ---------------------------------------------------------------- baselines
def rule_conventional(tr, te):
    """What a non-ML monitor would do: vibration-RMS alarm -> mech,
    low current -> elec, thresholds per speed chosen on the training folds."""
    pred = np.zeros(len(te), int)
    for s in (0.0, 1.0):
        t, e = tr[tr.spd == s], te.spd.values == s
        best = (-1, 0, 0)
        for tv in np.percentile(t.vib_mg, np.arange(5, 96, 2)):
            for ti in np.percentile(t.i_mean, np.arange(5, 96, 2)):
                p = np.where(t.vib_mg > tv, 1, np.where(t.i_mean < ti, 2, 0))
                bal = np.mean([np.mean(p[t.y == c] == c) for c in range(3)])
                if bal > best[0]: best = (bal, tv, ti)
        _, tv, ti = best
        sub = te[e]
        pred[e] = np.where(sub.vib_mg > tv, 1, np.where(sub.i_mean < ti, 2, 0))
    return pred

def rule_tree(tr, te):
    """Learned rules: depth-3 decision tree on the same 12 features as the MLP."""
    t = DecisionTreeClassifier(max_depth=3, random_state=0).fit(tr[FEATS].values, tr.y)
    return t.predict(te[FEATS].values)

# ---------------------------------------------------------------- CV
cycles = ["check", "A", "B", "C", "D", "M2a", "M2b"]
oof = np.zeros((len(df), 3)); oof_f = np.zeros((len(df), 3))
base_conv = np.zeros(len(df), int); base_tree = np.zeros(len(df), int)
for cyc in cycles:
    te_m = (df.cycle == cyc).values
    tr, te = df[~te_m], df[te_m]
    m, mu, sd, q = fit(tr[FEATS].values, tr.y.values)
    oof[te_m] = q_forward(q, te[FEATS].values)
    oof_f[te_m] = m.predict_proba((te[FEATS].values - mu) / sd)
    base_conv[te_m] = rule_conventional(tr, te)
    base_tree[te_m] = rule_tree(tr, te)

df["p_normal"], df["p_mech"], df["p_elec"] = oof.T
df["pred_argmax"] = oof.argmax(1)
df[["run_id", "cycle", "label", "variant", "speed", "ms", "t_run_s", "vib_mg", "pk_hz",
    "cent_hz", "p_normal", "p_mech", "p_elec", "pred_argmax"]].to_csv(
    os.path.join(OUT, "dev_oof_scores.csv"), index=False)

y = df.y.values
def bal_acc(p): return float(np.mean([np.mean(p[y == c] == c) for c in range(3)]))
summary = dict(
    windows=int(len(df)), runs=int(df.run_id.nunique()),
    windows_per_class={c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
    runs_per_class={c: int(df[df.y == i].run_id.nunique()) for i, c in enumerate(CLASSES)},
    acc_int8=float(np.mean(oof.argmax(1) == y)), bal_acc_int8=bal_acc(oof.argmax(1)),
    acc_float=float(np.mean(oof_f.argmax(1) == y)),
    int8_vs_float_agree=float(np.mean(oof.argmax(1) == oof_f.argmax(1))),
    bal_acc_rule_conventional=bal_acc(base_conv), bal_acc_rule_tree=bal_acc(base_tree),
)
# per mount and speed
for mo in (1, 2):
    for sp, nm in ((1.0, "hi"), (0.0, "lo")):
        mm = (df.mount.values == mo) & (df.spd.values == sp)
        summary[f"bal_acc_int8_mount{mo}_{nm}"] = float(np.mean([np.mean(oof.argmax(1)[mm & (y == c)] == c) for c in range(3)]))
# per speed
for s, name in ((1.0, "hi"), (0.0, "lo")):
    mm = df.spd.values == s
    summary[f"bal_acc_int8_{name}"] = float(np.mean([np.mean(oof.argmax(1)[mm & (y == c)] == c) for c in range(3)]))
    summary[f"bal_acc_conv_{name}"] = float(np.mean([np.mean(base_conv[mm & (y == c)] == c) for c in range(3)]))
    summary[f"bal_acc_tree_{name}"] = float(np.mean([np.mean(base_tree[mm & (y == c)] == c) for c in range(3)]))

# ---------------------------------------------------------------- operating points
def gate(P, tau):
    """Accept target c only if it is the argmax AND p_c >= tau; else other (0)."""
    a = P.argmax(1)
    ok = (a > 0) & (P[np.arange(len(P)), a] >= tau)
    return np.where(ok, a, 0)

op_rows = []
for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    g = gate(oof, tau)
    for c in (1, 2):
        tp = int(((g == c) & (y == c)).sum()); fp = int(((g == c) & (y != c)).sum())
        fn = int(((g != c) & (y == c)).sum()); tn = int(((g != c) & (y != c)).sum())
        fp_from_normal = int(((g == c) & (y == 0)).sum())
        op_rows.append(dict(tau=tau, cls=CLASSES[c], TP=tp, FP=fp, FN=fn, TN=tn,
                            precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1),
                            fpr=fp / max(fp + tn, 1), fp_from_normal=fp_from_normal))
ops = pd.DataFrame(op_rows); ops.to_csv(os.path.join(OUT, "dev_operating_points.csv"), index=False)

# event policy on ordered windows, per run
def run_events(P_run, tau, K):
    g = gate(P_run, tau); streak, last = 0, 0
    for i, c in enumerate(g):
        streak = streak + 1 if (c > 0 and c == last) else (1 if c > 0 else 0)
        last = c
        if c > 0 and streak >= K:
            return int(c), (i + 1) * WIN_S          # class, delay after settle (s)
    return 0, None

pol_rows = []
for tau in (0.5, 0.7, 0.8, 0.9):
    for K in (1, 2, 3, 4):
        res = []
        for r, d in df.groupby("run_id"):
            d = d.sort_values("ms")
            cls, dly = run_events(d[["p_normal", "p_mech", "p_elec"]].values, tau, K)
            res.append(dict(run=r, y=int(d.y.iloc[0]), ev=cls, delay=dly,
                            minutes=len(d) * WIN_S / 60, mount=int(d.mount.iloc[0]), speed=d.speed.iloc[0]))
        R = pd.DataFrame(res)
        fault = R[R.y > 0]; norm = R[R.y == 0]
        pol_rows.append(dict(
            tau=tau, K=K,
            correct=int((fault.ev == fault.y).sum()), wrong_action=int(((fault.ev > 0) & (fault.ev != fault.y)).sum()),
            missed=int((fault.ev == 0).sum()), fault_runs=len(fault),
            false_action_normal=int((norm.ev > 0).sum()), normal_runs=len(norm),
            normal_minutes=round(norm.minutes.sum(), 2),
            median_delay_s=float(fault[fault.ev == fault.y].delay.median()) if (fault.ev == fault.y).any() else None,
            max_delay_s=float(fault[fault.ev == fault.y].delay.max()) if (fault.ev == fault.y).any() else None))
pol = pd.DataFrame(pol_rows); pol.to_csv(os.path.join(OUT, "dev_policy_candidates.csv"), index=False)

# per-run window accuracy (for failure analysis)
pr = df.assign(ok=(df.pred_argmax == df.y)).groupby(["run_id", "label", "variant", "speed"]).agg(
    windows=("ok", "size"), correct=("ok", "sum")).reset_index()
pr.to_csv(os.path.join(OUT, "dev_per_run.csv"), index=False)

# ---------------------------------------------------------------- final model
m, mu, sd, q = fit(df[FEATS].values, df.y.values)
np.savez(os.path.join(OUT, "final_model.npz"), mu=mu, sd=sd,
         **{f"W{i}": w for i, w in enumerate(q["W"])}, **{f"b{i}": b for i, b in enumerate(q["b"])},
         sx=np.array(q["sx"]), sw=np.array(q["sw"]))
P_final_train = q_forward(q, df[FEATS].values)
summary["final_train_acc_int8"] = float(np.mean(P_final_train.argmax(1) == y))
summary["params"] = int(sum(w.size + b.size for w, b in zip(q["W"], q["b"])))

def c_arr(name, a, ctype, fmt):
    flat = np.asarray(a).ravel()
    body = ", ".join(fmt(v) for v in flat)
    return f"static const {ctype} {name}[{flat.size}] = {{ {body} }};\n"

f32 = lambda v: f"{float(v):.8e}f"
i8 = lambda v: str(int(v))
h = ["// model_weights.h - generated by train.py. Do not edit.\n",
     "// MODEL v2: MLP 12 -> 16 -> 16 -> 3 (ReLU), int8 weights/activations. Inputs use relative band power r_b = log10(s_b/sum(s)+1e-6).\n",
     f"// Classes: {', '.join(f'{i}={c}' for i, c in enumerate(CLASSES))}\n",
     f"// Inputs (in order): {', '.join(FEATS)}\n",
     "#pragma once\n#include <stdint.h>\n",
     f"#define MODEL_N_IN {len(FEATS)}\n#define MODEL_N_H1 16\n#define MODEL_N_H2 16\n#define MODEL_N_OUT 3\n",
     c_arr("MODEL_MU", mu, "float", f32), c_arr("MODEL_SD", sd, "float", f32)]
for i, (W, b) in enumerate(zip(q["W"], q["b"])):
    # store transposed: [out][in] so the inner loop walks contiguous memory
    h.append(c_arr(f"MODEL_W{i}", W.T, "int8_t", i8))
    h.append(c_arr(f"MODEL_B{i}", b, "float", f32))
h.append(c_arr("MODEL_SX", q["sx"], "float", f32))
h.append(c_arr("MODEL_SW", q["sw"], "float", f32))
open(os.path.join(OUT, "model_weights.h"), "w").write("".join(h))

# reference vectors for the C check
ref_idx = np.linspace(0, len(df) - 1, 40).astype(int)
np.savetxt(os.path.join(OUT, "ref_inputs.txt"), df[FEATS].values[ref_idx], fmt="%.6f")
np.savetxt(os.path.join(OUT, "ref_probs.txt"), P_final_train[ref_idx], fmt="%.7f")

# ROC for plotting
roc = {}
for c in (1, 2):
    fpr, tpr, thr = roc_curve(y == c, oof[:, c]); roc[CLASSES[c]] = dict(fpr=fpr.tolist(), tpr=tpr.tolist(), thr=thr.tolist(), auc=float(auc(fpr, tpr)))
summary["auc"] = {k: v["auc"] for k, v in roc.items()}
summary["confusion_int8_rows_true_cols_pred"] = confusion_matrix(y, oof.argmax(1), labels=[0, 1, 2]).tolist()
summary["confusion_conventional"] = confusion_matrix(y, base_conv, labels=[0, 1, 2]).tolist()
summary["confusion_tree"] = confusion_matrix(y, base_tree, labels=[0, 1, 2]).tolist()
json.dump(roc, open(os.path.join(OUT, "dev_roc.json"), "w"))
json.dump(summary, open(os.path.join(OUT, "dev_summary.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
print(clean_log[clean_log.stall_windows > 0].to_string(index=False))
print(ops.to_string(index=False))
print(pol.to_string(index=False))
print(pr[pr.correct < pr.windows].to_string(index=False))
