"""Model v3: same 12 inputs as v2 (relative band powers), trained on all development data
(51 dev runs + windows from evaluation-1 trials + windows from the aborted v2.1 trials),
with Gaussian input-noise augmentation (sigma 0.3 in standardized units) and L2 alpha 1e-2
to smooth the decision boundary and reduce over-confident out-of-distribution calls.
Gate chosen on held-out-group scores: tau 0.9, K 3.

Usage: python train_v3.py OUT_DIR EVAL1_TRIALS_DIR EVAL2_TRIALS_DIR
The two earlier-evaluation trial folders are not included in this repo."""
import sys, os, json, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from data import *
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_curve, auc, confusion_matrix
OUT = sys.argv[1]; import os; os.makedirs(OUT, exist_ok=True)
d = dev_windows()
t1 = trial_windows(sys.argv[2], tag="T1")
t1["group"] = np.where(t1.unit.str.extract(r"t(\d+)")[0].astype(int) % 2 == 0, "T1e", "T1o")
t2 = trial_windows(sys.argv[3], tag="T2")
A = pd.concat([d, t1, t2], ignore_index=True)
X, y, G = A[F].values, A.y.values, A.group.values
AUG, ALPHA, SEED = 0.3, 1e-2, 0
def fit(Xtr, ytr):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; Z = (Xtr - mu) / sd
    rng = np.random.default_rng(SEED)
    Za = np.vstack([Z] + [Z + rng.normal(0, AUG, Z.shape) for _ in range(3)]); Ya = np.concatenate([ytr] * 4)
    m = MLPClassifier((16, 16), alpha=ALPHA, learning_rate_init=3e-3, max_iter=2000, random_state=SEED).fit(Za, Ya)
    return m, mu, sd, Z
def quantize(m, Z):
    q = dict(W=[], b=[], sw=[], sx=[]); a = Z
    for li, (W, b) in enumerate(zip(m.coefs_, m.intercepts_)):
        sx = max(np.abs(a).max(), 1e-6) / 127; sw = max(np.abs(W).max(), 1e-9) / 127
        q["sx"].append(float(sx)); q["sw"].append(float(sw))
        q["W"].append(np.clip(np.round(W / sw), -127, 127).astype(np.int8)); q["b"].append(b.astype(np.float32))
        a = a @ W + b
        if li < 2: a = np.maximum(a, 0)
    return q
def qf(q, mu, sd, Xq):
    a = ((Xq - mu) / sd).astype(np.float32)
    for li in range(3):
        qa = np.clip(np.round(a / np.float32(q["sx"][li])), -127, 127).astype(np.int32)
        a = (qa @ q["W"][li].astype(np.int32)).astype(np.float32) * np.float32(q["sx"][li] * q["sw"][li]) + q["b"][li]
        if li < 2: a = np.maximum(a, 0)
    e = np.exp(a - a.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
# held-out-group scores (int8)
oof = np.zeros((len(A), 3))
for g in np.unique(G):
    mk = G == g; m, mu, sd, Z = fit(X[~mk], y[~mk]); oof[mk] = qf(quantize(m, Z), mu, sd, X[mk])
A[["p_n", "p_m", "p_e"]] = oof
A.to_csv(f"{OUT}/v3_heldout_scores.csv", index=False)
def bal(mask): p = oof.argmax(1); return float(np.mean([np.mean(p[mask & (y == c)] == c) for c in range(3) if (mask & (y == c)).any()]))
S = dict(windows=int(len(A)), dev_windows=int((A.src == "dev").sum()), trial_windows=int((A.src == "trial").sum()))
for src in ("dev", "trial"):
    for sp in ("hi", "lo"):
        S[f"bal_{src}_{sp}"] = bal((A.src.values == src) & (A.speed.values == sp))
S["bal_dev_all"] = bal(A.src.values == "dev")
devm = A.src.values == "dev"
S["confusion_dev"] = confusion_matrix(y[devm], oof[devm].argmax(1), labels=[0, 1, 2]).tolist()
S["auc_dev"] = {c: float(auc(*roc_curve(y[devm] == k, oof[devm, k])[:2])) for k, c in ((1, "mech"), (2, "elec"))}
# final model on everything
m, mu, sd, Z = fit(X, y); q = quantize(m, Z)
S["train_acc_int8"] = float(np.mean(qf(q, mu, sd, X).argmax(1) == y))
def c_arr(n, a, t, f): fl = np.asarray(a).ravel(); return f"static const {t} {n}[{fl.size}] = {{ {', '.join(f(v) for v in fl)} }};\n"
f32 = lambda v: f"{float(v):.8e}f"; i8 = lambda v: str(int(v))
h = ["// model_weights.h - MODEL v3 (train_v3.py). MLP 12->16->16->3, int8. Inputs: " + ", ".join(F) + "\n",
     "// Classes: 0=normal, 1=mech, 2=elec. Trained with input-noise augmentation on dev + earlier trial windows.\n",
     "#pragma once\n#include <stdint.h>\n#define MODEL_N_IN 12\n#define MODEL_N_H1 16\n#define MODEL_N_H2 16\n#define MODEL_N_OUT 3\n",
     c_arr("MODEL_MU", mu, "float", f32), c_arr("MODEL_SD", sd, "float", f32)]
for i in range(3):
    h += [c_arr(f"MODEL_W{i}", q["W"][i].T, "int8_t", i8), c_arr(f"MODEL_B{i}", q["b"][i], "float", f32)]
h += [c_arr("MODEL_SX", q["sx"], "float", f32), c_arr("MODEL_SW", q["sw"], "float", f32)]
open(f"{OUT}/model_weights.h", "w").write("".join(h))
idx = np.linspace(0, len(A) - 1, 40).astype(int)
np.savetxt(f"{OUT}/ref_inputs.txt", X[idx], fmt="%.6f"); np.savetxt(f"{OUT}/ref_probs.txt", qf(q, mu, sd, X[idx]), fmt="%.7f")
json.dump(S, open(f"{OUT}/v3_summary.json", "w"), indent=1); print(json.dumps(S, indent=1))
