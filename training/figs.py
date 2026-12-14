"""Report figures from train.py outputs.  python3 figs.py out"""
import sys, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUT = sys.argv[1]
TAU = 0.8
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"normal": "#257de0", "mech": "#f47230", "elec": "#00b894"}
SEQ = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#1757ac", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight"})

S = json.load(open(f"{OUT}/dev_summary.json"))
roc = json.load(open(f"{OUT}/dev_roc.json"))
ops = pd.read_csv(f"{OUT}/dev_operating_points.csv")
oof = pd.read_csv(f"{OUT}/dev_oof_scores.csv")

# ---------- ROC: full + zoom
fig, axs = plt.subplots(1, 2, figsize=(6.8, 3.0))
for ax, zoom in zip(axs, (False, True)):
    for c in ("mech", "elec"):
        r = roc[c]
        ax.plot(r["fpr"], r["tpr"], color=COL[c], lw=2, label=f"{c} vs rest (AUC {r['auc']:.3f})")
        op = ops[(ops.tau == TAU) & (ops.cls == c)].iloc[0]
        ax.plot(op.fpr, op.recall, "o", ms=8, mfc=COL[c], mec="white", mew=2, zorder=5)
        if zoom:
            ax.annotate(f"τ={TAU}\nTPR {op.recall:.3f}, FPR {op.fpr:.3f}", (op.fpr, op.recall),
                        xytext=(10, -22 if c == "elec" else -26), textcoords="offset points", fontsize=7.5, color=INK)
    ax.plot([0, 1], [0, 1], color=GRID, lw=1, zorder=0)
    ax.grid(color=GRID, lw=0.6); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    if zoom:
        ax.set_xlim(0, 0.08); ax.set_ylim(0.88, 1.002); ax.set_title("Zoom (dots = chosen threshold)", fontsize=9, color=INK2)
    else:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.legend(loc="lower right", frameon=False, fontsize=8)
        ax.set_title("One-vs-rest ROC, dev out-of-fold", fontsize=9, color=INK2)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_roc.png"); plt.close(fig)

# ---------- confusion matrices: MLP vs baselines
labs = ["normal", "mech", "elec"]
mats = [("Int8 MLP (deployed)", S["confusion_int8_rows_true_cols_pred"], S["bal_acc_int8"]),
        ("Decision-tree rules", S["confusion_tree"], S["bal_acc_rule_tree"]),
        ("Vibration + current rule", S["confusion_conventional"], S["bal_acc_rule_conventional"])]
fig, axs = plt.subplots(1, 3, figsize=(7.6, 2.75))
for ax, (title, M, ba) in zip(axs, mats):
    M = np.array(M); R = M / M.sum(1, keepdims=True)
    ax.imshow(R, cmap=SEQ, vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]}\n{R[i, j]*100:.0f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if R[i, j] > 0.55 else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(labs); ax.set_yticks(range(3)); ax.set_yticklabels(labs)
    ax.set_xlabel("Predicted"); ax.set_title(f"{title}\nbalanced acc {ba*100:.1f}%", fontsize=8.5)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
axs[0].set_ylabel("True")
fig.tight_layout(); fig.savefig(f"{OUT}/fig_confusion.png"); plt.close(fig)

# ---------- feature separation: peak freq vs low band, per speed
raw = oof.merge(pd.read_csv(f"{OUT}/dev_oof_scores.csv")[[]], left_index=True, right_index=True)
fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.9), sharey=True)
feat = pd.concat([pd.read_csv(f) for f in []]) if False else None
for ax, spd in zip(axs, ("hi", "lo")):
    d = oof[oof.speed == spd]
    for c in labs:
        e = d[d.label == c]
        ax.scatter(e.cent_hz, np.log10(e.vib_mg), s=9, color=COL[c], alpha=0.7, edgecolors="none", label=c)
    ax.set_title(f"{'60' if spd == 'hi' else '40'}% duty", fontsize=9, color=INK2)
    ax.set_xlabel("Spectral centroid (Hz)"); ax.grid(color=GRID, lw=0.6)
axs[0].set_ylabel("log₁₀ vibration RMS (mg)")
axs[0].legend(frameon=False, fontsize=8, markerscale=1.8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_features.png"); plt.close(fig)
print("ok")
