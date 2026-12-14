
import csv
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.detector import iou
from src.masking import features, head, visible_weights
from src.metrics import eer, far_frr, tar_at_far
from src.model import preprocess
from src.model import load_facenet
from src.occlusion import NAMED_TYPES, RECT_AREAS, RECT_POSITIONS, all_conditions, occlude_set

SEED = 0
N_BOOT = 300
METHODS = ["osnovna", "feat+oracle", "feat+detektor"]

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")
model = load_facenet()
with open("results/detector.pkl", "rb") as f:
    det = pickle.load(f)


def fmaps(imgs, batch=64):
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            out.append(features(model, preprocess(imgs[s:s + batch])))
    return torch.cat(out)


def scores(fa, fb, masks):
    with torch.no_grad():
        if masks is None:
            w = torch.ones(len(fa), *fa.shape[2:])
        else:
            w = visible_weights(masks, fa.shape[2:])
        return (head(model, fa, w) * head(model, fb, w)).sum(1).numpy()


def run(split, conds):
    a, b, _, lms, labels = load_split(home, split_pairs(pairs, split), cache)
    fa = fmaps(a)
    for cond in conds:
        occ, true_m = occlude_set(b, lms, cond, split, seed=SEED)
        pred_m = det.predict_mask(model, occ)
        fb = fmaps(occ)
        s = {"osnovna": scores(fa, fb, None),
             "feat+oracle": scores(fa, fb, true_m),
             "feat+detektor": scores(fa, fb, pred_m)}
        yield cond, labels, s, true_m, pred_m


_, val_l, val_s, _, _ = next(run("val", ["none"]))
thr = {m: eer(val_s[m], val_l)[1] for m in METHODS}
print("Pragovi (VAL, bez zaklona):", {m: round(t, 3) for m, t in thr.items()}, "\n")

# 2) TEST, svih 25 uvjeta
rng = np.random.default_rng(SEED)
rows = []
hdr = f"{'uvjet':16s} {'IoU':>5s} {'lažno%':>7s}" + "".join(f"{m:>15s}" for m in METHODS) + f"{'ΔEER [95% CI]':>26s}"
print("EER na TEST skupu\n" + hdr)
for cond, labels, s, true_m, pred_m in run("test", all_conditions()):
    t = time.time()
    row = {"uvjet": cond, "pokrivenost": true_m.mean(),
           "iou": iou(pred_m, true_m).mean(),
           "lazno_oznaceno": (pred_m & ~true_m).sum() / max((~true_m).sum(), 1)}
    for m in METHODS:
        far, frr = far_frr(s[m], labels, thr[m])
        row[f"eer_{m}"] = eer(s[m], labels)[0]
        row[f"tar1_{m}"] = tar_at_far(s[m], labels, 0.01)[0]
        row[f"far_{m}"], row[f"frr_{m}"] = far, frr

    n = len(labels)
    d = []
    for _ in range(N_BOOT):
        i = rng.integers(n, size=n)
        d.append(eer(s["feat+detektor"][i], labels[i])[0] - eer(s["osnovna"][i], labels[i])[0])
    lo, hi = np.percentile(d, [2.5, 97.5])
    row["delta_eer"] = row["eer_feat+detektor"] - row["eer_osnovna"]
    row["delta_lo"], row["delta_hi"] = lo, hi
    rows.append(row)

    print(f"{cond:16s} {row['iou']:5.2f} {row['lazno_oznaceno'] * 100:6.1f}%"
          + "".join(f"{row[f'eer_{m}'] * 100:14.2f}%" for m in METHODS)
          + f"   {row['delta_eer'] * 100:+6.2f} [{lo * 100:+6.2f}, {hi * 100:+6.2f}]")

Path("results").mkdir(exist_ok=True)
with open("results/final.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)

occ_rows = [r for r in rows if r["uvjet"] != "none"]
print("\nProsjek preko 24 uvjeta sa zaklonom:")
for m in METHODS:
    print(f"  {m:14s} EER {np.mean([r[f'eer_{m}'] for r in occ_rows]) * 100:5.2f} %   "
          f"TAR@1% {np.mean([r[f'tar1_{m}'] for r in occ_rows]) * 100:5.2f} %   "
          f"FRR uz VAL prag {np.mean([r[f'frr_{m}'] for r in occ_rows]) * 100:5.2f} %")
better = sum(r["delta_hi"] < 0 for r in occ_rows)
worse = sum(r["delta_lo"] > 0 for r in occ_rows)
print(f"  feat+detektor pouzdano bolji u {better}, pouzdano lošiji u {worse}, "
      f"bez pouzdane razlike u {len(occ_rows) - better - worse} od {len(occ_rows)} uvjeta")

by = {r["uvjet"]: r for r in rows}
styles = {"osnovna": ("k", "--"), "feat+oracle": ("tab:blue", ":"), "feat+detektor": ("tab:orange", "-")}

fig, axes = plt.subplots(1, 5, figsize=(17, 3.6), sharey=True)
for ax, pos in zip(axes, RECT_POSITIONS):
    for m in METHODS:
        ys = [by[f"rect_{pos}_{a}"][f"eer_{m}"] * 100 for a in RECT_AREAS]
        ax.plot(RECT_AREAS, ys, color=styles[m][0], ls=styles[m][1], marker="o", label=m)
    ax.set_title(pos)
    ax.set_xlabel("veličina zaklona [% slike]")
    ax.set_xticks(RECT_AREAS)
    ax.grid(alpha=0.3)
axes[0].set_ylabel("EER [%]")
axes[0].legend()
fig.tight_layout()
fig.savefig("results/eer_polozaj_velicina.png", dpi=120)

named = ["none"] + NAMED_TYPES
x = np.arange(len(named))
fig, ax = plt.subplots(figsize=(7, 3.6))
for k, m in enumerate(METHODS):
    ax.bar(x + (k - 1) * 0.27, [by[c][f"eer_{m}"] * 100 for c in named], 0.27,
           color=styles[m][0], label=m)
ax.set_xticks(x, named)
ax.set_ylabel("EER [%]")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig("results/eer_vrsta_zaklona.png", dpi=120)

print("\nSpremljeno: results/final.csv, results/eer_polozaj_velicina.png, results/eer_vrsta_zaklona.png")