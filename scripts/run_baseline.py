import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.metrics import eer, far_frr, tar_at_far
from src.model import embed, load_facenet, similarity
from src.occlusion import all_conditions, occlude_set

SEED = 0

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")
model = load_facenet()

va_a, va_b, _, _, va_l = load_split(home, split_pairs(pairs, "val"), cache)
thr = eer(similarity(embed(model, va_a), embed(model, va_b)), va_l)[1]
print(f"Prag (VAL, bez zaklona): {thr:.3f}\n")

te_a, te_b, _, te_lms_b, te_l = load_split(home, split_pairs(pairs, "test"), cache)
emb_a = embed(model, te_a)

rows, all_scores = [], {}
print(f"{'uvjet':16s} {'pokriv.':>8s} {'EER':>7s} {'TAR@1%':>8s} {'TAR@0.1%':>9s} {'FAR':>7s} {'FRR':>7s}")
for cond in all_conditions():
    t = time.time()
    occ_b, masks = occlude_set(te_b, te_lms_b, cond, "test", seed=SEED)
    s = similarity(emb_a, embed(model, occ_b))
    all_scores[cond] = s

    e, _ = eer(s, te_l)
    far, frr = far_frr(s, te_l, thr)
    row = {
        "uvjet": cond,
        "pokrivenost": masks.mean(),
        "eer": e,
        "tar_far1": tar_at_far(s, te_l, 0.01)[0],
        "tar_far01": tar_at_far(s, te_l, 0.001)[0],
        "far": far,
        "frr": frr,
    }
    rows.append(row)
    print(f"{cond:16s} {row['pokrivenost'] * 100:7.1f}% {e * 100:6.2f}% {row['tar_far1'] * 100:7.2f}% "
          f"{row['tar_far01'] * 100:8.2f}% {far * 100:6.2f}% {frr * 100:6.2f}%   ({time.time() - t:.0f} s)")

Path("results").mkdir(exist_ok=True)
with open("results/baseline.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
np.savez("results/scores_baseline.npz", labels=te_l, threshold=thr, **all_scores)
print("\nSpremljeno: results/baseline.csv i results/scores_baseline.npz")