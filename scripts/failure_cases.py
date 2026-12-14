import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.metrics import eer
from src.model import load_facenet
from src.occlusion import occlude_set
from src.pipeline import fmaps, load_detector, overlay, pair_scores

SEED = 0
CONDS = ["surgical_mask", "rect_top_20", "rect_center_30", "rect_bottom_40"]

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")
model = load_facenet()
det = load_detector()

va_a, va_b, _, _, va_l = load_split(home, split_pairs(pairs, "val"), cache)
fa, fb = fmaps(model, va_a), fmaps(model, va_b)
thr_base = eer(pair_scores(model, fa, fb), va_l)[1]
thr_feat = eer(pair_scores(model, fa, fb, det.predict_mask(model, va_b)), va_l)[1]
print(f"Pragovi (VAL): osnovna {thr_base:.3f}, feat+detektor {thr_feat:.3f}")

te_a, te_b, _, te_lms, labels = load_split(home, split_pairs(pairs, "test"), cache)
te_pairs = split_pairs(pairs, "test")
fa = fmaps(model, te_a)
Path("results").mkdir(exist_ok=True)

for cond in CONDS:
    occ, _ = occlude_set(te_b, te_lms, cond, "test", seed=SEED)
    pred = det.predict_mask(model, occ)
    fb = fmaps(model, occ)
    s_base = pair_scores(model, fa, fb)
    s_feat = pair_scores(model, fa, fb, pred)

    gen = np.where(labels == 1)[0]
    imp = np.where(labels == 0)[0]
    fr = gen[np.argsort(s_feat[gen])][:2]                       
    fa_ = imp[np.argsort(-s_feat[imp])][:1]                    
    fixed = gen[(s_base[gen] < thr_base) & (s_feat[gen] >= thr_feat)]
    fixed = fixed[np.argsort(s_feat[fixed] - s_base[fixed])[::-1]][:1]  

    cases = [(i, "LAŽNO ODBIJEN (ista osoba)" if s_feat[i] < thr_feat
              else "najmanje slična ista osoba (prihvaćen)") for i in fr] + \
            [(i, "LAŽNO PRIHVAĆEN (različite osobe)" if s_feat[i] >= thr_feat
              else "najsličnije različite osobe (odbijen)") for i in fa_] + \
            [(i, "POPRAVLJEN (osnovna odbila, feat prihvatio)") for i in fixed]

    fig, axes = plt.subplots(len(cases), 3, figsize=(7.5, 2.7 * len(cases)), squeeze=False)
    for row, (i, kind) in zip(axes, cases):
        name_a, name_b = te_pairs[i][0].split("/")[1], te_pairs[i][1].split("/")[1]
        row[0].imshow(te_a[i])
        row[0].set_title(name_a.replace(".jpg", ""), fontsize=7)
        row[1].imshow(occ[i])
        row[1].set_title(name_b.replace(".jpg", ""), fontsize=7)
        row[2].imshow(overlay(occ[i], pred[i]))
        row[2].set_title(f"osnovna {s_base[i]:.2f} | feat {s_feat[i]:.2f}", fontsize=7)
        row[0].set_ylabel(kind, fontsize=7)
        for ax in row:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{cond}  (pragovi: osnovna {thr_base:.2f}, feat {thr_feat:.2f})", fontsize=9)
    fig.tight_layout()
    out = f"results/neuspjesi_{cond}.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    n_fr = int(((s_feat < thr_feat) & (labels == 1)).sum())
    n_fa = int(((s_feat >= thr_feat) & (labels == 0)).sum())
    n_fix = int(((s_base < thr_base) & (s_feat >= thr_feat) & (labels == 1)).sum())
    n_brk = int(((s_base >= thr_base) & (s_feat < thr_feat) & (labels == 1)).sum())
    print(f"{cond:16s} lažno odbijenih {n_fr:4d}, lažno prihvaćenih {n_fa:3d}, "
          f"popravljenih {n_fix:3d}, pokvarenih {n_brk:3d}  -> {out}")