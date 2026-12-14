import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.metrics import eer, far_frr, roc_curve, tar_at_far
from src.model import embed, load_facenet, similarity

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")
model = load_facenet()


def scores_for(split):
    imgs_a, imgs_b, _, _, labels = load_split(home, split_pairs(pairs, split), cache)
    return similarity(embed(model, imgs_a), embed(model, imgs_b)), labels


val_s, val_l = scores_for("val")
test_s, test_l = scores_for("test")

# 1) Metrike izmjerene na svakom skupu zasebno
for name, s, l in [("VAL", val_s, val_l), ("TEST", test_s, test_l)]:
    e, e_thr = eer(s, l)
    t1, _ = tar_at_far(s, l, 0.01)
    t01, _ = tar_at_far(s, l, 0.001)
    print(f"{name:4s}  EER {e * 100:5.2f} % (prag {e_thr:.3f})   "
          f"TAR@FAR=1% {t1 * 100:6.2f} %   TAR@FAR=0.1% {t01 * 100:6.2f} %")

# 2) Pravi protokol: prag se bira na VAL, a greške se mjere na TEST
thr = eer(val_s, val_l)[1]
far, frr = far_frr(test_s, test_l, thr)
print(f"\nPrag s VAL (EER točka): {thr:.3f}")
print(f"Na TEST uz taj prag: FAR {far * 100:.2f} %, FRR {frr * 100:.2f} %, "
      f"točnost {(1 - (far + frr) / 2) * 100:.2f} %")

# 3) ROC krivulja za test skup
_, far_c, frr_c = roc_curve(test_s, test_l)
Path("results").mkdir(exist_ok=True)
plt.figure(figsize=(5, 4))
plt.semilogx(np.maximum(far_c, 1e-4), 1 - frr_c)
plt.xlabel("FAR")
plt.ylabel("TAR")
plt.title("ROC, bez zaklona (TEST)")
plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()
plt.savefig("results/roc_none.png", dpi=120)
print("Spremljeno: results/roc_none.png")