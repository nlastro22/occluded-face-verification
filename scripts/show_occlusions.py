import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np

from src.data import detect_landmarks, ensure_lfw, load_face, read_pairs
from src.occlusion import apply_occlusion

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")

img, lm = load_face(home, paths[0], cache)

conds = [
    "none", "surgical_mask", "sunglasses", "eyeglasses", "scarf",
    "rect_top_20", "rect_center_30", "rect_bottom_40", "rect_left_20", "rect_right_10",
]

fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
for ax, cond in zip(axes.ravel(), conds):
    out, mask = apply_occlusion(img, lm, cond, np.random.default_rng(0))
    ax.imshow(out)
    ax.set_title(f"{cond}\n{mask.mean() * 100:.0f}% slike", fontsize=9)
    ax.axis("off")
fig.tight_layout()
Path("results").mkdir(exist_ok=True)
fig.savefig("results/primjeri_zaklona.png", dpi=150)
print("Spremljeno: results/primjeri_zaklona.png")

out1, _ = apply_occlusion(img, lm, "rect_center_30", np.random.default_rng(42))
out2, _ = apply_occlusion(img, lm, "rect_center_30", np.random.default_rng(42))
print("Isti seed daje isti zaklon:", np.array_equal(out1, out2))