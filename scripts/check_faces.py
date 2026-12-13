import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from src.data import detect_landmarks, ensure_lfw, load_face, read_pairs

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
print("Različitih slika:", len(paths))

cache = detect_landmarks(home, paths, "data/landmarks.json")
fails = [p for p in paths if cache[p] is None]
print("Lice nije pronađeno na:", len(fails), "slika")

Path("results").mkdir(exist_ok=True)
fig, axes = plt.subplots(2, 4, figsize=(10, 5))
step = max(len(paths) // 8, 1)
for ax, p in zip(axes.ravel(), paths[::step]):
    img, lm = load_face(home, p, cache)
    ax.imshow(img)
    ax.scatter(lm[:, 0], lm[:, 1], c="red", s=15)
    ax.set_title(p.split("/")[0], fontsize=8)
    ax.axis("off")
fig.tight_layout()
fig.savefig("results/primjeri_lica.png", dpi=120)
print("Spremljeno: results/primjeri_lica.png")