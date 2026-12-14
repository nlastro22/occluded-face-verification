import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.model import embed, load_facenet, similarity

torch.manual_seed(0)

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")

val_pairs = split_pairs(pairs, "val")
imgs_a, imgs_b, lms_a, lms_b, labels = load_split(home, val_pairs, cache)

model = load_facenet()
t = time.time()
emb_a = embed(model, imgs_a)
emb_b = embed(model, imgs_b)
print(f"Embeddinzi izračunati za {time.time() - t:.1f} s")
print("emb_a:", emb_a.shape, emb_a.dtype)

norms = np.linalg.norm(emb_a, axis=1)
print(f"Duljina embeddinga: min {norms.min():.4f}, max {norms.max():.4f} (treba biti 1)")

scores = similarity(emb_a, emb_b)
gen, imp = scores[labels == 1], scores[labels == 0]
print(f"\nIste osobe (genuine):     prosjek {gen.mean():.3f}, std {gen.std():.3f}")
print(f"Različite osobe (impostor): prosjek {imp.mean():.3f}, std {imp.std():.3f}")

# Gruba provjera: koliko parova je točno pri jednostavnom pragu na sredini
thr = (gen.mean() + imp.mean()) / 2
acc = ((scores >= thr) == (labels == 1)).mean()
print(f"Točnost uz prag {thr:.3f}: {acc * 100:.1f} %")