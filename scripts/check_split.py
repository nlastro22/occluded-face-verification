import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.occlusion import all_conditions, occlude_set

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")

val_pairs = split_pairs(pairs, "val")
t = time.time()
imgs_a, imgs_b, lms_a, lms_b, labels = load_split(home, val_pairs, cache)
print(f"Učitano za {time.time() - t:.1f} s")
print("imgs_a:", imgs_a.shape, imgs_a.dtype)
print("lms_b:", lms_b.shape)
print("labels:", labels.shape, "iste osobe:", labels.sum())

out1, mask1 = occlude_set(imgs_b, lms_b, "surgical_mask", "val")
out2, mask2 = occlude_set(imgs_b, lms_b, "surgical_mask", "val")
print("Zaklonjene slike:", out1.shape, "maske:", mask1.shape, mask1.dtype)
print("Ponovljivo:", np.array_equal(out1, out2) and np.array_equal(mask1, mask2))

print("\nProsječna pokrivenost slike po uvjetu (VAL):")
for cond in all_conditions():
    _, masks = occlude_set(imgs_b, lms_b, cond, "val")
    print(f"  {cond:16s} {masks.mean() * 100:5.1f} %")