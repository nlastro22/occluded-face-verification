
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.masking import embed_masked
from src.metrics import eer, tar_at_far
from src.model import load_facenet, similarity
from src.occlusion import occlude_set

CONDS = ["none", "surgical_mask", "sunglasses", "scarf", "rect_top_20", "rect_center_20",
         "rect_bottom_30", "rect_left_30", "rect_right_30"]

VARIANTS = {
    "osnovna":     (False, 1, 160),
    "feat p1":     (True, 1, 160),
    "feat p4":     (True, 4, 160),
    "osnovna@224": (False, 1, 224),
    "feat@224 p1": (True, 1, 224),
    "feat@224 p4": (True, 4, 224),
}

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")
model = load_facenet()

imgs_a, imgs_b, _, lms_b, labels = load_split(home, split_pairs(pairs, "val"), cache)

eers = {v: [] for v in VARIANTS}
print("EER po uvjetu (VAL)")
print(f"{'uvjet':16s}" + "".join(f"{v:>13s}" for v in VARIANTS))
for cond in CONDS:
    t = time.time()
    occ_b, masks = occlude_set(imgs_b, lms_b, cond, "val")
    line = f"{cond:16s}"
    for v, (use_mask, power, size) in VARIANTS.items():
        m = masks if use_mask else np.zeros_like(masks)
        s = similarity(embed_masked(model, imgs_a, m, "feat", power, size),
                       embed_masked(model, occ_b, m, "feat", power, size))
        e = eer(s, labels)[0]
        if cond != "none":
            eers[v].append(e)
        line += f"{e * 100:12.2f}%"
    print(line + f"   ({time.time() - t:.0f} s)")

print(f"\n{'prosjek (bez none)':16s}" + "".join(f"{np.mean(eers[v]) * 100:12.2f}%" for v in VARIANTS))