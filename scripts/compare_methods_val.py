
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.masking import MODES, embed_masked
from src.metrics import eer, tar_at_far
from src.model import embed, load_facenet, similarity
from src.occlusion import occlude_set

CONDS = ["surgical_mask", "sunglasses", "scarf", "rect_top_20", "rect_center_20",
         "rect_bottom_30", "rect_left_30", "rect_right_30"]

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")
model = load_facenet()

imgs_a, imgs_b, _, lms_b, labels = load_split(home, split_pairs(pairs, "val"), cache)
emb_a = embed(model, imgs_a)

methods = ["osnovna"] + MODES
eers = {m: [] for m in methods}
print(f"{'uvjet':16s}" + "".join(f"{m:>22s}" for m in methods))
print(f"{'':16s}" + "".join(f"{'EER / TAR@1%':>22s}" for _ in methods))
for cond in CONDS:
    t = time.time()
    occ_b, masks = occlude_set(imgs_b, lms_b, cond, "val")
    line = f"{cond:16s}"
    for m in methods:
        if m == "osnovna":
            s = similarity(emb_a, embed(model, occ_b))
        else:
            s = similarity(embed_masked(model, imgs_a, masks, m),
                           embed_masked(model, occ_b, masks, m))
        e = eer(s, labels)[0]
        eers[m].append(e)
        line += f"{e * 100:12.2f}% / {tar_at_far(s, labels, 0.01)[0] * 100:6.2f}%"
    print(line + f"   ({time.time() - t:.0f} s)")

print(f"\n{'prosjek EER':16s}" + "".join(f"{np.mean(eers[m]) * 100:21.2f}%" for m in methods))