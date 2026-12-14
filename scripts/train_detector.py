
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.data import detect_landmarks, ensure_lfw, load_split, read_pairs, split_pairs
from src.detector import OcclusionDetector, iou, mask_to_grid, patch_features
from src.masking import embed_masked
from src.metrics import eer
from src.model import embed, load_facenet, similarity
from src.occlusion import all_conditions, occlude_set

SEED = 0
N_TRAIN = 1500
VAL_CONDS = ["none", "surgical_mask", "sunglasses", "eyeglasses", "scarf", "rect_top_20",
             "rect_center_20", "rect_bottom_30", "rect_left_30", "rect_right_30"]

home = ensure_lfw("data")
pairs = read_pairs(home)
paths = list(dict.fromkeys(x for p in pairs for x in p[:2]))
cache = detect_landmarks(home, paths, "data/landmarks.json")
model = load_facenet()

t = time.time()
_, tr_b, _, tr_lms, _ = load_split(home, split_pairs(pairs, "train"), cache)
rng = np.random.default_rng(SEED)
pick = rng.choice(len(tr_b), N_TRAIN, replace=False)
conds = all_conditions()
cond_of = rng.integers(len(conds), size=N_TRAIN)

imgs, masks = np.empty((N_TRAIN, 160, 160, 3), np.uint8), np.empty((N_TRAIN, 160, 160), bool)
for c in range(len(conds)):
    sel = np.where(cond_of == c)[0]
    if len(sel):
        imgs[sel], masks[sel] = occlude_set(tr_b[pick[sel]], tr_lms[pick[sel]], conds[c], "train", seed=SEED)

feats = patch_features(model, imgs)
det = OcclusionDetector().fit(feats, mask_to_grid(masks), seed=SEED)
del feats
Path("results").mkdir(exist_ok=True)
with open("results/detector.pkl", "wb") as f:
    pickle.dump(det, f)
print(f"Detektor naučen na {N_TRAIN} TRAIN slika ({time.time() - t:.0f} s), spremljen: results/detector.pkl\n")

va_a, va_b, _, va_lms, labels = load_split(home, split_pairs(pairs, "val"), cache)
emb_a = embed(model, va_a)

print(f"{'uvjet':16s} {'IoU':>6s} {'osnovna':>9s} {'feat+oracle':>12s} {'feat+detektor':>14s}")
for cond in VAL_CONDS:
    occ_b, true_m = occlude_set(va_b, va_lms, cond, "val", seed=SEED)
    pred_m = det.predict_mask(model, occ_b)
    base = eer(similarity(emb_a, embed(model, occ_b)), labels)[0]
    res = []
    for m in (true_m, pred_m):
        s = similarity(embed_masked(model, va_a, m, "feat"), embed_masked(model, occ_b, m, "feat"))
        res.append(eer(s, labels)[0])
    print(f"{cond:16s} {iou(pred_m, true_m).mean():6.2f} {base * 100:8.2f}% {res[0] * 100:11.2f}% {res[1] * 100:13.2f}%")