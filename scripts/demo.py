import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.data import crop_aligned, detect_landmarks, ensure_lfw, load_face, read_pairs, split_pairs
from src.model import load_facenet
from src.occlusion import all_conditions, apply_occlusion
from src.pipeline import fmaps, load_detector, overlay, pair_scores

THR = {"osnovna": 0.365, "feat+detektor": 0.368}

ap = argparse.ArgumentParser()
ap.add_argument("--slika1", help="putanja do prve slike (referentna, bez zaklona)")
ap.add_argument("--slika2", help="putanja do druge slike (na nju ide zaklon)")
ap.add_argument("--par", type=int, default=0, help="redni broj para iz TEST skupa (0-2999)")
ap.add_argument("--zaklon", default="surgical_mask", choices=all_conditions())
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


def face_from_file(path):
    from facenet_pytorch import MTCNN
    img = Image.open(path).convert("RGB")
    boxes, _, points = MTCNN(keep_all=True).detect(img, landmarks=True)
    if boxes is None:
        sys.exit(f"Na slici {path} nije pronađeno lice.")
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    points = np.asarray(points, dtype=float).reshape(-1, 5, 2)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    i = int(np.argmin(np.linalg.norm(centers - np.array(img.size) / 2, axis=1)))
    return crop_aligned(img, {"box": boxes[i].tolist(), "lm": points[i].tolist()})


if args.slika1 and args.slika2:
    (img_a, _), (img_b, lm_b) = face_from_file(args.slika1), face_from_file(args.slika2)
    label, names = None, (Path(args.slika1).name, Path(args.slika2).name)
else:
    home = ensure_lfw("data")
    pairs = split_pairs(read_pairs(home), "test")
    a, b, label, _ = pairs[args.par]
    cache = detect_landmarks(home, [a, b], "data/landmarks.json")
    (img_a, _), (img_b, lm_b) = load_face(home, a, cache), load_face(home, b, cache)
    names = (Path(a).stem, Path(b).stem)

img_a = img_a.copy()  
occ, true_mask = apply_occlusion(img_b, lm_b, args.zaklon, np.random.default_rng(args.seed))

model = load_facenet()
det = load_detector()
pred = det.predict_mask(model, occ[None])
fa, fb = fmaps(model, img_a[None]), fmaps(model, occ[None])
s = {"osnovna": pair_scores(model, fa, fb)[0],
     "feat+detektor": pair_scores(model, fa, fb, pred)[0]}

print(f"\nSlika A: {names[0]}\nSlika B: {names[1]}  (zaklon: {args.zaklon}, "
      f"pokriva {true_mask.mean() * 100:.1f} % slike, detektor označio {pred.mean() * 100:.1f} %)")
if label is not None:
    print("Točan odgovor:", "ISTA osoba" if label == 1 else "RAZLIČITE osobe")
for m in s:
    odluka = "ISTA osoba" if s[m] >= THR[m] else "RAZLIČITE osobe"
    print(f"  {m:14s} sličnost {s[m]:.3f} (prag {THR[m]:.3f}) -> {odluka}")

fig, ax = plt.subplots(1, 3, figsize=(8, 3))
for a_, im, t in zip(ax, [img_a, occ, overlay(occ, pred[0])],
                     ["A (referentna)", f"B ({args.zaklon})", "maska detektora"]):
    a_.imshow(im)
    a_.set_title(t, fontsize=9)
    a_.axis("off")
fig.suptitle("  |  ".join(f"{m}: {s[m]:.2f}" for m in s), fontsize=9)
fig.tight_layout()
Path("results").mkdir(exist_ok=True)
fig.savefig("results/demo.png", dpi=110)
print("Spremljeno: results/demo.png")