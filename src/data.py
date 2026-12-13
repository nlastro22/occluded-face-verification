import json
from pathlib import Path

import numpy as np
from PIL import Image

SPLITS = {
    "train": [0, 1, 2, 3],
    "val": [4],
    "test": [5, 6, 7, 8, 9],
}

IMG_SIZE = 160
MARGIN = 0.25
CANON = np.array([[0.31, 0.40], [0.69, 0.40], [0.50, 0.58], [0.35, 0.76], [0.65, 0.76]])
FALLBACK_BOX = np.array([72.0, 68.0, 178.0, 192.0])


def ensure_lfw(data_home="data"):
    home = Path(data_home) / "lfw_home"
    if not (home / "pairs.txt").exists():
        from sklearn.datasets import fetch_lfw_pairs
        print("Preuzimam LFW...")
        fetch_lfw_pairs(subset="10_folds", data_home=data_home, resize=0.1)
    return home


def read_pairs(home):
    lines = (Path(home) / "pairs.txt").read_text().strip().splitlines()
    n_folds, n_per = map(int, lines[0].split())

    def path(name, idx):
        return f"{name}/{name}_{int(idx):04d}.jpg"

    pairs = []
    for i, line in enumerate(lines[1:]):
        p = line.split()
        if len(p) == 3:
            a, b, label = path(p[0], p[1]), path(p[0], p[2]), 1
        else:
            a, b, label = path(p[0], p[1]), path(p[2], p[3]), 0
        fold = i // (2 * n_per)
        pairs.append((a, b, label, fold))
    return pairs


def split_pairs(pairs, split):
    return [p for p in pairs if p[3] in SPLITS[split]]


def detect_landmarks(home, rel_paths, cache_file="data/landmarks.json", batch=32):
    cache_file = Path(cache_file)
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    todo = [p for p in dict.fromkeys(rel_paths) if p not in cache]
    if not todo:
        return cache

    from facenet_pytorch import MTCNN
    from tqdm import tqdm

    mtcnn = MTCNN(keep_all=True, device="cpu")
    for s in tqdm(range(0, len(todo), batch), desc="Detekcija lica"):
        chunk = todo[s:s + batch]
        imgs = [Image.open(Path(home) / "lfw_funneled" / p).convert("RGB") for p in chunk]
        boxes, probs, points = mtcnn.detect(imgs, landmarks=True)
        for p, img, bx, pt in zip(chunk, imgs, boxes, points):
            if bx is None:
                cache[p] = None
                continue
            bx = np.asarray(bx, dtype=float).reshape(-1, 4)
            pt = np.asarray(pt, dtype=float).reshape(-1, 5, 2)
            center = np.array(img.size) / 2
            box_centers = (bx[:, :2] + bx[:, 2:]) / 2
            i = int(np.argmin(np.linalg.norm(box_centers - center, axis=1)))
            cache[p] = {"box": bx[i].tolist(), "lm": pt[i].tolist()}

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(cache))
    return cache


def crop_aligned(img, det, size=IMG_SIZE, margin=MARGIN):
    if det is None:
        box = FALLBACK_BOX
        w, h = box[2] - box[0], box[3] - box[1]
        lm = box[:2] + CANON * [w, h]
    else:
        box, lm = np.array(det["box"]), np.array(det["lm"])

    x1, y1, x2, y2 = box
    side = round(max(x2 - x1, y2 - y1) * (1 + margin))
    left = round((x1 + x2) / 2 - side / 2)
    top = round((y1 + y2) / 2 - side / 2)

    crop = img.crop((left, top, left + side, top + side)).resize((size, size), Image.BILINEAR)
    lm = (lm - [left, top]) * size / side
    return np.asarray(crop, dtype=np.uint8), lm.astype(np.float32)


def load_face(home, rel_path, cache):
    img = Image.open(Path(home) / "lfw_funneled" / rel_path).convert("RGB")
    return crop_aligned(img, cache.get(rel_path))

def load_split(home, pairs, cache):
    imgs_a, imgs_b, lms_a, lms_b, labels = [], [], [], [], []
    for a, b, label, _ in pairs:
        img_a, lm_a = load_face(home, a, cache)
        img_b, lm_b = load_face(home, b, cache)
        imgs_a.append(img_a)
        imgs_b.append(img_b)
        lms_a.append(lm_a)
        lms_b.append(lm_b)
        labels.append(label)
    return np.stack(imgs_a), np.stack(imgs_b), np.stack(lms_a), np.stack(lms_b), np.array(labels)