import numpy as np
from PIL import Image, ImageDraw

RECT_POSITIONS = ["top", "center", "bottom", "left", "right"]
RECT_AREAS = [10, 20, 30, 40]
NAMED_TYPES = ["surgical_mask", "sunglasses", "eyeglasses", "scarf"]
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}


def all_conditions():
    conds = ["none"] + NAMED_TYPES
    for pos in RECT_POSITIONS:
        for area in RECT_AREAS:
            conds.append(f"rect_{pos}_{area}")
    return conds


def face_geometry(lm):
    lm = np.asarray(lm, dtype=float).reshape(5, 2)
    eyes = lm[:2][np.argsort(lm[:2, 0])]
    mouth = lm[3:5][np.argsort(lm[3:5, 0])]
    eye_c = eyes.mean(axis=0)
    mouth_c = mouth.mean(axis=0)
    return {
        "eyes": eyes,
        "nose": lm[2],
        "eye_c": eye_c,
        "mouth_c": mouth_c,
        "cx": eye_c[0],
        "ed": max(np.linalg.norm(eyes[1] - eyes[0]), 1.0),
        "fh": max(mouth_c[1] - eye_c[1], 1.0),
    }


def make_texture(rng, h, w, base=None, kind=None):
    if base is None:
        base = rng.integers(0, 256, 3)
    base = np.asarray(base, dtype=float)
    if kind is None:
        kind = rng.choice(["solid", "noise", "smooth"])
    if kind == "solid":
        tex = np.broadcast_to(base, (h, w, 3)).astype(float)
    elif kind == "noise":
        tex = base + rng.normal(0, 20, (h, w, 3))
    else:
        small = rng.integers(0, 256, (max(h // 20, 2), max(w // 20, 2), 3)).astype(np.uint8)
        big = np.asarray(Image.fromarray(small).resize((w, h), Image.BICUBIC), dtype=float)
        tex = 0.5 * big + 0.5 * base
    return np.clip(tex, 0, 255).astype(np.uint8)


def draw_surgical_mask(draw, g, rng):
    cx, ed, fh = g["cx"], g["ed"], g["fh"]
    top = g["eye_c"][1] + rng.uniform(0.15, 0.30) * fh
    my = g["mouth_c"][1]
    bottom = my + 0.85 * fh
    xl = g["eyes"][0][0] - 0.60 * ed
    xr = g["eyes"][1][0] + 0.60 * ed
    polygon = [
        (xl, top + 0.15 * fh), (cx - 0.2 * ed, top), (cx, top - 0.05 * fh),
        (cx + 0.2 * ed, top), (xr, top + 0.15 * fh), (xr - 0.05 * ed, my + 0.35 * fh),
        (cx + 0.35 * ed, bottom), (cx, bottom + 0.05 * fh), (cx - 0.35 * ed, bottom),
        (xl + 0.05 * ed, my + 0.35 * fh),
    ]
    draw.polygon(polygon, fill=255)
    colors = [(170, 205, 235), (235, 235, 235), (30, 30, 35), (120, 160, 210)]
    return colors[rng.integers(len(colors))], "noise"


def draw_glasses(draw, g, rng, filled):
    ed = g["ed"]
    rx = rng.uniform(0.36, 0.44) * ed
    ry = rng.uniform(0.24, 0.32) * ed
    lw = max(2, int(round(0.06 * ed)))
    for ex, ey in g["eyes"]:
        box = [ex - rx, ey - ry, ex + rx, ey + ry]
        if filled:
            draw.ellipse(box, fill=255)
        else:
            draw.ellipse(box, outline=255, width=lw)
    (lx, ly), (rx2, ry2) = g["eyes"]
    draw.line([(lx + rx, ly), (rx2 - rx, ry2)], fill=255, width=lw)
    draw.line([(lx - rx, ly), (lx - rx - 0.6 * ed, ly)], fill=255, width=lw)
    draw.line([(rx2 + rx, ry2), (rx2 + rx + 0.6 * ed, ry2)], fill=255, width=lw)
    if filled:
        v = int(rng.integers(10, 45))
        return (v, v, v + 5), "noise"
    return tuple(int(c) for c in rng.integers(0, 120, 3)), "solid"


def draw_scarf(draw, g, rng, h):
    ed, fh = g["ed"], g["fh"]
    top = g["nose"][1] + rng.uniform(0.05, 0.25) * fh
    xl = g["eyes"][0][0] - 0.9 * ed
    xr = g["eyes"][1][0] + 0.9 * ed
    draw.polygon([(xl, top + 0.1 * fh), (g["cx"], top), (xr, top + 0.1 * fh), (xr, h), (xl, h)], fill=255)
    return None, "smooth"


def draw_rect(draw, g, rng, h, w, pos, area):
    side = np.sqrt(area * h * w)
    aspect = rng.uniform(0.75, 1.33)
    rw, rh = side * np.sqrt(aspect), side / np.sqrt(aspect)
    ed = g["ed"]
    anchors = {
        "top": g["eye_c"],
        "center": g["nose"],
        "bottom": g["mouth_c"],
        "left": np.array([g["eyes"][0][0] - 0.2 * ed, g["nose"][1]]),
        "right": np.array([g["eyes"][1][0] + 0.2 * ed, g["nose"][1]]),
    }
    c = anchors[pos] + rng.normal(0, 0.05 * side, 2)
    draw.rectangle([c[0] - rw / 2, c[1] - rh / 2, c[0] + rw / 2, c[1] + rh / 2], fill=255)
    return None, None


def apply_occlusion(img, lm, cond, rng):
    h, w = img.shape[:2]
    if cond == "none":
        return img.copy(), np.zeros((h, w), dtype=bool)

    g = face_geometry(lm)
    canvas = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(canvas)

    if cond == "surgical_mask":
        base, kind = draw_surgical_mask(draw, g, rng)
    elif cond == "sunglasses":
        base, kind = draw_glasses(draw, g, rng, filled=True)
    elif cond == "eyeglasses":
        base, kind = draw_glasses(draw, g, rng, filled=False)
    elif cond == "scarf":
        base, kind = draw_scarf(draw, g, rng, h)
    elif cond.startswith("rect_"):
        _, pos, area = cond.split("_")
        base, kind = draw_rect(draw, g, rng, h, w, pos, int(area) / 100)
    else:
        raise ValueError(f"Nepoznat zaklon: {cond}")

    mask = np.asarray(canvas) > 127
    tex = make_texture(rng, h, w, base=base, kind=kind)
    out = img.copy()
    out[mask] = tex[mask]
    return out, mask

def occlude_set(imgs, lms, cond, split, seed=0):
    cond_id = all_conditions().index(cond)
    outs, masks = [], []
    for i, (img, lm) in enumerate(zip(imgs, lms)):
        rng = np.random.default_rng([seed, SPLIT_IDS[split], cond_id, i])
        out, mask = apply_occlusion(img, lm, cond, rng)
        outs.append(out)
        masks.append(mask)
    return np.stack(outs), np.stack(masks)