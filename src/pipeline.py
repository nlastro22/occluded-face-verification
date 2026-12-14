
import pickle

import numpy as np
import torch

from src.masking import features, head, visible_weights
from src.model import preprocess


def load_detector(path="results/detector.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def fmaps(model, imgs, batch=64):
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            out.append(features(model, preprocess(imgs[s:s + batch])))
    return torch.cat(out)


def pair_scores(model, fa, fb, masks=None):
    with torch.no_grad():
        if masks is None:
            w = torch.ones(len(fa), *fa.shape[2:])
        else:
            w = visible_weights(masks, fa.shape[2:])
        return (head(model, fa, w) * head(model, fb, w)).sum(1).numpy()


def overlay(img, mask, color=(255, 0, 0), alpha=0.45):
    # slika s maskom obojenom preko (za prikaz)
    out = img.astype(float).copy()
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(color)
    return out.astype(np.uint8)