import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.model import preprocess

EARLY_LAYERS = ["conv2d_1a", "conv2d_2a", "conv2d_2b", "maxpool_3a",
                "conv2d_3b", "conv2d_4a", "conv2d_4b", "repeat_1"]
GRID = 17


def patch_features(model, imgs, batch=64, device="cpu"):
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            x = preprocess(imgs[s:s + batch]).to(device)
            for name in EARLY_LAYERS:
                x = getattr(model, name)(x)
            out.append(x.permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def mask_to_grid(masks):
    m = torch.from_numpy(np.ascontiguousarray(masks)).float().unsqueeze(1)
    return F.adaptive_avg_pool2d(m, GRID).squeeze(1).numpy()


class OcclusionDetector:
    def __init__(self, C=1.0):
        self.clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=300))

    def fit(self, feats, grid_targets, per_image=100, seed=0):
        rng = np.random.default_rng(seed)
        n = len(feats)
        idx = np.stack([rng.choice(GRID * GRID, per_image, replace=False) for _ in range(n)])
        X = feats.reshape(n, -1, feats.shape[-1])[np.arange(n)[:, None], idx].reshape(-1, feats.shape[-1])
        y = grid_targets.reshape(n, -1)[np.arange(n)[:, None], idx].reshape(-1) > 0.5
        self.clf.fit(X, y)
        return self

    def predict_grid(self, feats):
        n = len(feats)
        p = self.clf.predict_proba(feats.reshape(-1, feats.shape[-1]))[:, 1]
        return p.reshape(n, GRID, GRID)

    def predict_mask(self, model, imgs, thr=0.5):
        prob = torch.from_numpy(self.predict_grid(patch_features(model, imgs))).float().unsqueeze(1)
        size = imgs.shape[1:3]
        prob = F.interpolate(prob, size=size, mode="bilinear", align_corners=False).squeeze(1)
        return prob.numpy() > thr


def iou(pred, true):
    inter = (pred & true).sum(axis=(1, 2))
    union = (pred | true).sum(axis=(1, 2))
    return np.where(union == 0, 1.0, inter / np.maximum(union, 1))