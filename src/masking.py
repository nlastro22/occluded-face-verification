import numpy as np
import torch
import torch.nn.functional as F

from src.model import preprocess

MODES = ["input", "feat", "input+feat"]


def features(model, x):
    for name in ["conv2d_1a", "conv2d_2a", "conv2d_2b", "maxpool_3a", "conv2d_3b",
                 "conv2d_4a", "conv2d_4b", "repeat_1", "mixed_6a", "repeat_2",
                 "mixed_7a", "repeat_3", "block8"]:
        x = getattr(model, name)(x)
    return x


def head(model, fmap, weights):
    w = weights.unsqueeze(1)                                      # (N, 1, h, w)
    pooled = (fmap * w).sum(dim=(2, 3)) / w.sum(dim=(2, 3)).clamp_min(1e-6)
    e = model.last_bn(model.last_linear(pooled))
    return F.normalize(e, dim=1)


def visible_weights(masks, size, power=1.0):
    m = torch.from_numpy(np.ascontiguousarray(masks)).float().unsqueeze(1)
    vis = (1 - F.adaptive_avg_pool2d(m, size).squeeze(1)) ** power
    # Ako je zaklonjeno baš sve, vrati se na obično usrednjavanje
    empty = vis.sum(dim=(1, 2)) < 1e-6
    vis[empty] = 1.0
    return vis


def embed_masked(model, imgs, masks, mode="feat", power=1.0, size=160, batch=64, device="cpu"):
    if mode not in MODES:
        raise ValueError(f"Nepoznat način: {mode}")
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            x = preprocess(imgs[s:s + batch]).to(device)
            m = masks[s:s + batch]
            if "input" in mode:
                x = x * torch.from_numpy(~m).to(device).unsqueeze(1)
            if size != x.shape[-1]:
                x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            fmap = features(model, x)
            if "feat" in mode:
                w = visible_weights(m, fmap.shape[2:], power).to(device)
            else:
                w = torch.ones(fmap.shape[0], *fmap.shape[2:], device=device)
            out.append(head(model, fmap, w).cpu().numpy())
    return np.concatenate(out).astype(np.float32)