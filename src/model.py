import numpy as np
import torch
import torch.nn.functional as F


def load_facenet(device="cpu"):
    from facenet_pytorch import InceptionResnetV1
    return InceptionResnetV1(pretrained="vggface2").eval().to(device)


def preprocess(imgs):
    # (N, 160, 160, 3) uint8  ->  (N, 3, 160, 160) float32, raspon otprilike -1..1
    x = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).float()
    return (x - 127.5) / 128.0


def embed(model, imgs, batch=64, device="cpu"):
    # (N, 160, 160, 3) uint8  ->  (N, 512) float32, svaki redak duljine 1
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), batch):
            x = preprocess(imgs[s:s + batch]).to(device)
            e = F.normalize(model(x), dim=1)
            out.append(e.cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def similarity(emb_a, emb_b):
    # kosinusna sličnost za svaki par (embeddinzi su već L2-normalizirani)
    return (emb_a * emb_b).sum(axis=1)