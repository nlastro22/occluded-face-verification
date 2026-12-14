import numpy as np


def _split(scores, labels):
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    return scores[labels == 1], scores[labels == 0]


def far_frr(scores, labels, thr):
    gen, imp = _split(scores, labels)
    return float((imp >= thr).mean()), float((gen < thr).mean())


def roc_curve(scores, labels):
    gen, imp = _split(scores, labels)
    thrs = np.append(np.unique(np.concatenate([gen, imp])), np.inf)
    gen_s, imp_s = np.sort(gen), np.sort(imp)
    far = 1 - np.searchsorted(imp_s, thrs, side="left") / len(imp_s)
    frr = np.searchsorted(gen_s, thrs, side="left") / len(gen_s)
    return thrs, far, frr


def eer(scores, labels):
    thrs, far, frr = roc_curve(scores, labels)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thrs[i])


def threshold_at_far(scores, labels, target_far):
    thrs, far, _ = roc_curve(scores, labels)
    return float(thrs[np.argmax(far <= target_far)])


def tar_at_far(scores, labels, target_far):
    thr = threshold_at_far(scores, labels, target_far)
    _, frr = far_frr(scores, labels, thr)
    return 1 - frr, thr