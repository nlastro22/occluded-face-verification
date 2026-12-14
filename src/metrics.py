import numpy as np


def _split(scores, labels):
    scores, labels = np.asarray(scores, dtype=float), np.asarray(labels)
    return scores[labels == 1], scores[labels == 0]


def far_frr(scores, labels, thr):
    # Odluka: "ista osoba" ako je sličnost >= thr
    # FAR = udio impostor parova koje sustav pogrešno PRIHVATI
    # FRR = udio genuine parova koje sustav pogrešno ODBIJE
    gen, imp = _split(scores, labels)
    return float((imp >= thr).mean()), float((gen < thr).mean())


def roc_curve(scores, labels):
    # FAR i FRR za svaki mogući prag odjednom.
    # Pragovi su sve sličnosti iz skupa (rastuće) + beskonačno na kraju (sve odbij).
    gen, imp = _split(scores, labels)
    thrs = np.append(np.unique(np.concatenate([gen, imp])), np.inf)
    gen_s, imp_s = np.sort(gen), np.sort(imp)
    far = 1 - np.searchsorted(imp_s, thrs, side="left") / len(imp_s)
    frr = np.searchsorted(gen_s, thrs, side="left") / len(gen_s)
    return thrs, far, frr


def eer(scores, labels):
    # EER = točka u kojoj je FAR = FRR. Vraća (eer, prag).
    thrs, far, frr = roc_curve(scores, labels)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2), float(thrs[i])


def threshold_at_far(scores, labels, target_far):
    # Najniži prag kojemu je FAR <= target_far (najniži = najviše prihvaćenih genuine parova)
    thrs, far, _ = roc_curve(scores, labels)
    return float(thrs[np.argmax(far <= target_far)])


def tar_at_far(scores, labels, target_far):
    # TAR = 1 - FRR, uz prag odabran tako da FAR ne prijeđe target_far. Vraća (tar, prag).
    thr = threshold_at_far(scores, labels, target_far)
    _, frr = far_frr(scores, labels, thr)
    return 1 - frr, thr