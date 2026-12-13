from pathlib import Path

SPLITS = {
    "train": [0, 1, 2, 3],
    "val":   [4],
    "test":  [5, 6, 7, 8, 9],
}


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