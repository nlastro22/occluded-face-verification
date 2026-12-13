import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)) 

from src.data import ensure_lfw, read_pairs, split_pairs

home = ensure_lfw("data")
pairs = read_pairs(home)
print(f"Ukupno parova: {len(pairs)}")

for split in ["train", "val", "test"]:
    p = split_pairs(pairs, split)
    iste = sum(x[2] for x in p)
    print(f"{split:5s}: {len(p)} parova ({iste} iste osobe, {len(p) - iste} različite)")

print("Primjer para:", pairs[0])

osobe = lambda ps: {x[0].split("/")[0] for x in ps} | {x[1].split("/")[0] for x in ps}
zajednicke = osobe(split_pairs(pairs, "train")) & osobe(split_pairs(pairs, "test"))
print("Osoba u treningu I testu:", len(zajednicke), "(treba biti 0)")