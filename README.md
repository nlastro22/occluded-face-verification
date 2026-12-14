# Verifikacija lica pri djelomičnom zaklanjanju

Projekt iz kolegija Biometrijski sustavi (tema 8). Istražuje se kako maske, naočale i
slučajni zakloni utječu na verifikaciju lica ("jesu li ove dvije slike ista osoba?")
te može li **maskiranje značajki** uz **automatski detektor zaklona** smanjiti pogreške.

- **Skup podataka:** LFW (Labeled Faces in the Wild), službeni protokol `pairs.txt`
  (6000 parova, 10 foldova s disjunktnim identitetima)
- **Model:** FaceNet (InceptionResnetV1, pretreniran na VGGFace2, `facenet-pytorch`), bez dodatnog treniranja
- **Osnovna metoda:** globalni embedding cijele slike, kosinusna sličnost
- **Prilagođena metoda:** zadnja prostorna mapa značajki (3×3) usrednjava se samo preko
  vidljivih polja; maska zaklona slike B primjenjuje se na obje slike para
- **Detektor zaklona:** logistička regresija na ranim značajkama FaceNeta (mapa 17×17)

## Podjela podataka

| skup | foldovi | parova | namjena |
|---|---|---|---|
| train | 0–3 | 2400 | učenje detektora zaklona |
| val | 4 | 600 | odabir varijante metode, pragovi odluke |
| test | 5–9 | 3000 | samo završna evaluacija |

Nijedna osoba se ne pojavljuje u dva skupa (`check_data.py` to provjerava).
Svi zakloni generiraju se ponovljivo (seed po skupu, uvjetu i slici).

## Instalacija

Potreban je **Python 3.11 ili 3.12** (torch 2.2 ne podržava 3.13+).

Windows (PowerShell):
```
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Linux:
```
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Ako pip javi grešku s hashom paketa: `pip cache purge`, pa `pip install --no-cache-dir -r requirements.txt`.

## Pokretanje

Sve skripte pokreću se iz korijena repozitorija, ovim redom. Vremena su za CPU.

| skripta | što radi | trajanje | izlaz |
|---|---|---|---|
| `scripts/check_data.py` | preuzima LFW, provjerava podjelu | nekoliko min (prvi put) | ispis |
| `scripts/check_faces.py` | detekcija lica i orijentira (MTCNN) | ~3–15 min (prvi put) | `data/landmarks.json`, `results/primjeri_lica.png` |
| `scripts/check_split.py` | provjera ponovljivosti i pokrivenosti zaklona | < 1 min | ispis |
| `scripts/show_occlusions.py` | primjeri zaklona | < 1 min | `results/primjeri_zaklona.png` |
| `scripts/check_embeddings.py` | provjera FaceNet embeddinga (VAL) | < 1 min | ispis |
| `scripts/check_metrics.py` | EER, TAR@FAR bez zaklona | ~2 min | `results/roc_none.png` |
| `scripts/run_baseline.py` | osnovna metoda, 25 uvjeta (TEST) | ~20 min | `results/baseline.csv` |
| `scripts/compare_methods_val.py` | usporedba varijanti maskiranja (VAL) | ~10 min | ispis |
| `scripts/tune_masking_val.py` | podešavanje maskiranja (VAL) | ~25 min | ispis |
| `scripts/train_detector.py` | učenje detektora (TRAIN), provjera (VAL) | ~10 min | `results/detector.pkl` |
| `scripts/run_final.py` | **završni eksperiment** (TEST) | ~30 min | `results/final.csv`, grafovi |
| `scripts/failure_cases.py` | tipični slučajevi neuspjeha (TEST) | ~5 min | `results/neuspjesi_*.png` |
| `scripts/demo.py` | demonstracija na jednom paru | < 1 min | `results/demo.png` |

Za samu reprodukciju glavnih rezultata dovoljni su `check_data`, `check_faces`,
`train_detector` i `run_final`.

### Demonstracija

```
python scripts/demo.py                                    # par 0 iz TEST skupa, kirurška maska
python scripts/demo.py --par 1600 --zaklon rect_center_30  # impostor par, zaklon u sredini
python scripts/demo.py --slika1 a.jpg --slika2 b.jpg --zaklon sunglasses   # vlastite slike
```

Ispisuje sličnost i odluku obiju metoda, a u `results/demo.png` sprema slike i masku detektora.
Mogući zakloni: `none`, `surgical_mask`, `sunglasses`, `eyeglasses`, `scarf`,
`rect_{top,center,bottom,left,right}_{10,20,30,40}`.

## Glavni rezultati (TEST, 3000 parova)

Prosjek preko 24 uvjeta sa zaklonom (prag = EER točka na VAL skupu bez zaklona):

| metoda | EER | TAR@FAR=1% | FRR uz fiksni prag |
|---|---|---|---|
| osnovna | 9.71 % | 67.87 % | 28.57 % |
| feat + prava maska | 9.16 % | 69.13 % | 23.25 % |
| **feat + detektor** | **9.18 %** | **69.10 %** | **23.80 %** |

Bez zaklona sve metode imaju EER 0.60 %.

- Prema 95 % bootstrap intervalima pouzdanosti, feat+detektor je **pouzdano bolji u 10 od 24
  uvjeta i ni u jednom pouzdano lošiji**.
- Najveći dobitak ima kod većih zaklona u sredini, na dnu i sa strana lica
  (npr. `rect_center_30`: 20.53 % → 18.40 % EER).
- Kod zaklona preko očiju metoda gotovo ne pomaže, jer FaceNet se najviše oslanja na to područje.
- Položaj zaklona važniji je od veličine: pravokutnik od 10 % preko očiju šteti više od kirurške maske (~25 %).

Detaljno po uvjetima: `results/final.csv`, `results/eer_polozaj_velicina.png`, `results/eer_vrsta_zaklona.png`.

## Ograničenja

- Zakloni su sintetički, a detektor uči i testira se na istom generatoru. Na stvarnim
  maskama i šalovima vjerojatno bi radio lošije.
- Detektor ne vidi tanke zaklone (dioptrijske naočale, IoU ≈ 0.02) zbog rezolucije mape 17×17.
- Maskiranje radi na mapi 3×3 čija polja "vide" gotovo cijelo lice, pa zaklon
  utječe i na vidljiva polja i dobitak je ograničen.
- TAR pri FAR = 0.1 % nepouzdan je na VAL skupu (300 impostor parova).

## Struktura

```
src/data.py         učitavanje LFW-a, podjela, detekcija i izrezivanje lica
src/occlusion.py    generator 25 uvjeta zaklona
src/model.py        FaceNet, predobrada, embeddinzi
src/metrics.py      FAR, FRR, EER, TAR@FAR, ROC
src/masking.py      prilagođena metoda (maskiranje značajki)
src/detector.py     detektor zaklona
src/pipeline.py     zajednički dijelovi cjevovoda (analiza neuspjeha, demo)
scripts/            provjere, eksperimenti, demonstracija
```

## Doprinos članova tima

- **Nika Laštro:** preuzimanje i podjela LFW-a, detekcija lica i orijentira, generator
  zaklona (`src/data.py`, `src/occlusion.py`, `scripts/check_*.py`, `scripts/show_occlusions.py`)
- **Andrej Jurišić:** konfiguracija okruženja, verifikacijski cjevovod i FaceNet embeddinzi,
  metrike (EER, TAR@FAR, FAR, FRR), osnovna i prilagođena metoda, detektor zaklona, eksperimenti,
  analiza neuspjeha i demonstracija (`src/model.py`, `src/metrics.py`, `src/masking.py`,
  `src/detector.py`, `src/pipeline.py`, ostale skripte)