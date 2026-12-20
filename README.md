# CarSpotters

A Pokémon-Go-style game for cars: photograph a car in the wild, a computer-vision model
identifies the make and model, and it is added to your collection ("CarDex") with a rarity
tier based on how rare it is to spot.

> **Showcase repository.** A public, read-only snapshot of the source. Trained model weights,
> training data and internal planning notes are not included. See [License](#license).

<img src="docs/demo.gif" alt="CarSpotters demo: sign up, scan a Toyota Camry and a Ford Mustang, label an unrecognized AMC Gremlin, then view the CarDex" width="320">

Recorded from the app running locally: two cars the model recognizes, one it does not (which
goes to the "label it" flow), then the resulting CarDex. Photos are public-domain and CC0
images from Wikimedia Commons.

## Results

| | |
| --- | --- |
| Classifier | EfficientNet-B4, fine-tuned on ~300k images in 1,173 make/model classes |
| Accuracy | 87.0% top-1 on the Stanford Cars test split, 88.8% on VMMRdb |
| Catalog | Postgres, seeded from the NHTSA vPIC API: 53 makes, 2,458 models, 61,450 rows |
| Label alignment | Classifier labels matched to catalog entries for 69.3% of classes, up from 43.6% |

## What is in it

- **Computer vision** – Stanford Cars and VMMRdb merged through a label normalizer.
- **Label alignment** – maps classifier labels onto catalog entries, with brand-specific roll-ups for Lexus, BMW, Mercedes and Mazda.
- **Data harvester** – pulls only freely licensed images from Wikimedia Commons and records a provenance manifest for each.
- **Backend** – FastAPI: auth, identify, collection, and a feedback loop that queues unrecognized cars for labeling.
- **Frontend** – React + Vite PWA: capture, identify, rarity card, CarDex.

## Limits: model-year coverage

The classifier knows cars from roughly model years 1990–2016 and is strongest on 1995–2012.
Almost nothing newer is in the training data. It predicts make and model only, not the year:
a 2004 and a 2014 Honda Civic are the same class.

| Model years | Training images | Share |
|---|---:|---:|
| Before 1990 | 15,716 | 5.2% |
| 1990–1999 | 54,540 | 18.1% |
| 2000–2009 | 187,864 | 62.5% |
| 2010–2016 | 42,645 | 14.2% |
| 2017 and newer | 7 | 0.0% |

- **Sources:** Stanford Cars covers model years 1991–2012; VMMRdb covers mostly the 1950s through 2016.
- **Per class:** 894 of the 1,173 classes include cars from 2000 or later; the other 279 are pre-2000 only. Only 286 classes have any images from 2013–2016.
- **Newer cars** are either not recognized (and go to the "label it" flow) or matched to an older generation of the same nameplate. Models introduced after 2016, such as the Tesla Model 3, have no class.
- **Rarity catalog:** separate from the classifier, it covers model years 2000–2024. A recognized car whose model is not in the catalog gets its make's typical tier.

## Layout

| Path | What |
|---|---|
| `phase1/` | CV model: dataset prep, training and evaluation, label normalization, Wikimedia harvester |
| `phase2/` | Data layer: Postgres catalog from NHTSA vPIC, vehicle classification, rarity tiering, label alignment |
| `phase3/` | Backend: FastAPI API tying the model and catalog together |
| `web/` | Frontend: React + Vite PWA |
| `data/splits/classes.txt` | The classifier's class list |

## Running it

The code runs end to end, but the trained weights are not distributed. Train your own with
`phase1/train.py` (the Stanford Cars and VMMRdb datasets have their own license terms) and set
`CARSPOTTERS_CKPT` to the checkpoint. Requires Python 3.11+, Node 18+ and Docker Desktop.

```bash
python -m venv .venv
.venv/Scripts/activate           # Windows; source .venv/bin/activate on macOS/Linux
pip install -r requirements.txt
pip install -r phase3/requirements.txt

# Database and catalog seed (about 5 minutes)
cd phase2 && docker compose up -d && cd ..
python phase2/ingest.py
python phase2/classify_vehicles.py
python phase2/apply_tiers.py

# Backend (http://localhost:8000)
cd phase3 && python -m uvicorn main:app --host 0.0.0.0 --port 8000

# Frontend (http://localhost:5173)
cd web && npm install && npm run dev
```

Set `CARSPOTTERS_SECRET` to a real value before exposing the API anywhere.

## License

Copyright (c) 2026 Michael Zimmerman. All rights reserved. See [LICENSE](LICENSE).
