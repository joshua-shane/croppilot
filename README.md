<div align="center">

# 🌱 CropPilot

**Crop recommendation + yield prediction decision-support system**

Soil & weather in → best crops out → expected yield → total harvest (t / quintals / kg) → fertilizer guidance — with SHAP explanations.

![Tests](https://img.shields.io/badge/tests-33%20passing-brightgreen?logo=pytest)
![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-lightgrey)
![Models](https://img.shields.io/badge/best_model-RandomForest%2099.5%25%20F1-orange)

*Public Kaggle data only · no real farmer data · advisory system — validate recommendations with local agriculture services.*

</div>

---

## Problem statement

Smallholder farmers choose crops by habit and guess work. Two decisions dominate
their season's outcome: **what to plant** given soil and climate, and **how much
to expect** from it. CropPilot answers both from data:

1. **Classify** the most suitable crop from 7 soil/weather features (22 classes).
2. **Regress** expected yield (tonnes/hectare) from crop + soil + weather + region.
3. **Chain** them: recommended crop → yield → total harvest for the farm's area,
   reported in the units farmers actually use (tonnes, quintals, kg).
4. Optionally suggest **fertilizer** baselines and explain every answer with **SHAP**.

## Dataset sources (public, downloaded via `kagglehub`, never committed)

| Dataset | Used for | Size | Notes |
|---|---|---|---|
| [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset) | classification | 2,200 × 8 | 22 balanced classes, 0 nulls |
| [Agriculture Crop Production In India](https://www.kaggle.com/datasets/asishpandey/crop-production-in-india) | yield regression + fertilizer | ~98k rows | state, season, crop, NPK, pH, weather, area, production |

```bash
python -m src.data.download   # anonymous, no Kaggle key needed
```

**Data-quality handling:** the production source contains impossible yields
(max 9,801 t/ha — reporting errors; skew 246). The loader enforces the
`yield = production/area` arithmetic invariant; the regression module clips to
≤100 t/ha (0.1% of rows, above the 99.9th percentile) and trains on
`log1p(yield)`, reporting metrics back in t/ha.

## Architecture

```mermaid
flowchart LR
  KAG[(Kaggle datasets)] --> DL[src/data/download.py]
  DL --> LD[src/data/loaders.py<br/>schema + invariant cleaning]
  LD --> PP[src/features/preprocessing.py<br/>Pipelines: scale + one-hot<br/>stratified / group splits]
  PP --> CLS[src/models/classify.py<br/>LR · RF · XGB · Stack]
  PP --> REG[src/models/regress.py<br/>LR · RF · XGB, log-target]
  CLS --> CH[src/models/chain.py<br/>recommend → yield → harvest]
  REG --> CH
  CLS --> EX[src/models/explain.py SHAP]
  REG --> EX
  EX --> CH
  CH --> API[src/api FastAPI]
  CH --> UI[src/app Streamlit]
```

## Approach

- **Leakage control** — every transform lives inside a sklearn `Pipeline`;
  the regression split is a `GroupShuffleSplit` over (state, crop, season) so
  no group appears in train and test; the scaler-fit-on-train-only property is
  asserted by a dedicated test.
- **Reproducibility** — one `SEED=42` in `src/config.py` feeds every model,
  split and CV fold; identical seeds produce bit-identical predictions (tested).
- **Cross-dataset honesty** — the two datasets share only 11 of 22 crop names.
  Matched crops use the yield model; the rest fall back to the (state, season)
  **median yield, explicitly flagged** `method="regional_median"` — no silent
  wrong-crop predictions.
- **MLOps** — joblib artifacts, guarded MLflow experiment tracking, Docker,
  CI with lint + tests + a training smoke gate.

## Results

### Crop recommendation (test split, 5-fold stratified CV)

| Model | Accuracy | Macro-F1 | CV accuracy (±std) |
|---|---|---|---|
| Logistic Regression | 0.973 | 0.973 | 0.968 ±0.007 |
| **Random Forest** | **0.9955** | **0.9955** | 0.993 ±0.005 |
| XGBoost | 0.989 | 0.988 | 0.989 ±0.004 |
| Stacked Ensemble | 0.9955 | 0.9955 | **0.995 ±0.003** |

### Yield prediction (t/ha, log-target, 19.6k held-out rows)

| Model | RMSE | MAE | R² |
|---|---|---|---|
| **Linear Regression** | **4.68** | 1.76 | **0.533** |
| Random Forest | 5.11 | 1.73 | 0.442 |
| XGBoost | 5.05 | **1.68** | 0.457 |

Honest finding: after the log transform the target is largely additive, so the
linear model wins on tail-sensitive RMSE while XGBoost wins on MAE — a good
example of choosing metrics before models.

## Sample output (real API response)

```json
{
  "recommended_crops": [{"crop": "rice", "probability": 0.937}, {"crop": "jute", "probability": 0.06}],
  "chosen_crop": "rice",
  "yield": {"crop": "rice", "yield_t_per_ha": 3.272, "method": "model"},
  "harvest": {"tonnes": 8.18, "quintals": 81.8, "kg": 8180.0, "area_ha": 2.5},
  "fertilizer": {"N_kg_ha": 80.0, "P_kg_ha": 40.0, "K_kg_ha": 40.0, "target_pH": 5.5},
  "explanation": [
    {"feature": "num__rainfall",  "impact": 0.291, "direction": "supports"},
    {"feature": "num__N",         "impact": 0.175, "direction": "supports"},
    {"feature": "num__humidity",  "impact": 0.159, "direction": "supports"}
  ]
}
```

## App screenshots

Run `streamlit run src/app/streamlit_app.py` — the UI shows: input sliders
(soil NPK/pH, weather, area/state/season), a top-3 probability bar chart,
harvest metrics in t/quintals/kg, the SHAP feature list, and the fertilizer
table. *(Screenshots land here once the app is hosted; sample JSON above is a
live response.)*

## Install & run

### Local

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data.download                           # fetch Kaggle CSVs (anonymous)
python -m pytest tests -q                             # 33 tests
# train artifacts into models/
python - <<'EOF'
from sklearn.model_selection import train_test_split
from src import config
from src.data.loaders import load_classification, load_regression
from src.models.classify import encode_labels, train_and_compare
from src.models.regress import plausible_mask, train_and_evaluate
from src.features.preprocessing import split_regression
df = load_classification(); X = df[config.CLASS_FEATURES]
le, y = encode_labels(df[config.LABEL])
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
train_and_compare(Xtr, ytr, Xte, yte, list(le.classes_), "models", use_mlflow=False)
reg = load_regression(); clean = reg[plausible_mask(reg)]
R1, R2, r1, r2 = split_regression(clean)
train_and_evaluate(R1, r1, R2, r2, "models", use_mlflow=False)
EOF
uvicorn src.api.main:app --port 8000                  # API (set CROPPLOT_AUTOSTART=1)
streamlit run src/app/streamlit_app.py                # UI
```

### Docker

```bash
docker build -t croppilot .
docker run -p 8000:8000 croppilot                     # API on :8000
```

### CI

GitHub Actions runs ruff, the Kaggle fetch, all 33 tests, and a training
smoke gate (`best_accuracy > 0.9`) on every push.

## Project layout

```
croppilot/
├── src/
│   ├── config.py                 # SEED, paths, schemas, unit constants
│   ├── data/{download,loaders}.py
│   ├── features/preprocessing.py # Pipelines + leakage-safe splits
│   ├── models/{classify,regress,explain,chain,metrics}.py
│   ├── api/main.py               # FastAPI: /recommend /predict-yield /advise
│   └── app/streamlit_app.py
├── notebooks/01_eda.ipynb
├── tests/                        # 33 tests: data, features, models, chain, api
├── Dockerfile · requirements.txt · pyproject.toml
└── .github/workflows/ci.yml
```

## Limitations

- Yield data is **state/season-aggregated**, not field-level; R² ≈ 0.53 reflects
  that — management practices and micro-climate are unobserved.
- Only 11 of 22 recommended crops exist in the yield dataset; the others get a
  clearly-flagged regional-median estimate, not a modelled one.
- The recommendation dataset is synthetic-friendly but idealised (2,200 rows,
  clean boundaries); real soils are messier.
- Advisory only: no market prices, irrigation constraints, or policy inputs.

## Future work

- Field-level yield data (district × year panels) + temporal validation splits.
- Price & revenue forecasting to rank crops by expected margin, not just yield.
- Rainfall forecast integration (IMD public APIs) for the season input.
- Model monitoring: drift checks on inputs + scheduled retraining with MLflow.
- Multilingual farmer-facing UI with voice input.

## License

MIT — see [LICENSE](LICENSE).
