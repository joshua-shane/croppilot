"""Generate notebooks/01_eda.ipynb programmatically (kept in repo as source).

Run: python -m notebooks.build_eda   (or execute the notebook in Jupyter)
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

CELLS: list[tuple[str, str]] = [
    (
        "md",
        "# CropPilot — Exploratory Data Analysis\n\n"
        "Two public Kaggle datasets: **crop recommendation** (classification, 22 crops) and "
        "**Indian crop production** (regression target = yield t/ha). This notebook covers "
        "missing values, class balance, distributions, correlations, and yield structure.\n\n"
        "**Reproducibility:** all randomness uses `src.config.SEED`.",
    ),
    (
        "code",
        "import pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns\n"
        "from src import config\n"
        "from src.data.loaders import load_classification, load_regression\n"
        "np.random.seed(config.SEED); pd.set_option('display.max_columns', 30)\n"
        "cls = load_classification(); reg = load_regression()\n"
        "print('classification', cls.shape, '| regression', reg.shape)",
    ),
    ("md", "## 1. Missing values & dtypes"),
    (
        "code",
        "(cls.isna().sum().rename('classification nulls').to_frame()\n"
        " .join(reg.isna().sum().rename('regression nulls')))",
    ),
    ("code", "cls.describe().T"),
    (
        "md",
        "## 2. Class balance (22 crops)\n\n"
        "Near-perfect balance means accuracy is a fair headline metric, but we still "
        "report **macro-F1** to stay honest if it shifts.",
    ),
    (
        "code",
        "ax = cls[config.LABEL].value_counts().plot.bar(figsize=(12,4), color='#2a9d8f')\n"
        "ax.set_title('Crop class counts'); ax.set_ylabel('samples'); plt.xticks(rotation=45, ha='right'); plt.tight_layout()",
    ),
    ("md", "## 3. Feature distributions"),
    (
        "code",
        "cls[config.CLASS_FEATURES].hist(figsize=(12,8), bins=30, edgecolor='black')\n"
        "plt.suptitle('Soil & weather feature distributions', y=1.0); plt.tight_layout()",
    ),
    (
        "md",
        "## 4. Correlation matrix\n\n"
        "Features are near-orthogonal (max |r| low), so linear models are viable and "
        "multicollinearity is not a concern for the classifier.",
    ),
    (
        "code",
        "cm = cls[config.CLASS_FEATURES].corr()\n"
        "sns.heatmap(cm, annot=True, fmt='.2f', cmap='coolwarm', center=0, vmin=-1, vmax=1)\n"
        "plt.title('Feature correlations'); plt.tight_layout()",
    ),
    (
        "md",
        "## 5. Feature behaviour per crop (sample)\n\n"
        "Shows the separability the classifier exploits — e.g. rainfall vs. rice/apples.",
    ),
    (
        "code",
        "top = cls[config.LABEL].value_counts().head(6).index.tolist()\n"
        "sub = cls[cls[config.LABEL].isin(top)]\n"
        "sns.boxplot(data=sub, x='rainfall', y=config.LABEL, hue=config.LABEL, legend=False, palette='Set2')\n"
        "plt.title('Rainfall distribution by crop (top 6)'); plt.tight_layout()",
    ),
    ("md", "## 6. Regression: yield structure"),
    ("code", "reg[config.YIELD_TARGET].describe().to_frame('yield_t_per_ha')"),
    (
        "code",
        "sns.histplot(reg[config.YIELD_TARGET], bins=50, kde=True, color='#e76f51')\n"
        "plt.title('Yield (t/ha) distribution — right-skewed, log-target candidate'); plt.tight_layout()",
    ),
    (
        "code",
        "(reg.groupby(config.REGION_COL)[config.YIELD_TARGET].mean()\n"
        "      .sort_values(ascending=False).head(15)\n"
        "      .plot.barh(figsize=(9,6), color='#264653'))\n"
        "plt.title('Mean yield by state (top 15)'); plt.tight_layout()",
    ),
    ("code", "reg.groupby(config.SEASON_COL)[config.YIELD_TARGET].describe()"),
    (
        "code",
        "sns.boxplot(data=reg, x=config.SEASON_COL, y=config.YIELD_TARGET, palette='Dark2')\n"
        "plt.title('Yield by season'); plt.tight_layout()",
    ),
    (
        "md",
        "## 7. Data-quality guard (already applied in the loader)\n\n"
        "The loader drops non-positive area/production and keeps only rows where the "
        "provided `Yield_ton_per_hec` matches `Production/Area` within 0.01. Here we "
        "confirm the invariant holds on the loaded frame.",
    ),
    (
        "code",
        "recomputed = reg[config.PRODUCTION_COL] / reg[config.AREA_COL]\n"
        "assert (recomputed - reg[config.YIELD_TARGET]).abs().max() <= 0.01\n"
        "'yield = production/area invariant holds ✓'",
    ),
    (
        "md",
        "## Takeaways for modelling\n\n"
        "- Classification: balanced 22-class, orthogonal numeric features → LR/RF/XGB/stack all reasonable.\n"
        "- Regression: skewed yield → evaluate on RMSE/MAE/R² and consider a log target.\n"
        "- Region+crop+season are strong signals → grouped split prevents leakage (see `src/features`).",
    ),
]


def build(dest: Path | None = None) -> Path:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in CELLS
    ]
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    out = dest or Path(__file__).resolve().parent / "01_eda.ipynb"
    nbf.write(nb, str(out))
    return out


if __name__ == "__main__":
    print("wrote", build())
