# Landfit AI · 유휴부지 활용 추천 시스템

A map-based decision-support prototype for local governments considering public uses of idle or underutilized land.  
대학 수업 팀 프로젝트 · 2026

![Landfit AI dashboard from the project presentation](docs/dashboard.jpg)

## Overview

Landfit AI integrates parcel screening, suitability and regulatory-risk scores, machine-learning classification, and map visualization. Public-use options include agriculture, tourism, entrepreneurship, energy/environment, welfare, and conservation.

This is a prototype using **300 synthetic parcels in Dangjin**, not actual government land records. The project aims to illustrate how data and classification can support preliminary policy review.

## Pipeline

1. Generate synthetic parcel attributes (land condition, environmental factors, accessibility, and demand).
2. Derive suitability and regulatory-risk scores using rules.
3. Assign recommendation categories using rule-generated labels.
4. Train Random Forest and XGBoost classifiers and evaluate them on a held-out split.
5. Visualize recommendations and feature importance in an interactive Streamlit/Folium dashboard; filter parcels, inspect recommendation reasons, and export CSV results.

## Technology

- Python, NumPy, pandas
- scikit-learn (Random Forest and model evaluation)
- XGBoost
- Streamlit, Folium, streamlit-folium
- SHAP (optional feature explanation when available)

## Run locally

Use Python 3.11 or a compatible Python 3 version.

```bash
python -m pip install -r requirements.txt
python -m streamlit run landfit.py
```

XGBoost is optional in the original application: if unavailable, Random Forest is used. The code generates its synthetic dataset at runtime; no external CSV or API key is needed.

## Results reported in the presentation

| Model | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Random Forest | 0.833 | 0.711 |
| XGBoost | 0.917 | 0.892 |

These figures are from the original course presentation. Re-running the code can produce different results across package versions. Evaluation is on synthetic data and rule-derived labels, not observed public-use outcomes.

## Implementation scope & limitations

- CNN satellite-image analysis is represented by synthetic proxy features, not a trained image model.
- Regulatory explanations use a keyword-based retrieval prototype; a full embedding/LLM RAG system is not implemented.
- The recommendation is an illustrative decision aid, not an official regulatory or administrative determination.

## Files

| File | Purpose |
| --- | --- |
| `landfit.py` | Original Streamlit application, data generation, scoring, training, and visualization |
| `requirements.txt` | Python dependencies |
| `docs/dashboard.jpg` | Original project presentation screenshot |

## Project credit

University coursework team project. This repository presents the team's project in Jiwon Yoo's academic portfolio.

[Academic homepage](https://jiwyoo05.github.io/)
