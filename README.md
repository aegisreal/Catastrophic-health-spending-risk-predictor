# AI-Powered Catastrophic Health Spending (CHS) Risk Predictor

Predicts which households are at risk of catastrophic health spending (out-of-pocket ratio > 10%). XGBoost classifier with SHAP feature importance for policy targeting.

## Overview
This repository is **Project 2** in an AI-for-Health/Financing portfolio. It is a self-contained, runnable Python implementation using **simulated data** to demonstrate the approach end-to-end. Swap the synthetic data generator for your own dataset (real claims, enrollments, or budgets) to plug into a real deployment.

## Getting started
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

## Repository structure
```
.
├── main.py          # runnable pipeline (simulate -> model -> output)
├── requirements.txt # Python dependencies
└── README.md        # this file
```

## Notes & limitations
- Uses synthetic data to demonstrate the methodology; results are illustrative, not production figures.
- For real deployment, replace the simulated data with anonymized administrative/claims data.
- Thresholds and weights are indicative and should be calibrated to your country's context.
