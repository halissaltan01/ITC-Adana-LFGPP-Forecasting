# Next-Hour ($t+1$) Generation Forecasting for ITC Adana LFGPP

**Course:** EEE483 – Introduction to Energy Analytics (Adana Alparslan Türkeş Science and Technology University)  
**Author:** Halis Mustafa Saltan  

## Overview
This repository presents a comparative **deterministic** and **probabilistic** next-hour ($t+1$) electricity generation forecasting study for the **ITC Adana (Sofulu) Landfill Gas Power Plant (LFGPP)** using two years (Nov 2024 – Oct 2026, $17,351$ hourly samples) of real-time generation data from the **EPİAŞ Transparency Platform**.

Three distinct modeling paradigms are evaluated under a strict zero-leakage chronological split (70% Train / 15% Validation / 15% Test):
1. **Random Forest** (Quantile Random Forest for 90% Prediction Intervals)
2. **Support Vector Regression – RBF Kernel** (Split Conformal Prediction for 90% PIs)
3. **Deep Transformer Encoder** (Monte Carlo Dropout for 90% PIs)

## Key Results (Test Set)

### Deterministic Performance & Computational Cost
| Model | RMSE (MWh) | MAE (MWh) | sMAPE (%) | $R^2$ | Train Time (s) | Inference Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.1144** | **0.0621** | 14.25 | **0.7693** | **1.914** | **0.1444** |
| **SVM (RBF Kernel)** | 0.1608 | 0.1186 | 19.41 | 0.5443 | 4.053 | 1.3723 |
| **Deep Transformer** | 0.1645 | 0.0630 | **13.96** | 0.5272 | 158.574 | 8.5318 |

### Probabilistic Performance (90% Nominal Confidence Level)
| Model (Uncertainty Method) | PICP (%) | PINAW (%) | Winkler Score |
| :--- | :---: | :---: | :---: |
| **Random Forest (Quantile Forest)** | **90.24** | 27.19 | **0.4391** |
| **SVM (Split Conformal Prediction)** | 55.05 | 17.55 | 0.8601 |
| **Deep Transformer (MC Dropout)** | 47.34 | **4.81** | 0.8934 |

## Repository Structure
- `src/prepare_clean.py`: Merges EPİAŞ CSV files, fetches Open-Meteo meteorological variables (Adana Sofulu: $37.05^\circ\text{N}, 35.42^\circ\text{E}$) and USD/TRY exchange rates, and engineers 26 lag/rolling/cyclical features.
- `src/train_models.py`: Trains and evaluates Random Forest, RBF-SVM, and Deep Transformer models.
- `presentation/main.tex`: LaTeX Beamer source code for the final presentation.
- `figures/` & `results/`: Generated plots and evaluation metric tables.