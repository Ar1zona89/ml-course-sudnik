# 📉 Module 3 — Customer Churn: Ансамблевые методы

**Автор:** Судник Дмитрий Игоревич, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 15.12.26  
**Репозиторий:** [https://github.com/Ar1zona89/ml-course-sudnik](https://github.com/Ar1zona89/ml-course-sudnik)

---

## 🎯 Описание проекта

Полный конвейер прогнозирования оттока абонентов телекоммуникационной компании на датасете **IBM / Kaggle Telco Customer Churn** (7 043 клиента, 21 исходный столбец, баланс классов `73.46%` против `26.54%`, `RANDOM_STATE = 2025`): очистка `TotalCharges` с медианным заполнением 11 пробельных записей (`1397.47 USD`), инженерия **7 предметных признаков** (4 базовых: `TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `HasMultipleServices` и 3 авторских: `TotalToExpectedRatio`, `HasPaperlessMonthly`, `StreamingBundle` → итого **26 входных признаков**), кодирование 15 категорий (`LabelEncoder`), стратифицированное разбиение 80/20 с учётом дисбаланса (`scale_pos_weight = 2.7686`), сравнение 4 обязательных ансамблей (`Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`), байесовская оптимизация **CatBoost через Optuna TPE (30 trials, 5-fold CV)**, бонусный **мягкий ансамбль четырёх семейств (`VotingClassifier`, веса `1:1:1:2`)**, бонусный децильный анализ **Cumulative Gain & Lift** и полная интерпретация на основе **TreeSHAP** (Summary, Bar, Waterfall для клиента максимального риска `9300-AGZNL` и 2 Dependence Plots).

## 📊 Результаты моделей (тестовая выборка, 20%, `stratify=y`)

| Модель | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | Время |
|--------|----------|-----------|--------|----|---------|--------|-------|-------|
| Random Forest (`n=200, d=8, balanced`) | 0.7537 | 0.5248 | 0.7647 | 0.6224 | 0.8405 | 0.6447 | 0.1589 | 0.31 с |
| XGBoost (`n=200, d=5, lr=0.06`) | **0.7693** | **0.5472** | 0.7594 | 0.6361 | 0.8345 | 0.6254 | 0.1597 | 0.22 с |
| LightGBM (`n=200, leaves=24, balanced`) | 0.7601 | 0.5342 | 0.7513 | 0.6244 | 0.8353 | 0.6254 | 0.1608 | **0.12 с** |
| CatBoost *(base, `iter=300, d=6, Balanced`)* | 0.7644 | 0.5415 | 0.7326 | 0.6227 | 0.8344 | 0.6336 | **0.1575** | 0.77 с |
| **CatBoost (`Optuna`, 30 trials)** | 0.7566 | 0.5272 | **0.8021** | **0.6363** | **0.8455** | **0.6477** | 0.1608 | 0.35 с |
| **4-Ensemble Blend (`1:1:1:2`)** *(бонус)* | 0.7594 | 0.5322 | 0.7727 | 0.6303 | 0.8434 | 0.6439 | 0.1580 | 0.70 с |

- **Лучшая модель (`best_model.pkl`):** `CatBoost (Optuna)` — 30 итераций `Optuna TPE` (оптимум: `iterations=250, depth=4, lr=0.0560, l2_leaf_reg=14.37, random_strength=3.53, subsample=0.671`) подняли 5-fold CV ROC-AUC с **0.8406** до **0.8510** (**+0.0104**), выведя модель на 1-е место на тесте по **ROC-AUC = 0.8455**, **PR-AUC = 0.6477**, **Recall = 0.8021** и **F1 = 0.6363**.
- **Бонусный бленд и децильный Lift (`blend_model.pkl`):** мягкое объединение `RF + XGB + LGBM + CatBoost(Optuna)` с весами `[1, 1, 1, 2]` обеспечило **ROC-AUC = 0.8434** и улучшило **Brier Score** с **0.1608** до **0.1580**; по кривой Cumulative Gain лучшая модель перехватывает **27.8%** всех уходов в **Top-10%** риска (**Lift 2.78x**), **50.5%** в **Top-20%** (**Lift 2.53x**) и **67.6%** в **Top-30%** (**Lift 2.25x**).
- **Интерпретация SHAP (`TreeExplainer`):** Топ-6 глобальных факторов по `mean(|SHAP|)` — `Contract` (**0.4972**), `OnlineSecurity` (**0.2737**), `InternetService` (**0.2447**), `TenureYears` (**0.2309**), `MonthlyCharges` (**0.2079**) и `tenure` (**0.1976**). Во встроенных рейтингах важности авторские признаки вошли в лидеры (`HasPaperlessMonthly` — #2 в RF и XGBoost; `TotalToExpectedRatio` — #1 в LightGBM и CatBoost). Локальный разбор клиента максимального риска `9300-AGZNL` (`idx=691`, `P = 97.27%`, факт `Churn = 1`) подтвердил суммарный вклад стажа 1 месяц (`TenureYears +0.4520`), помесячного договора (`Contract +0.3036`) и оптоволокна за `94.00 USD` без защиты (`OnlineSecurity +0.2507`).

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Ar1zona89/ml-course-sudnik/main/module-3-churn"

# Загрузка лучшей модели (CatBoost Optuna), бонусного бленда, кодировщиков и списка признаков
best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
blend_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/blend_model.pkl").content))
label_encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-3-churn/
├── README.md                        # Описание и результаты Модуля 3
├── notebook.ipynb                   # Полный отчёт (14 разделов)
├── requirements.txt                 # Зависимости модуля
├── data/
│   ├── telco_churn.csv              # Исходный датасет (7 043 × 21)
│   └── churn_info.md                # Справочник по признакам датасета
├── models/
│   ├── best_model.pkl               # Лучшая модель — CatBoost (Optuna, 30 trials)
│   ├── rf_model.pkl                 # Random Forest (balanced)
│   ├── xgb_model.pkl                # XGBoost (scale_pos_weight)
│   ├── lgbm_model.pkl               # LightGBM (balanced)
│   ├── cat_model.pkl                # CatBoost (base, Balanced)
│   ├── blend_model.pkl              # 4-Ensemble Soft Voting Blend (1:1:1:2, бонус)
│   ├── scaler.pkl                   # StandardScaler (обучен на X_train)
│   ├── label_encoders.pkl           # Словарь LabelEncoder для 15 категорий
│   ├── feature_cols.json            # 26 признаков в строгом порядке
│   └── metrics.json                 # Метрики всех 6 моделей, Optuna, Lift и SHAP
└── examples/
    ├── eda_plots.png                # Сетка 3x2 графиков EDA
    ├── feature_importance.png       # Важность Топ-10 признаков (сетка 2x2 для 4 ансамблей)
    ├── roc_curves.png               # ROC-кривые и Precision-Recall кривые всех 6 моделей
    ├── shap_summary.png             # SHAP Summary Plot (beeswarm)
    └── shap_waterfall.png           # SHAP Waterfall Plot для клиента 9300-AGZNL
```
