# 🏠 Module 2 — House Prices: Предобработка данных и регрессия

**Автор:** Судник Дмитрий Игоревич, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 15.12.26  
**Репозиторий:** [https://github.com/Ar1zona89/ml-course-sudnik](https://github.com/Ar1zona89/ml-course-sudnik)

---

## 🎯 Описание проекта

Полный регрессионный пайплайн на датасете **House Prices — Advanced Regression Techniques** (Ames Housing Dataset, 1 460 обучающих и 1 459 тестовых объектов, 79 исходных признаков, `RANDOM_STATE = 888`): аудит и доменная импутация пропусков (`MNAR` / `MAR` / `MCAR`), фильтрация двух аномальных выбросов (`Id = 524, 1299`), логарифмирование целевой переменной (`np.log1p`), конструирование 14 предметных признаков (включая 4 авторских индекса `BasementFinRatio`, `AgeAtRemod`, `TotalFinishedSF`, `QualCondInteraction`), порядковое и One-Hot кодирование (218 признаков), 5-fold кросс-валидация (`KFold`), сравнение 7 моделей — `OLS`, `Ridge`, `Lasso`, `ElasticNet` и трёх бонусных алгоритмов (**`HuberRegressor`**, **`HistGradientBoostingRegressor`** и взвешенного ансамбля **`VotingRegressor`**), диагностика остатков с Q-Q plot, квартильный Boxplot относительной ошибки (%), сопоставление коэффициентов `Lasso` vs `HuberRegressor` и прикладная функция `predict_price()`.

## 📊 Результаты моделей (тестовая выборка, 20%)

| Модель | RMSE (log) | MAE (log) | R² (log) | RMSE ($) | MAE ($) | R² ($) |
|--------|------------|-----------|----------|----------|---------|--------|
| Linear Regression (OLS) | 0.1243 | 0.0857 | 0.9113 | \$22 726 | \$14 960 | 0.9279 |
| Ridge (`alpha=300.0`, GridSearchCV) | 0.1163 | 0.0823 | 0.9223 | \$19 890 | \$14 097 | 0.9447 |
| **Lasso (`alpha=0.003`, GridSearchCV)** | **0.1137** | **0.0815** | **0.9257** | **\$21 175** | **\$14 382** | **0.9374** |
| ElasticNet (`alpha=0.01`, `l1_ratio=0.2`) | 0.1142 | 0.0815 | 0.9251 | \$21 676 | \$14 439 | 0.9344 |
| HuberRegressor (`alpha=150.0`, `eps=1.75`) *(бонус)* | 0.1221 | 0.0842 | 0.9144 | \$23 645 | \$15 000 | 0.9219 |
| HistGradientBoostingRegressor *(бонус)* | 0.1143 | 0.0795 | 0.9250 | \$25 079 | \$14 618 | 0.9121 |
| **VotingRegressor Blend (`R+L+E+Huber+HistGBR`)** *(бонус)* | **0.1085** | **0.0758** | **0.9324** | **\$18 756** | **\$12 959** | **0.9509** |

- **Лучшая линейная модель:** `Lasso` (**R² (log) = 0.9257**, **R² ($) = 0.9374**, **RMSE = \$21 175**, **MAE = \$14 382**), автоматически обнулила **121 из 218** признаков и оставила **97** активных факторов (авторский индекс `QualCondInteraction` занял **1-е место** среди всех положительных коэффициентов, а `TotalFinishedSF` — **3-е место**).
- **Лучшая модель в целом:** `VotingRegressor` Robust Blend (**R² (log) = 0.9324**, **R² ($) = 0.9509**, **RMSE (log) = 0.1085**, **MAE (log) = 0.0758**, **RMSE = \$18 756**, **MAE = \$12 959**, медианная относительная ошибка **5.13%**), объединивший три регуляризованные линейные модели (`Ridge`, `Lasso`, `ElasticNet`), робастную регрессию `HuberRegressor` и нелинейный бустинг `HistGradientBoostingRegressor`.

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Ar1zona89/ml-course-sudnik/main/module-2-house-prices"

# Загрузка лучшего ансамбля (VotingRegressor), лучшей линейной модели (Lasso), scaler и списка признаков
best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
lasso_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lasso_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-2-house-prices/
├── README.md                    # Описание и результаты Модуля 2
├── notebook.ipynb               # Полный отчёт (14 разделов)
├── requirements.txt             # Зависимости модуля
├── data/
│   ├── train.csv                # Обучающая выборка (1460 × 81)
│   ├── test.csv                 # Тестовая выборка (1459 × 80)
│   └── house_prices_info.md     # Подробное описание датасета
├── models/
│   ├── best_model.pkl           # Лучшая модель (VotingRegressor Blend)
│   ├── lr_model.pkl             # Linear Regression (OLS)
│   ├── ridge_model.pkl          # Ridge (GridSearchCV)
│   ├── lasso_model.pkl          # Lasso (GridSearchCV)
│   ├── enet_model.pkl           # ElasticNet (GridSearchCV)
│   ├── huber_model.pkl          # HuberRegressor (бонус)
│   ├── histgbr_model.pkl        # HistGradientBoostingRegressor (бонус)
│   ├── scaler.pkl               # StandardScaler
│   ├── feature_cols.json        # 218 признаков в строгом порядке
│   └── metrics.json             # Метрики всех 7 моделей и метаданные
└── examples/
    ├── eda_plots.png            # Сетка 3x2 графиков EDA
    ├── predictions_scatter.png  # Реальные vs Предсказанные цены
    └── residuals.png            # Диагностика остатков и Q-Q plot
```
