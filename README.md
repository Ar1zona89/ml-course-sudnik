# 🎓 ML Course — Портфолио проектов

**Студент:** Судник Дмитрий Игоревич  
**Группа:** АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Учебный год:** 2026/2027  
**Репозиторий:** [https://github.com/Ar1zona89/ml-course-sudnik](https://github.com/Ar1zona89/ml-course-sudnik)

---

## 📚 Модули курса

| # | Модуль | Тема | Статус | Ссылка |
|---|--------|------|--------|--------|
| 1 | `module-1-titanic` | EDA + бинарная классификация | ✅ Готово | [Открыть](./module-1-titanic/) |
| 2 | `module-2-house-prices` | Предобработка + регрессия | ✅ Готово | [Открыть](./module-2-house-prices/) |
| 3 | `module-3-churn` | Ансамблевые методы (Optuna + SHAP) | ✅ Готово | [Открыть](./module-3-churn/) |

---

## 📊 Сводная таблица результатов

| Модуль | Датасет | Лучшая модель | Основная метрика | Доп. метрики / бонусы | Дата сдачи |
|--------|---------|---------------|------------------|-----------------------|------------|
| **1** | Titanic | Logistic Regression (`C=1.5`) / HistGradientBoosting *(бонус)* | **ROC-AUC = 0.8960** (SVM: **0.8926**) | Accuracy = 0.8547 (HistGB), F1 = 0.8000, DT Acc = 0.8324 · Бонус: SVM RBF, MLP, 5-Fold CV | 15.12.26 |
| **2** | House Prices | Robust Blend (`Ridge+Lasso+ENet+Huber+HistGBR`) / Lasso (`α=0.003`) | **R² (log) = 0.9324** (Lasso: **0.9257**) | R² ($) = 0.9509, RMSE = \$18 756, MAE = \$12 959 · Lasso отобрал 97 из 218 признаков | 15.12.26 |
| **3** | Telco Customer Churn | CatBoost (`Optuna`, 30 trials) | **ROC-AUC = 0.8455** (CV: **0.8510**) | Recall = 0.8021, F1 = 0.6363, Top-20% Lift = 2.53x · Бонус: 4-Ensemble Blend + SHAP | 15.12.26 |

---

## 📁 Структура репозитория

```text
ml-course-sudnik/
├── README.md                      # Общее описание курса и сводка результатов
├── .gitignore                     # Исключения служебных файлов
├── module-1-titanic/              # Модуль 1: EDA и бинарная классификация
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                      # train.csv, test.csv, titanic_info.md
│   ├── models/                    # .pkl модели, scaler, le_sex, feature_cols.json, metrics.json
│   └── examples/                  # eda_plots.png, roc_curves.png, confusion_matrices.png
├── module-2-house-prices/         # Модуль 2: Предобработка и регрессия
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                      # train.csv, test.csv, house_prices_info.md
│   ├── models/                    # best_model, lr, ridge, lasso, enet, huber, histgbr, scaler, json
│   └── examples/                  # eda_plots.png, predictions_scatter.png, residuals.png
└── module-3-churn/                # Модуль 3: Ансамблевые методы, Optuna и SHAP
    ├── README.md
    ├── notebook.ipynb
    ├── requirements.txt
    ├── data/                      # telco_churn.csv, churn_info.md
    ├── models/                    # best_model, rf, xgb, lgbm, cat, blend, scaler, encoders, json
    └── examples/                  # eda_plots.png, roc_curves.png, feature_importance.png, shap_*.png
```
