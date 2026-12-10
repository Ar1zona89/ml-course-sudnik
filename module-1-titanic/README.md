# 🚢 Module 1 — Titanic: EDA и бинарная классификация

**Студент:** Судник Дмитрий Игоревич  
**Группа:** АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дата сдачи:** 15.12.26  
**Репозиторий:** [https://github.com/Ar1zona89/ml-course-sudnik](https://github.com/Ar1zona89/ml-course-sudnik)

---

## 🎯 Описание проекта

Учебный проект первого модуля посвящён полному циклу исследовательского анализа табличных данных (EDA), инженерии признаков и бинарной классификации на наборе **Kaggle Titanic** (`891` обучающее и `418` тестовых наблюдений, целевая переменная `Survived`, доля выживших — `38.38%`).

Ключевые этапы реализованного конвейера (`RANDOM_STATE = 404`):
- **Очистка и восстановление пропусков:** возраст (`Age`, `19.9%` пропусков) заполнен медианами по группам `(Pclass, Sex)`, порт посадки (`Embarked`) — модой (`S`), малоинформативный столбец `Cabin` (`77.1%` пропусков) удалён.
- **Инженерия признаков (`12` итоговых признаков):** помимо базовых переменных (`Family_Size`, `Is_Alone`, `Age_Group`), созданы два авторских признака — **`Log_Fare = np.log1p(Fare)`** (снизил правостороннюю асимметрию цены билета с `4.79` до `0.39` и стал **#1 положительным весом `+0.3225`** в логистической регрессии) и **`Age_Class = Age * Pclass`** (вошёл в **топ-3 важности `0.0969`** в дереве решений).
- **Кодирование и масштабирование без утечки данных:** `Sex` закодирован через `LabelEncoder` (`Sex_Encoded`), `Embarked` — через One-Hot (`drop_first=True`), `StandardScaler` обучен строго на `X_train` после стратифицированного разбиения `80/20`.
- **Моделирование и диагностика устойчивости:** обучены 2 базовых классификатора (**Logistic Regression**, **Decision Tree**) и 3 бонусных (**SVM RBF**, **MLP `(32, 16)`**, **HistGradientBoosting**), а также выполнена **5-блочная стратифицированная кросс-валидация (5-Fold Stratified CV)** с оценкой разброса `ROC-AUC` по фолдам.

---

## 📊 Результаты моделей (тестовая выборка, 20%, `stratify=y`)

| Модель | Тип | Accuracy | Precision | Recall | F1-score | ROC-AUC (Test) | 5-Fold CV ROC-AUC (`X_train`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** (`C=1.5`) | Базовая | 0.8101 | 0.7778 | 0.7101 | 0.7424 | **0.8960** | 0.8438 ± 0.0208 |
| **Decision Tree** (`entropy`, `depth=4`) | Базовая | 0.8324 | 0.8305 | 0.7101 | 0.7656 | 0.8723 | 0.8387 ± 0.0280 |
| **SVM (RBF)** (`C=1.2`, `balanced`) | Бонус 1 | 0.8492 | 0.8387 | 0.7536 | 0.7939 | **0.8926** | 0.8369 ± 0.0186 |
| **MLP** (`32, 16`, `alpha=0.05`) | Бонус 2 | 0.8436 | 0.8154 | **0.7681** | 0.7910 | 0.8837 | 0.8339 ± 0.0150 |
| **HistGradientBoosting** (`depth=4`, `lr=0.05`) | Бонус 3 | **0.8547** | **0.8525** | 0.7536 | **0.8000** | 0.8865 | **0.8539 ± 0.0141** |

**Ключевые итоги:**
- **Лучшее ранжирование вероятностей:** `LogisticRegression(C=1.5)` — **`ROC-AUC = 0.8960`** (ближайший преследователь — `SVM RBF` с `0.8926`).
- **Лучшая пороговая классификация и стабильность на CV:** `HistGradientBoostingClassifier` — **`Accuracy = 0.8547`**, **`Precision = 0.8525`**, **`F1 = 0.8000`** и минимальный разброс на 5-Fold CV (**`0.8539 ± 0.0141`**).
- **Максимальная полнота (`Recall`):** `MLPClassifier(32, 16)` — **`Recall = 0.7681`** (`53` из `69` выживших на тесте).

### Визуализации модуля
- ![EDA Titanic](./examples/eda_plots.png)
- ![Матрицы ошибок](./examples/confusion_matrices.png)
- ![ROC-кривые](./examples/roc_curves.png)

---

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import io
import joblib
import numpy as np
import pandas as pd
import requests

BASE_URL = "https://raw.githubusercontent.com/Ar1zona89/ml-course-sudnik/main/module-1-titanic"

def load_remote(rel_path: str):
    resp = requests.get(f"{BASE_URL}/{rel_path}", timeout=10)
    resp.raise_for_status()
    return resp.json() if rel_path.endswith(".json") else joblib.load(io.BytesIO(resp.content))

# Загружаем лучшую модель по ROC-AUC (Logistic Regression) и препроцессоры
lr_model = load_remote("models/lr_model.pkl")
scaler = load_remote("models/scaler.pkl")
le_sex = load_remote("models/le_sex.pkl")
feature_cols = load_remote("models/feature_cols.json")

# Пример прогноза для нового пассажира (женщина, 1-й класс, 24 года, билет 85£, Шербур)
pclass, sex, age, sibsp, parch, fare, embarked = 1, "female", 24, 1, 0, 85.0, "C"
family_size = sibsp + parch + 1
row = pd.DataFrame([{
    "Pclass": pclass,
    "Sex_Encoded": int(le_sex.transform([sex])[0]),
    "Age": float(age),
    "SibSp": sibsp,
    "Parch": parch,
    "Fare": float(fare),
    "Family_Size": family_size,
    "Is_Alone": int(family_size == 1),
    "Log_Fare": float(np.log1p(fare)),
    "Age_Class": float(age * pclass),
    "Embarked_Q": int(embarked == "Q"),
    "Embarked_S": int(embarked == "S"),
}])[feature_cols]

prob = float(lr_model.predict_proba(scaler.transform(row))[0, 1])
print(f"Вероятность выживания: {prob:.2%} -> {'Выживет' if prob >= 0.5 else 'Погибнет'}")
```

---

## 📁 Структура модуля

```text
module-1-titanic/
├── README.md                        # Описание модуля, метрики и быстрый старт
├── notebook.ipynb                   # Полный выполненный ноутбук (14 разделов)
├── requirements.txt                 # Зафиксированные версии зависимостей Python
├── data/
│   ├── train.csv                    # Обучающая выборка (891 x 12)
│   ├── test.csv                     # Тестовая выборка (418 x 11)
│   └── titanic_info.md              # Справочник признаков датасета
├── examples/
│   ├── eda_plots.png                # 6-панельный дашборд EDA
│   ├── confusion_matrices.png       # Матрицы ошибок 5 моделей и сравнение метрик
│   └── roc_curves.png               # Наложенные ROC-кривые всех 5 классификаторов
└── models/
    ├── lr_model.pkl                 # LogisticRegression (ROC-AUC = 0.8960)
    ├── dt_model.pkl                 # DecisionTreeClassifier (entropy, depth=4)
    ├── svm_model.pkl                # SVC (RBF, balanced — ROC-AUC = 0.8926)
    ├── mlp_model.pkl                # MLPClassifier (32, 16 — Recall = 0.7681)
    ├── hgb_model.pkl                # HistGradientBoosting (Acc = 0.8547, F1 = 0.8000)
    ├── scaler.pkl                   # StandardScaler (обучен на X_train)
    ├── le_sex.pkl                   # LabelEncoder для признака Sex
    ├── feature_cols.json            # Зафиксированный порядок 12 признаков
    └── metrics.json                 # Полный паспорт эксперимента (дата: 15.12.26)
```
