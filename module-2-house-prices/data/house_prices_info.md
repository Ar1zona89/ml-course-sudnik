# Описание набора данных Ames Housing / House Prices (Модуль 2)

**Источник:** Kaggle (*House Prices — Advanced Regression Techniques*, реестр сделок жилой недвижимости г. Эймс, Айова, 2006–2010 гг.).  
**Тип задачи:** регрессионное моделирование цены объекта (`SalePrice`, USD).

## Состав файлов
- `train.csv` — 1 460 записей, 81 колонка (`Id`, 79 параметров объекта и целевая `SalePrice`).
- `test.csv` — 1 459 записей, 80 колонок (без `SalePrice`).

## Смысловые блоки признаков
1. **Геометрия и площади:** `GrLivArea` (жилая надземная площадь), `TotalBsmtSF` (подвал), `BsmtFinSF1`, `BsmtFinSF2`, `1stFlrSF`, `2ndFlrSF`, `LotArea`, `LotFrontage`, `TotRmsAbvGrd`.
2. **Класс постройки и отделка:** `OverallQual` и `OverallCond` (шкалы 1–10), порядковые оценки `ExterQual`, `KitchenQual`, `BsmtQual`, `HeatingQC`, `GarageQual` (`Po < Fa < TA < Gd < Ex`).
3. **Хронология объекта:** `YearBuilt`, `YearRemodAdd`, `YrSold`, `GarageYrBlt`.
4. **Территориальные и градостроительные факторы:** `Neighborhood` (25 районов), `MSZoning`, `LotShape`, `LandSlope`, `BldgType`, `HouseStyle`.
5. **Инфраструктура участка:** гараж (`GarageCars`, `GarageArea`, `GarageFinish`), веранды и деки (`WoodDeckSF`, `OpenPorchSF`, `EnclosedPorch`, `ScreenPorch`), камин (`Fireplaces`), бассейн (`PoolArea`).

## Примечания по очистке данных
- Пустые значения в 17 полях (`PoolQC`, `Alley`, `Fence`, `FireplaceQu`, группа `Garage*` и `Bsmt*`) означают отсутствие элемента и кодируются как `"None"` / `0`.
- `LotFrontage` заполняется медианой по району `Neighborhood` на обучающей выборке.
- Целевая переменная `SalePrice` переводится в лог-шкалу `np.log1p`, а 2 экстремальных выброса (`GrLivArea > 4000` при цене ниже 300 000 USD) исключаются.
