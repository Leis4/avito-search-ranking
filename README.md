Стек технологий
- Python
- Pandas, NumPy
- Scikit-learn
- OpenFE — автоматическая генерация признаков
- CatBoostRanker — обучение модели ранжирования
- Optuna — оптимизация гиперпараметров

Pipeline
1. EDA - исследование и анализ данных.
2. Feature Engineering - генерация дополнительных признаков с помощью OpenFE.
3. Ranking - обучение CatBoostRanker с функцией потерь YetiRank.
4. Optimization - подбор гиперпараметров с помощью Optuna.
5. Submission - формирование прогнозов для тестовой выборки.

Результаты
Локальная метрика NDCG@10:

| Модель | NDCG@10 |
|---|---:|
| CatBoostRegressor | 0.261644 |
| CatBoostRanker + OpenFE | 0.278779 |
| CatBoostRanker + OpenFE + Optuna | 0.280102 |

Структура проекта
```text
avito-search-ranking/
├── data/
│   └── pack_submission.py
├── notebooks/
│   ├── EDA.py
│   ├── EDA_tune.py
│   ├── Baseline.py
│   ├── Ranker.py
│   ├── Ranker_tune.py
│   └── Submission.py
├── models/
├── reports/
├── requirements.txt
├── .gitignore
└── README.md
```

Запуск-
Установить зависимости:

```bash
pip install -r requirements.txt
```
Разместить исходные `train.csv` и `test.csv.gz` в папке `data/`.

Далее выполнить:
1. `EDA_tune.py` - генерация признаков и сохранение Parquet.
2. `Ranker_tune.py` - оптимизация CatBoostRanker.
3. `Submission.py` - формирование прогнозов.
4. `pack_submission.py` - упаковка решения для отправки.

Датасеты и обученные модели не включены в репозиторий.

Метрика
Основная метрика соревнования - NDCG@10.
