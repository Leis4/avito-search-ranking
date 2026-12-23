CatBoostRanker, TF-IDF, OpenFE, Optuna. Метрика NDCG@10.








Набор -- NDCG@10

Исходные признаки -- 0.28019240

TF-IDF и дополнительные признаки -- 0.29386506

TF-IDF и OpenFE -- 0.29350527

Optuna, эксперимент 12 -- 0.29641862




Результат на локальной валидации: 0.29641862
Результат на тестовой выборке Stepik: 0.28995143





Запуск
Python 3.11. Датасеты поместить в `data/`.

uv venv --python 3.11 .venv

uv pip install --python .venv\Scripts\python.exe -r requirements.txt

.\.venv\Scripts\Activate.ps1

python notebooks/EDA_tune.py

python notebooks/Ranker.py --device gpu

python notebooks/Ranker_tune.py --device gpu --trials 15

python notebooks/Submission.py
