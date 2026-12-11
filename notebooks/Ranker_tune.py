import json
import optuna
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from sklearn.metrics import ndcg_score


train = pd.read_parquet("../data/train_fe.parquet")
val = pd.read_parquet("../data/val_fe.parquet")
train = train.sort_values("search_id")
val = val.sort_values("search_id")

id_cols = ["search_id", "item_id"]

X_train = train.drop(columns=id_cols + ["target"])
y_train = train["target"]
X_val = val.drop(columns=id_cols + ["target"])
y_val = val["target"]

cat_cols = X_train.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist()

train_pool = Pool(
    X_train,
    y_train,
    group_id=train["search_id"],
    cat_features=cat_cols
)

val_pool = Pool(
    X_val,
    y_val,
    group_id=val["search_id"],
    cat_features=cat_cols
)

best_score = 0.27877894707862405


def calculate_ndcg(predictions):
    val["score"] = predictions
    scores = []

    for _, group in val.groupby("search_id"):
        if group["target"].sum() == 0:
            continue

        group = group.sort_values(
            ["score", "item_id"],
            ascending=[False, True]
        )
        ranks = np.arange(len(group), 0, -1)

        if len(group) == 1:
            scores.append(1.0)
        else:
            scores.append(
                ndcg_score([group["target"]], [ranks], k=10)
            )

    return float(np.mean(scores))


def objective(trial):
    global best_score

    params = {
        "iterations": 1000,
        "loss_function": "YetiRank",
        "eval_metric": "NDCG:top=10",
        "early_stopping_rounds": 50,
        "random_seed": 42,
        "task_type": "GPU",
        "verbose": False,

        "depth": trial.suggest_int("depth", 4, 8),

        "learning_rate": trial.suggest_float(
            "learning_rate", 0.01, 0.15, log=True
        ),

        "l2_leaf_reg": trial.suggest_float(
            "l2_leaf_reg", 1.0, 30.0, log=True
        ),

        "bagging_temperature": trial.suggest_float(
            "bagging_temperature", 0.0, 5.0
        ),

        "border_count": trial.suggest_categorical(
            "border_count", [32, 64, 128]
        ),

        "bootstrap_type": "Bayesian"
    }

    model = CatBoostRanker(**params)
    model.fit(train_pool, eval_set=val_pool)

    predictions = model.predict(val_pool)
    score = calculate_ndcg(predictions)

    print(f"Trial {trial.number}: NDCG@10 = {score:.8f}")

    if score > best_score:
        best_score = score

        model.save_model("../models/ranker_best.cbm")

        with open("../models/best_params.json", "w") as file:
            json.dump(
                model.get_all_params(),
                file,
                indent=4
            )

        print(f"NEW BEST SCORE: {best_score:.8f}")

    return score


study = optuna.create_study(
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=42)
)

study.optimize(
    objective,
    n_trials=15,
    n_jobs=1,
    show_progress_bar=True
)

print("\nBEST TRIAL:", study.best_trial.number)
print("BEST NDCG@10:", study.best_value)
print("BEST PARAMS:", study.best_params)
print("BASELINE:", 0.27877894707862405)

study.trials_dataframe().to_csv(
    "../models/optuna_results.csv",
    index=False
)