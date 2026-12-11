import optuna
import pandas as pd
from catboost import CatBoostRanker, Pool
import numpy as np


train = pd.read_parquet("../data/train_fe.parquet")
val = pd.read_parquet("../data/val_fe.parquet")
test = pd.read_parquet("../data/test_fe.parquet")

train = train.sort_values("search_id")
val = val.sort_values("search_id")

id_cols = ["search_id", "item_id"]

X_train = train.drop(columns=id_cols + ["target"])
y_train = train["target"]
X_val = val.drop(columns=id_cols + ["target"])
y_val = val["target"]
X_test = test.drop(columns=id_cols)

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

model = CatBoostRanker(
    iterations=1000,
    loss_function="YetiRank",
    eval_metric="NDCG:top=10",
    early_stopping_rounds=50,
    random_seed=42,
    task_type="GPU",
    verbose=100
)

model.fit(train_pool, eval_set=val_pool)
predictions = model.predict(val_pool)
model.save_model("../models/ranker_baseline.cbm")

import numpy as np
from sklearn.metrics import ndcg_score

val["score"] = predictions

scores = []

for search_id, group in val.groupby("search_id"):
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

print("NDCG@10:", np.mean(scores))
# RES-S BASE
# 0:	test: 0.7299776	best: 0.7299776 (0)	total: 258ms	remaining: 4m 17s
# 100:	test: 0.7551437	best: 0.7551437 (100)	total: 24.4s	remaining: 3m 37s
# 200:	test: 0.7567850	best: 0.7568373 (193)	total: 48.8s	remaining: 3m 14s
# 300:	test: 0.7573098	best: 0.7573446 (299)	total: 1m 12s	remaining: 2m 49s
# 400:	test: 0.7576544	best: 0.7577568 (368)	total: 1m 37s	remaining: 2m 26s
# 500:	test: 0.7580087	best: 0.7580498 (491)	total: 2m 2s	remaining: 2m 2s
# bestTest = 0.7582164347
# bestIteration = 536
# Shrink model to first 537 iterations.
# NDCG@10: 0.27877894707862405