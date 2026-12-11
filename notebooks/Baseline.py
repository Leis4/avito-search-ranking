from catboost import CatBoostRegressor
from notebooks.EDA import preprocess, train
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    ndcg_score
)
import numpy as np

X_train, y_train, X_val, y_val, X_test = preprocess()

model = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.05,
    early_stopping_rounds=100,
    verbose=100,
    task_type="GPU",
    devices="0"
)

model.fit(
    X_train, y_train,
    eval_set=(X_val, y_val),
    use_best_model=True
)

pred = model.predict(X_val)

print("MAE:", mean_absolute_error(y_val, pred))
print("RMSE:", root_mean_squared_error(y_val, pred))
print("R2:", r2_score(y_val, pred))

#learn: 0.1506629	test: 0.1519704	best: 0.1519704 (0)	total: 6.59s	remaining: 3h 39m 33s
# bestTest = 0.1518356175
# bestIteration = 32
# Shrink model to first 33 iterations.
# MAE: 0.03958388807079916
# RMSE: 0.15183561580150987
# R2: 0.0019986514681142875


val = train[train["day"] == 4].copy()
val["score"] = model.predict(X_val)
val["item_id"] = val["item_id"].astype(str)

scores = []

for _, group in val.groupby("search_id"):
    if group["target"].sum() > 0:
        group = group.sort_values(["score", "item_id"], ascending=[False, True])
        ranks = np.arange(len(group), 0, -1)

        score = ndcg_score([group["target"]], [ranks], k=10) if len(group) > 1 else 1.0
        scores.append(score)

print("NDCG@10:", np.mean(scores))