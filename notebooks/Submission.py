import pandas as pd
import numpy as np
from catboost import CatBoostRanker, Pool

test = pd.read_parquet("../data/test_fe.parquet")
X_test = test.drop(columns=["search_id", "item_id"])

model = CatBoostRanker()
model.load_model("../models/ranker_best.cbm")

test_pool = Pool(
    X_test,
    cat_features=["category", "location_id"]
)

predictions = model.predict(test_pool)

submission = test[["search_id", "item_id"]].copy()
submission["score"] = predictions
submission.to_csv("../data/submission.csv", index=False)

print(submission.head())
print(submission.shape)