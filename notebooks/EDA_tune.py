import warnings
import pandas as pd
from openfe import OpenFE, transform

warnings.filterwarnings("ignore")


def preprocess():
    train = pd.read_csv("../data/train.csv", compression="gzip")
    test = pd.read_csv("../data/test.csv", compression="gzip")

    id_cols = ["search_id", "item_id"]
    cat_cols = ["category", "location_id"]
    text_cols = ["query", "title"]
    target_col = "target"

    train_df = train[train["day"] < 4]
    val_df = train[train["day"] == 4]

    X_train = train_df.drop(columns=id_cols + [target_col, "day"] + text_cols)
    y_train = train_df[target_col]

    X_val = val_df.drop(columns=id_cols + [target_col, "day"] + text_cols)
    y_val = val_df[target_col]

    X_test = test.drop(columns=id_cols + ["day"] + text_cols)

    for col in cat_cols:
        for df in (X_train, X_val, X_test):
            df[col] = df[col].fillna("missing").astype(str)

    X_sample = X_train.sample(n=200_000, random_state=42)
    y_sample = y_train.loc[X_sample.index]

    ofe = OpenFE()
    features = ofe.fit(
        X_sample,
        y_sample,
        task="regression",
        categorical_features=cat_cols,
        n_jobs=2,
        verbose=True,
        n_data_blocks=8
    )

    X_tr_fe, X_val_fe = transform(X_train, X_val, features[:30], n_jobs=2)
    _, X_test_fe = transform(X_train, X_test, features[:30], n_jobs=2)

    X_tr_fe[id_cols] = train_df[id_cols].values
    X_tr_fe["target"] = y_train.values
    X_val_fe[id_cols] = val_df[id_cols].values
    X_val_fe["target"] = y_val.values
    X_test_fe[id_cols] = test[id_cols].values

    X_tr_fe.to_parquet("../data/train_fe.parquet", index=False)
    X_val_fe.to_parquet("../data/val_fe.parquet", index=False)
    X_test_fe.to_parquet("../data/test_fe.parquet", index=False)

    return X_tr_fe, y_train, X_val_fe, y_val, X_test_fe


if __name__ == "__main__":
    X_train, y_train, X_val, y_val, X_test = preprocess()

