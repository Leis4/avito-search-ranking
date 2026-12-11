import os
import warnings
import pandas as pd
# from data_profiling import ProfileReport
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer


warnings.filterwarnings("ignore")


train = pd.read_csv("../data/train.csv", compression="gzip")
test = pd.read_csv("../data/test.csv", compression="gzip")
# report = ProfileReport(train, title="Avito Train EDA", minimal=True)
# report.to_file("../reports/eda_train.html")


def preprocess():
    train = pd.read_csv("../data/train.csv", compression="gzip")
    test = pd.read_csv("../data/test.csv", compression="gzip")
    id_cols = ["search_id", "item_id"]
    num_cols = ["price", "pctr", "item_age_days"]
    cat_cols = ["category", "location_id"]
    text_cols = ["query", "title"]
    target_col = "target"

    train_df = train[train["day"] < 4]
    val_df = train[train["day"] == 4]

    X_train = train_df.drop(columns=id_cols + [target_col])
    y_train = train_df[target_col]

    X_val = val_df.drop(columns=id_cols + [target_col])
    y_val = val_df[target_col]

    X_test = test.drop(columns=id_cols)

    for col in text_cols:
        X_train[col] = X_train[col].fillna("").astype(str)
        X_val[col] = X_val[col].fillna("").astype(str)
        X_test[col] = X_test[col].fillna("").astype(str)

    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("cat", cat_pipeline, cat_cols),
        ("query", TfidfVectorizer(max_features=1000), "query"),
        ("title", TfidfVectorizer(max_features=1000), "title")
    ])

    X_tr = preprocessor.fit_transform(X_train)
    X_v = preprocessor.transform(X_val)
    X_te = preprocessor.transform(X_test)

    return X_tr, y_train, X_v, y_val, X_te