import argparse
import gc
import json
import joblib
import numpy as np
from EDA import DATA, MODELS, ID_COLS, CAT_COLS
from EDA import read_data, fit_tfidf, preprocess

FE_COLS = ['price', 'pctr', 'item_age_days', 'user_views_7d',
           'user_logcat_view_share_7d', 'price_vs_user_logcat_median_7d', 'tfidf']


def fit_openfe(train):
    from openfe import OpenFE, get_candidate_features
    sample = train.sample(n=min(60000, len(train)), random_state=42)
    sample = sample.reset_index(drop=True)
    X = sample[FE_COLS].astype('float32')
    y = sample[['target']].astype('float32')
    candidates = get_candidate_features(numerical_features=FE_COLS, order=1)
    operators = ['+', '-', '*', '/', 'min', 'max', 'abs', 'log', 'sqrt', 'square']
    selected = []
    for feature in candidates:
        if feature.name in operators:
            selected.append(feature)
    ofe = OpenFE()
    features = ofe.fit(data=X, label=y, task='regression', candidate_features_list=selected,
                       n_jobs=1, n_data_blocks=4, verbose=False)
    return features[:10]


def add_openfe(df, features):
    if not features:
        return df
    from openfe import transform
    names = []
    for i in range(len(features)):
        names.append(f'openfe_{i}')
    values = np.empty((len(df), len(features)), dtype=np.float32)
    for start in range(0, len(df), 200000):
        end = start + 200000
        batch = df[FE_COLS].iloc[start:end]
        batch = batch.reset_index(drop=True)
        reference = batch.iloc[:1].copy()
        reference.index = [-1]
        _, result = transform(reference, batch, features, n_jobs=1)
        result = result.drop(columns=FE_COLS)
        values[start:end] = result.to_numpy(dtype=np.float32)
    values[np.isinf(values)] = np.nan
    df[names] = values
    return df


def main(use_openfe=True):
    MODELS.mkdir(exist_ok=True)
    train = read_data('train', 'train')
    vectorizers = fit_tfidf(train)
    joblib.dump(vectorizers, MODELS / 'tfidf.joblib')
    train = preprocess(train, vectorizers)
    features = []
    formulas = []
    if use_openfe:
        print('OpenFE')
        from openfe import tree_to_formula
        features = fit_openfe(train)
        for feature in features:
            formulas.append(tree_to_formula(feature))
    with open(MODELS / 'openfe_formulas.json', 'w', encoding='utf-8') as file:
        json.dump(formulas, file, indent=2)
    train = add_openfe(train, features)
    drop_cols = []
    for col in train.columns:
        if col not in ID_COLS + CAT_COLS + ['target']:
            if train[col].nunique(dropna=False) <= 1:
                drop_cols.append(col)
    train = train.drop(columns=drop_cols)
    train.to_parquet(DATA / 'train_fe.parquet', index=False)
    print('train ready')
    del train
    gc.collect()
    for name in ['val', 'test']:
        if name == 'val':
            df = read_data('train', 'val')
        else:
            df = read_data('test')
        df = preprocess(df, vectorizers)
        df = add_openfe(df, features)
        df = df.drop(columns=drop_cols, errors='ignore')
        df.to_parquet(DATA / f'{name}_fe.parquet', index=False)
        print(name, 'ready')
        del df
        gc.collect()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--no-openfe', action='store_true')
    args = parser.parse_args()
    main(use_openfe=not args.no_openfe)
