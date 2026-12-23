import argparse
import numpy as np
import pandas as pd
from catboost import CatBoostRanker
from EDA import DATA, MODELS, ID_COLS


def main(baseline=False):
    test = pd.read_parquet(DATA / 'test_fe.parquet')
    model = CatBoostRanker()
    path = MODELS / 'ranker_best.cbm'
    if baseline:
        path = MODELS / 'ranker_baseline.cbm'
    model.load_model(str(path))
    X_test = test[model.feature_names_]
    predictions = model.predict(X_test)
    if not np.isfinite(predictions).all():
        raise ValueError('Некорректные прогнозы')
    submission = test[ID_COLS].copy()
    submission['score'] = predictions
    submission.to_csv(DATA / 'submission.csv', index=False)
    print('submission.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', action='store_true')
    args = parser.parse_args()
    main(args.baseline)
