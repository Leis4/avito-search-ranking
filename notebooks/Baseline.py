import argparse
from catboost import CatBoostRegressor
from EDA import ID_COLS, CAT_COLS, EXTRA_COLS
from Ranker import load_train_val, get_device, calculate_ndcg


def main(device='auto'):
    train, val = load_train_val()
    columns = []
    for col in train.columns:
        if col not in ID_COLS + EXTRA_COLS + ['target'] and not col.startswith('openfe_'):
            columns.append(col)
    model = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.05,
                              cat_features=CAT_COLS, task_type=get_device(device),
                              random_seed=42, verbose=False, early_stopping_rounds=50)
    model.fit(train[columns], train['target'], eval_set=(val[columns], val['target']))
    predictions = model.predict(val[columns])
    score = calculate_ndcg(val, predictions)
    print(f'NDCG@10: {score:.8f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['auto', 'gpu', 'cpu'], default='auto')
    args = parser.parse_args()
    main(args.device)
