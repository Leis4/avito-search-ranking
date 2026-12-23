import argparse
import json
import numpy as np
import pandas as pd
from catboost import CatBoostRanker, Pool
from catboost.utils import get_gpu_device_count
from EDA import DATA, MODELS, ID_COLS, CAT_COLS, EXTRA_COLS


def calculate_dcg(df):
    df = df.copy()
    df['position'] = df.groupby('search_id', sort=False).cumcount() + 1
    df = df[df['position'] <= 10].copy()
    df['gain'] = df['target'] / np.log2(df['position'] + 1)
    return df.groupby('search_id')['gain'].sum()


def calculate_ndcg(val, predictions):
    df = val[ID_COLS + ['target']].copy()
    df['item_id'] = df['item_id'].astype(str)
    df['score'] = predictions
    actual = df.sort_values(['search_id', 'score', 'item_id'], ascending=[True, False, True])
    ideal = df.sort_values(['search_id', 'target'], ascending=[True, False])
    dcg = calculate_dcg(actual)
    idcg = calculate_dcg(ideal)
    valid = idcg > 0
    if not valid.any():
        raise ValueError('Нет выдач с положительным target')
    return float((dcg[valid] / idcg[valid]).mean())


def get_device(device):
    if device == 'cpu':
        return 'CPU'
    try:
        count = get_gpu_device_count()
    except Exception:
        count = 0
    if count > 0:
        return 'GPU'
    if device == 'gpu':
        raise RuntimeError('GPU не найден. Запусти с --device cpu')
    return 'CPU'


def load_train_val():
    train = pd.read_parquet(DATA / 'train_fe.parquet')
    val = pd.read_parquet(DATA / 'val_fe.parquet')
    train = train.sort_values('search_id').reset_index(drop=True)
    val = val.sort_values('search_id').reset_index(drop=True)
    return train, val


def make_pool(df, columns):
    cats = []
    for col in CAT_COLS:
        if col in columns:
            cats.append(col)
    return Pool(df[columns], label=df['target'], group_id=df['search_id'], cat_features=cats)


def model_params(device):
    params = {'iterations': 1000, 'depth': 6, 'learning_rate': 0.05,
              'l2_leaf_reg': 5, 'loss_function': 'YetiRank',
              'eval_metric': 'NDCG:top=10;type=Base', 'early_stopping_rounds': 60,
              'random_seed': 42, 'task_type': device, 'verbose': False,
              'bootstrap_type': 'Bayesian', 'bagging_temperature': 1,
              'border_count': 64, 'thread_count': 6, 'allow_writing_files': False}
    if device == 'GPU':
        params['gpu_ram_part'] = 0.75
        params['devices'] = '0'
    return params


def main(device='auto'):
    device = get_device(device)
    MODELS.mkdir(exist_ok=True)
    train, val = load_train_val()
    columns = []
    for col in train.columns:
        if col not in ID_COLS + ['target']:
            columns.append(col)
    base = []
    text = []
    for col in columns:
        if not col.startswith('openfe_'):
            text.append(col)
            if col not in EXTRA_COLS:
                base.append(col)
    sets = {'base': base, 'text': text, 'openfe': columns}
    best_score = -1
    results = []
    for name, selected in sets.items():
        if name == 'openfe' and selected == text:
            continue
        if name == 'text' and selected == base:
            continue
        print(name, device, flush=True)
        train_pool = make_pool(train, selected)
        val_pool = make_pool(val, selected)
        model = CatBoostRanker(**model_params(device))
        model.fit(train_pool, eval_set=val_pool)
        predictions = model.predict(val_pool)
        score = calculate_ndcg(val, predictions)
        results.append({'name': name, 'score': score})
        print(f'{name} NDCG@10: {score:.8f}')
        if score > best_score:
            best_score = score
            model.save_model(str(MODELS / 'ranker_baseline.cbm'))
            with open(MODELS / 'selected_features.json', 'w', encoding='utf-8') as file:
                json.dump(selected, file, indent=2)
        del model, train_pool, val_pool
    pd.DataFrame(results).to_csv(MODELS / 'feature_results.csv', index=False)
    print(f'Best NDCG@10: {best_score:.8f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['auto', 'gpu', 'cpu'], default='auto')
    args = parser.parse_args()
    main(args.device)
