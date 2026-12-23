import argparse
import json
import optuna
from catboost import CatBoostRanker
from Ranker import MODELS, get_device, load_train_val, make_pool, model_params, calculate_ndcg


def main(device='auto', trials=15):
    device = get_device(device)
    train, val = load_train_val()
    model = CatBoostRanker()
    model.load_model(str(MODELS / 'ranker_baseline.cbm'))
    columns = model.feature_names_
    train_pool = make_pool(train, columns)
    val_pool = make_pool(val, columns)
    predictions = model.predict(val_pool)
    best_score = calculate_ndcg(val, predictions)
    model.save_model(str(MODELS / 'ranker_best.cbm'))
    with open(MODELS / 'best_params.json', 'w', encoding='utf-8') as file:
        json.dump(model.get_all_params(), file, indent=2)
    print(f'Baseline NDCG@10: {best_score:.8f}')
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    del model
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    for i in range(trials):
        trial = study.ask()
        params = model_params(device)
        params['depth'] = trial.suggest_int('depth', 4, 8)
        params['learning_rate'] = trial.suggest_float('learning_rate', 0.02, 0.12, log=True)
        params['l2_leaf_reg'] = trial.suggest_float('l2_leaf_reg', 1, 20, log=True)
        params['bagging_temperature'] = trial.suggest_float('bagging_temperature', 0, 3)
        params['border_count'] = trial.suggest_categorical('border_count', [32, 64, 128])
        params['verbose'] = False
        model = CatBoostRanker(**params)
        model.fit(train_pool, eval_set=val_pool)
        predictions = model.predict(val_pool)
        score = calculate_ndcg(val, predictions)
        study.tell(trial, score)
        print(f'Trial {i + 1}/{trials}: {score:.8f}', flush=True)
        if score > best_score:
            best_score = score
            model.save_model(str(MODELS / 'ranker_best.cbm'))
            with open(MODELS / 'best_params.json', 'w', encoding='utf-8') as file:
                json.dump(model.get_all_params(), file, indent=2)
        del model
        study.trials_dataframe().to_csv(MODELS / 'optuna_results.csv', index=False)
    print(f'Best NDCG@10: {best_score:.8f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', choices=['auto', 'gpu', 'cpu'], default='auto')
    parser.add_argument('--trials', type=int, default=15)
    args = parser.parse_args()
    main(args.device, args.trials)
