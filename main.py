import os
import sys
import json
import itertools
import pandas as pd
import torch
from torch.optim import Adam
from src.training.train_utils import (
    set_seed, get_device, create_model, create_loss_fn,
    train_with_early_stopping, evaluate_on_test
)

# ================== КОНФИГУРАЦИЯ ==================
DATA_PATH = 'data/processed/Synthetic_processed_no_timeseries_shuffling'
EXPERIMENTS_DIR = 'experiments'
IN_CHANNELS = 12

# Сетка гиперпараметров (как в плане)
HP_GRIDS = {
    'GCN': {
        'hidden': [8, 16, 32],
        'dropout': [0.0, 0.3, 0.5],
        'lr': [0.01, 0.005, 0.001]
    },
    'GAT': {
        'hidden': [8, 16],
        'heads': [4, 8],
        'dropout': [0.0, 0.5],
        'attn_drop': [0.0, 0.2],
        'lr': [0.01, 0.001]
    },
    'GraphSAGE': {
        'hidden': [8, 16, 32],
        'dropout': [0.0, 0.3, 0.5],
        'lr': [0.01, 0.005, 0.001]
    },
    'PolReg': {
        'hidden': [8, 16],
        'num_layers': [1, 2],
        'dropout': [0.0, 0.5],
        'heads': [4, 8],
        'lr': [0.01, 0.001],
        'lambda': [0.1, 0.5],
        'beta': [0.01, 0.1]
    }
}

# Количество комбинаций для каждой модели (для информации)
HP_COUNTS = {k: len(list(itertools.product(*v.values()))) for k, v in HP_GRIDS.items()}
print("Комбинаций гиперпараметров:")
for m, c in HP_COUNTS.items():
    print(f"  {m}: {c}")

# ================== ЗАГРУЗКА ДАННЫХ ==================
def load_data():
    train = torch.load(os.path.join(DATA_PATH, 'train.pt'), weights_only = False)
    val = torch.load(os.path.join(DATA_PATH, 'val.pt'), weights_only = False)
    test = torch.load(os.path.join(DATA_PATH, 'test.pt'), weights_only = False)
    return train, val, test

# ================== ЭТАП 1: GRID SEARCH ==================
def grid_search(model_name, train_data, val_data, device):
    grid = HP_GRIDS[model_name]
    keys = list(grid.keys())
    combinations = list(itertools.product(*grid.values()))
    best_val_mse = float('inf')
    best_hp = None
    best_checkpoint = None

    model_dir = os.path.join(EXPERIMENTS_DIR, model_name)
    os.makedirs(os.path.join(model_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(model_dir, 'logs'), exist_ok=True)

    grid_csv_path = os.path.join(model_dir, 'grid_search.csv')
    results = []

    set_seed(42)  # фиксированный seed для сравнения

    for idx, combo in enumerate(combinations):
        hp = dict(zip(keys, combo))
        print(f"[{model_name}] Grid {idx+1}/{len(combinations)}: {hp}")
        model = create_model(model_name, hp, in_channels=IN_CHANNELS).to(device)
        optimizer = Adam(model.parameters(), lr=hp['lr'])
        loss_fn = create_loss_fn(model_name, hp)
        tmp_ckpt = os.path.join(model_dir, 'checkpoints', 'tmp_best.pt')
        val_mse, best_epoch, _ = train_with_early_stopping(
            model, train_data, val_data, loss_fn, optimizer,
            max_epochs=500, patience=20, checkpoint_path=tmp_ckpt,
            device=device
        )
        results.append({**hp, 'val_mse': val_mse, 'best_epoch': best_epoch})
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_hp = hp
            best_checkpoint = os.path.join(model_dir, 'checkpoints', f'{model_name}_grid_best.pt')
            os.replace(tmp_ckpt, best_checkpoint)
        else:
            os.remove(tmp_ckpt)

    # Сохраняем результаты grid search
    pd.DataFrame(results).to_csv(grid_csv_path, index=False)
    with open(os.path.join(model_dir, 'best_hp.json'), 'w') as f:
        json.dump(best_hp, f, indent=2)
    print(f"[{model_name}] Лучшие гиперпараметры: {best_hp} | Val MSE: {best_val_mse:.6f}")
    return best_hp

# ================== ЭТАП 2: ФИНАЛЬНОЕ ОБУЧЕНИЕ ==================
def final_train_and_evaluate(model_name, best_hp, train_data, val_data, test_data, device):
    model_dir = os.path.join(EXPERIMENTS_DIR, model_name)
    os.makedirs(os.path.join(model_dir, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(model_dir, 'logs'), exist_ok=True)

    all_metrics = []
    for seed in range(5):
        print(f"[{model_name}] Финальный запуск seed={seed}")
        set_seed(seed)
        model = create_model(model_name, best_hp, in_channels=IN_CHANNELS).to(device)
        optimizer = Adam(model.parameters(), lr=best_hp['lr'])
        loss_fn = create_loss_fn(model_name, best_hp)

        ckpt_path = os.path.join(model_dir, 'checkpoints', f'{model_name}_seed{seed}_best.pt')
        hist_path = os.path.join(model_dir, 'logs', f'seed{seed}_history.csv')
        val_mse, _, _ = train_with_early_stopping(
            model, train_data, val_data, loss_fn, optimizer,
            max_epochs=500, patience=20, checkpoint_path=ckpt_path,
            history_path=hist_path, device=device
        )

        # Загружаем лучшие веса и оцениваем на тесте
        model.load_state_dict(torch.load(ckpt_path))
        metrics = evaluate_on_test(model, test_data, device)
        metrics['seed'] = seed
        all_metrics.append(metrics)
        print(f"  Seed {seed}: Test RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}")

    # Усреднение
    df = pd.DataFrame(all_metrics)
    summary = df.mean().to_dict()
    std = df.std().to_dict()
    for k in summary:
        summary[k] = (summary[k], std[k])  # кортеж (mean, std)
    return summary, df

# ================== ГЛАВНАЯ ФУНКЦИЯ ==================
def main():
    # Для запуска файла из командной строки предусмотрено три сценария.
    # Если в качестве аргумента флаг не передан, то по умолчанию используется третий.
    mode = sys.argv[1] if len(sys.argv) >= 2 else 'all'
    
    if mode not in ['grid', 'final', 'all']:
        print("Использование: python main.py [grid|final|all]")
        sys.exit(1)

    device = get_device()
    print(f"Устройство: {device}")
    train_data, val_data, test_data = load_data()

    models = ['GCN', 'GAT', 'GraphSAGE', 'PolReg']

    if mode in ['grid', 'all']:
        print("\n=== ЭТАП 1: ПОИСК ГИПЕРПАРАМЕТРОВ ===")
        best_params = {}
        for m in models:
            best_params[m] = grid_search(m, train_data, val_data, device)
        # Сохраняем все лучшие параметры в общий файл
        os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
        with open(os.path.join(EXPERIMENTS_DIR, 'best_all_hp.json'), 'w') as f:
            json.dump(best_params, f, indent=2)

    if mode in ['final', 'all']:
        print("\n=== ЭТАП 2: ФИНАЛЬНОЕ ОБУЧЕНИЕ ===")
        # Загружаем лучшие гиперпараметры
        with open(os.path.join(EXPERIMENTS_DIR, 'best_all_hp.json')) as f:
            best_params = json.load(f)

        all_summaries = {}
        for m in models:
            hp = best_params[m]
            summary, df_runs = final_train_and_evaluate(m, hp, train_data, val_data, test_data, device)
            all_summaries[m] = summary
            # Сохраняем детальные метрики по запускам
            df_runs.to_csv(os.path.join(EXPERIMENTS_DIR, m, 'final_metrics.csv'), index=False)

        # Итоговая сводная таблица
        rows = []
        for m in models:
            s = all_summaries[m]
            row = {'model': m}
            for metric, (mean, std) in s.items():
                if metric == 'seed': continue
                row[metric] = f"{mean:.4f}±{std:.4f}"
            rows.append(row)
        summary_df = pd.DataFrame(rows)
        summary_df.to_csv(os.path.join(EXPERIMENTS_DIR, 'results_summary.csv'), index=False)
        print("\nРезультаты сохранены в experiments/results_summary.csv")
        print(summary_df.to_string(index=False))

if __name__ == '__main__':
    main()