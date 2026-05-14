import os
import sys
import json
import itertools
import torch
import pandas as pd
from torch.optim import Adam

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models.PolReg_model import PolRegGNN
from src.training.losses import combined_loss
from src.training.train_utils import (
    set_seed, get_device, create_model, create_loss_fn,
    train_with_early_stopping
)

# КОНФИГУРАЦИЯ 
DATA_PATH = 'data/processed/Synthetic_processed_no_timeseries_shuffling'
EXPERIMENTS_DIR = 'experiments/PolReg'
IN_CHANNELS = 12

# РАСШИРЕННАЯ СЕТКА 
HP_GRID_EXTENDED = {
    'hidden': [4, 8, 16, 32],       # было [8, 16]
    'num_layers': [1, 2, 3],        # было [1, 2]
    'dropout': [0.0],               # было [0.0, 0.5]
    'heads': [2, 4, 8],             # было [4, 8]
    'lr': [0.001],                  # было [0.01, 0.001]
    'lambda': [0.1, 0.5, 1.0, 2.0], # было [0.1, 0.5]
    'beta': [0.05, 0.1]             # было [0.01, 0.1] – убрали слишком маленький
}

# Подсчёт общего числа комбинаций
total_combinations = 1
for v in HP_GRID_EXTENDED.values():
    total_combinations *= len(v)
print(f"Всего комбинаций в расширенной сетке: {total_combinations}")


def load_data():
    train = torch.load(os.path.join(DATA_PATH, 'train.pt'), weights_only=False)
    val = torch.load(os.path.join(DATA_PATH, 'val.pt'), weights_only=False)
    return train, val


def grid_search_extended(train_data, val_data, device):
    grid = HP_GRID_EXTENDED
    keys = list(grid.keys())
    combinations = list(itertools.product(*grid.values()))
    best_val_mse = float('inf')
    best_hp = None
    best_checkpoint = None

    os.makedirs(os.path.join(EXPERIMENTS_DIR, 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.join(EXPERIMENTS_DIR, 'logs'), exist_ok=True)

    grid_csv_path = os.path.join(EXPERIMENTS_DIR, 'grid_search_extended.csv')
    results = []

    set_seed(42)

    for idx, combo in enumerate(combinations):
        hp = dict(zip(keys, combo))
        print(f"[PolReg Extended] {idx+1}/{total_combinations}: {hp}")

        model = PolRegGNN(
            in_channels=IN_CHANNELS,
            hidden_channels=hp['hidden'],
            num_layers=hp['num_layers'],
            dropout=hp['dropout'],
            heads=hp['heads']
        ).to(device)

        optimizer = Adam(model.parameters(), lr=hp['lr'])

        def loss_fn(pred, target):
            return combined_loss(pred, target,
                                 beta=hp['beta'],
                                 lambda_reg=hp['lambda'])

        tmp_ckpt = os.path.join(EXPERIMENTS_DIR, 'checkpoints', 'tmp_extended_best.pt')
        val_mse, best_epoch, _ = train_with_early_stopping(
            model, train_data, val_data, loss_fn, optimizer,
            max_epochs=500, patience=20, checkpoint_path=tmp_ckpt,
            device=device
        )

        results.append({**hp, 'val_mse': val_mse, 'best_epoch': best_epoch})

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_hp = hp
            best_checkpoint = os.path.join(EXPERIMENTS_DIR, 'checkpoints',
                                           'PolReg_grid_extended_best.pt')
            # Атомарная замена файла
            if os.path.exists(best_checkpoint):
                os.remove(best_checkpoint)
            os.rename(tmp_ckpt, best_checkpoint)
            print(f"  >>> Новый лучший результат: Val MSE = {val_mse:.6f}")
        else:
            if os.path.exists(tmp_ckpt):
                os.remove(tmp_ckpt)

    # Сохраняем CSV и JSON
    df = pd.DataFrame(results)
    df.to_csv(grid_csv_path, index=False)

    best_hp_path = os.path.join(EXPERIMENTS_DIR, 'best_hp_extended.json')
    with open(best_hp_path, 'w') as f:
        json.dump(best_hp, f, indent=2)

    # Перезаписываем стандартный best_hp.json, чтобы main
    standard_best_path = os.path.join(EXPERIMENTS_DIR, 'best_hp.json')
    with open(standard_best_path, 'w') as f:
        json.dump(best_hp, f, indent=2)

    # Также обновим общий файл best_all_hp.json
    all_best_path = os.path.join('experiments', 'best_all_hp.json')
    if os.path.exists(all_best_path):
        with open(all_best_path) as f:
            all_best = json.load(f)
    else:
        all_best = {}
    all_best['PolReg'] = best_hp
    with open(all_best_path, 'w') as f:
        json.dump(all_best, f, indent=2)

    print(f"\n[PolReg Extended] Лучшие гиперпараметры: {best_hp}")
    print(f"[PolReg Extended] Val MSE: {best_val_mse:.6f}")
    print(f"Результаты сохранены в {EXPERIMENTS_DIR}/")
    return best_hp


def main():
    device = get_device()
    print(f"Устройство: {device}")

    train_data, val_data = load_data()
    print(f"Train snapshots: {len(train_data)}, Val snapshots: {len(val_data)}")

    best_hp = grid_search_extended(train_data, val_data, device)
    print("\nГотово! Теперь запустите финальное обучение для PolReg:")
    print("  python run_experiments.py final")


if __name__ == '__main__':
    main()