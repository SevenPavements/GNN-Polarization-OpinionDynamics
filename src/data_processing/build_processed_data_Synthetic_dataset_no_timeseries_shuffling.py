import json
import numpy as np
import torch
import pandas as pd
from torch_geometric.data import Data
import os

def load_edges(edges_path):
    """Загружает статический граф из edges.csv, возвращает edge_index в формате torch_geometric."""
    df = pd.read_csv(edges_path)  # колонки source, target, type
    src = df['source'].values - 1
    dst = df['target'].values - 1
    # Т.к. граф ненаправленный и в файле только src < dst, добавляем обратные рёбра
    edge_index = torch.tensor(
        np.concatenate([np.stack([src, dst], axis=0),
                        np.stack([dst, src], axis=0)], axis=1),
        dtype=torch.long
    )
    return edge_index

def load_opinions(json_path):
    """Парсит user_opinions_vectors.json, возвращает np.array (N_users, T, d)."""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    users_opinions = []
    for user_entry in data['users']:
        for user_id, days_data in user_entry.items():
            users_opinions.append(np.array(days_data, dtype=np.float32))

    opinions = np.array(users_opinions)  # shape (100, 30, 12)
    return opinions

def build_snapshots(opinions, edge_index):
    """
    Создаёт список Data‑объектов: для каждого t от 0 до T-2
    x = opinions[:, t, :], y = opinions[:, t+1, :]
    """
    N, T, d = opinions.shape
    snapshots = []
    for t in range(T - 1):
        x = torch.tensor(opinions[:, t, :])
        y = torch.tensor(opinions[:, t+1, :])
        snapshots.append(Data(x=x, edge_index=edge_index, y=y))
    return snapshots

def split_snapshots_chronologically(snapshots, train_frac=0.6, val_frac=0.2):
    """
    Делит список снимков по времени без перемешивания.
    """
    n = len(snapshots)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    train = snapshots[:n_train]
    val = snapshots[n_train:n_train+n_val]
    test = snapshots[n_train+n_val:]
    return train, val, test

def main():
    # Пути к данным
    base_dir = os.path.dirname(os.path.abspath(__file__))  # ../src/data_processing
    project_root = os.path.abspath(os.path.join(base_dir, '..', '..'))

    path_to_raw = os.path.join(project_root, 'data', 'raw', 'Synthetic_raw')
    path_to_processed = os.path.join(project_root, 'data', 'processed', 'Synthetic_processed_no_timeseries_shuffling')

    edges_file = os.path.join(path_to_raw, 'edges.csv')
    opinions_file = os.path.join(path_to_raw, 'user_opinions_vectors.json')

    # Загрузка
    edge_index = load_edges(edges_file)
    opinions = load_opinions(opinions_file)   # (100, 30, 12)

    # Создаём выходную директорию
    os.makedirs(path_to_processed, exist_ok=True)

    # Сохраняем полный тензор мнений на случай последующей обработки RNN/LSTM
    torch.save(torch.tensor(opinions), os.path.join(path_to_processed, 'opinions_full.pt'))

    # Строим снимки
    snapshots = build_snapshots(opinions, edge_index)

    # Разбиваем хронологически
    train, val, test = split_snapshots_chronologically(snapshots, train_frac=0.6, val_frac=0.2)

    # Сохраняем списки Data
    torch.save(train, os.path.join(path_to_processed, 'train.pt'))
    torch.save(val, os.path.join(path_to_processed, 'val.pt'))
    torch.save(test, os.path.join(path_to_processed, 'test.pt'))

    # Сохраняем edge_index отдельно
    torch.save(edge_index, os.path.join(path_to_processed, 'edge_index.pt'))

    # Метаинформация
    info = {
        'num_nodes': opinions.shape[0],
        'num_timesteps': opinions.shape[1],
        'num_features': opinions.shape[2],
        'train_len': len(train),
        'val_len': len(val),
        'test_len': len(test)
    }
    with open(os.path.join(path_to_processed, 'info.json'), 'w') as f:
        json.dump(info, f, indent=2)

    print(f"Обработано: {len(snapshots)} снимков. Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print("Файлы сохранены в", path_to_processed)

if __name__ == '__main__':
    main()