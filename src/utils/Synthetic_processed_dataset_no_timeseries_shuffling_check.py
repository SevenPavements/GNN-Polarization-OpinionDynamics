# Проверка, что в processed датасет все записалось нормально

import torch
import sys
import os

# Добавляем корень проекта в пути
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, project_root)

processed_dir = os.path.join(project_root, 'data', 'processed', 'Synthetic_processed_no_timeseries_shuffling')

# 1. Проверяем наличие файлов
expected_files = ['train.pt', 'val.pt', 'test.pt', 'edge_index.pt', 'opinions_full.pt', 'info.json']
for f in expected_files:
    path = os.path.join(processed_dir, f)
    print(f"{'good' if os.path.exists(path) else 'BAD'} {path}")

# 2. Грузим и смотрим
train_data = torch.load(os.path.join(processed_dir, 'train.pt'), weights_only=False)
val_data   = torch.load(os.path.join(processed_dir, 'val.pt'), weights_only=False)
test_data  = torch.load(os.path.join(processed_dir, 'test.pt'), weights_only=False)
edge_index = torch.load(os.path.join(processed_dir, 'edge_index.pt'), weights_only=False)
opinions   = torch.load(os.path.join(processed_dir, 'opinions_full.pt'), weights_only=False)

print(f"\nТип train_data: {type(train_data)}")
print(f"Длина train_data: {len(train_data)}")
print(f"Тип первого элемента: {type(train_data[0])}")

# 3. Содержимое одного снимка
snap0 = train_data[0]
print(f"\nПример снимка (train[0]):")
print(f"  x.shape:      {snap0.x.shape}")           # ожидаем (100, 12)
print(f"  edge_index.shape: {snap0.edge_index.shape}") # ожидаем (2, 2*E)
print(f"  y.shape:      {snap0.y.shape}")            # ожидаем (100, 12)
print(f"  x[0,:5]:      {snap0.x[0,:5]}")            # первые 5 компонент первого узла
print(f"  y[0,:5]:      {snap0.y[0,:5]}")
print(f"  x.dtype:      {snap0.x.dtype}")
print(f"  y.dtype:      {snap0.y.dtype}")

# 4. Проверяем, что y[t] == x[t+1]
t = 5  # какой-нибудь индекс в пределах train
snap_t = train_data[t]
if t + 1 < len(train_data):
    snap_next = train_data[t+1]
    if torch.allclose(snap_t.y, snap_next.x):
        print(f"\nВременная согласованность: train[{t}].y == train[{t+1}].x")
    else:
        print(f"\nОШИБКА: train[{t}].y != train[{t+1}].x")
else:
    # последний снимок train; проверим с первым val
    snap_next = val_data[0]
    if torch.allclose(snap_t.y, snap_next.x):
        print(f"\nВременная согласованность на границе train/val: train[{t}].y == val[0].x")
    else:
        print(f"\nОШИБКА на границе train/val: train[{t}].y != val[0].x")

# 5. Проверка edge_index
print(f"\nedge_index.shape: {edge_index.shape}")
print(f"edge_index[:,:5]:\n{edge_index[:,:5]}")
print(f"edge_index.min(): {edge_index.min()}, max(): {edge_index.max()}")  # должно быть 0..99
print(f"Уникальных рёбер: {edge_index.shape[1] // 2} (ненаправленный граф)")

# 6. Проверка полного тензора мнений
print(f"\nopinions_full.shape: {opinions.shape}")  # ожидаем (100, 30, 12)
print(f"opinions_full[0, 0, :5]: {opinions[0, 0, :5]}")

# сравнение с train_data[0].x
if torch.allclose(opinions[:, 0, :], train_data[0].x):
    print("opinions_full[:,0,:] совпадает с train[0].x")
else:
    print("ОШИБКА opinions_full[:,0,:] НЕ совпадает с train[0].x")

# совпадение мнений для снимка 1
snapshot_index = 1
if snapshot_index < opinions.shape[1] - 1:
    if torch.allclose(opinions[:, snapshot_index, :], train_data[snapshot_index].x):
        print(f"opinions_full[:,{snapshot_index},:] совпадает с train[{snapshot_index}].x")
    else:
        print(f"ОШИБКА opinions_full[:,{snapshot_index},:] НЕ совпадает с train[{snapshot_index}].x")

# 7. Проверка разбиения (количество снимков)
print(f"\nВсего снимков: {len(train_data) + len(val_data) + len(test_data)}")
print(f"Должно быть:    {opinions.shape[1] - 1}")
print("===")
print("Если ошибок нет - данные готовы к обучению")