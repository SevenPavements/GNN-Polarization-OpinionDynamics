import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class GCNRegression(nn.Module):
    """
    GCN для прогнозирования мнений (регрессия).
    Ожидает на вход:
        x: тензор (N, in_channels) – мнения (по умолчанию 1 признак)
        edge_index: тензор (2, E) – рёбра графа
    Возвращает:
        предсказанные мнения (N, 1)
    """
    def __init__(self, in_channels=1, hidden_channels=64, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels)
        self.reg_head = nn.Linear(hidden_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        # Первый свёрточный слой
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        # Второй свёрточный слой
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        # Линейный слой для получения скалярного прогноза
        out = self.reg_head(x)   # (N, 1)
        return out.squeeze(-1)   # (N,) для удобства вычисления MSE