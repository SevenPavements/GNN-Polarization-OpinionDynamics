import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class GATRegression(nn.Module):
    """
    Graph Attention Network для прогнозирования мнений (регрессия).
    Параметры аналогичны GCN, используется много голов (heads) в свёртках.
    Выходной слой – линейный, чтобы получить одно число.
    """
    def __init__(
        self,
        in_channels=1,
        hidden_channels=64,
        heads=8,            # число голов внимания
        dropout=0.5,
        attn_dropout=0.0    # дополнительный dropout внутри GATConv
    ):
        super().__init__()
        # Первый слой: каждая голова выдаёт hidden_channels//heads признаков
        self.conv1 = GATConv(
            in_channels,
            hidden_channels // heads,
            heads=heads,
            dropout=attn_dropout
        )
        # Второй слой: объединяем головы конкатенацией или усреднением
        # Здесь используем конкатенацию, затем линейный слой сужает до 1
        self.conv2 = GATConv(
            hidden_channels,
            hidden_channels // heads,
            heads=heads,
            dropout=attn_dropout,
            concat=True   # конкатенируем выходы голов
        )
        self.reg_head = nn.Linear(hidden_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = self.dropout(x)

        x = F.relu(self.conv2(x, edge_index))
        x = self.dropout(x)

        out = self.reg_head(x)
        return out.squeeze(-1)