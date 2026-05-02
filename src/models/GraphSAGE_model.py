import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

class GraphSAGERegression(nn.Module):
    """
    GraphSAGE для прогнозирования мнений (регрессия).
    Используется агрегация 'mean' (как в оригинальной статье для больших графов).
    """
    def __init__(self, in_channels=1, hidden_channels=64, dropout=0.5):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr='mean')
        self.conv2 = SAGEConv(hidden_channels, hidden_channels, aggr='mean')
        self.reg_head = nn.Linear(hidden_channels, 1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.dropout(x)

        x = self.conv2(x, edge_index)
        x = F.relu(x)

        out = self.reg_head(x)
        return out.squeeze(-1)