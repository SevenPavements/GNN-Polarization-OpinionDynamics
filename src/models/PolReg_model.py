import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax

class PolarizedConv(MessagePassing):
    """
    Слой поляризованной свёртки, реализующий:
    h_u' = σ( W_self * h_u + Σ_{v∈N(u)} α_uv * s_uv * (h_v - h_u) )
    где α_uv — положительный attention-вес (после softmax),
    s_uv — коэффициент согласия (гладкая аппроксимация sign),
    принимающий значения в [-1, 1].
    """
    def __init__(self, in_channels, out_channels, heads=1, dropout=0.0,
                 negative_slope=0.2, bias=True):
        super().__init__(aggr='add', node_dim=0)  # агрегация суммой
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout

        # Линейное преобразование для всех узлов
        self.lin = nn.Linear(in_channels, heads * out_channels, bias=False)
        # Параметры внимания
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.leaky_relu = nn.LeakyReLU(negative_slope)

        # Линейное преобразование для собственного состояния
        self.lin_self = nn.Linear(in_channels, heads * out_channels, bias=False)

        if bias:
            self.bias = nn.Parameter(torch.empty(heads * out_channels))
        else:
            self.register_parameter('bias', None)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.lin_self.weight)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x, edge_index):
        # x: (N, in_channels)
        # Применяем линейное преобразование к узлам
        x_src = x_dst = self.lin(x).view(-1, self.heads, self.out_channels)  # (N, H, C)
        x_self = self.lin_self(x).view(-1, self.heads, self.out_channels)

        # Вычисляем коэффициенты внимания (без знака)
        alpha_src = (x_src * self.att_src).sum(dim=-1)   # (N, H)
        alpha_dst = (x_dst * self.att_dst).sum(dim=-1)
        alpha = (alpha_src + alpha_dst) / 2.0            # эвристика среднего
        edge_weights = self.leaky_relu(alpha)

        # Нормализуем веса через softmax по соседям
        edge_weights = softmax(edge_weights, edge_index[1])  # (E, H)

        # Вычисляем коэффициент согласия s_uv (гладкий аналог sign)
        # Нормируем векторы на гиперсфере для стабильности
        x_norm = F.normalize(x_dst, p=2, dim=-1)  # (N, H, C), нормировка по последней оси
        row, col = edge_index
        dot_product = (x_norm[row] * x_norm[col]).sum(dim=-1)  # (E, H) косинусное сходство
        s_uv = torch.tanh(2.0 * dot_product)  # масштабированный tanh, даёт значения в ~[-1, 1]

        # Полный коэффициент влияния (знаковый)
        signed_weights = edge_weights * s_uv  # (E, H)

        # Вызываем механизм MessagePassing
        out = self.propagate(edge_index, x=(x_src, x_dst),
                             signed_weights=signed_weights, x_self=x_self)
        # out: (N, H*out_channels), т.к. heads конкатенируются
        return out

    def message(self, x_j, x_i, signed_weights):
        # x_j: (E, H, C), x_i: (E, H, C)
        diff = x_j - x_i          # (E, H, C)
        msg = signed_weights.unsqueeze(-1) * diff   # поэлементное умножение
        return msg.view(-1, self.heads * self.out_channels)  # (E, H*C)

    def update(self, aggr_out, x_self):
        # aggr_out: (N, H*C)
        # Добавляем собственное линейное преобразование
        x_self_flat = x_self.view(-1, self.heads * self.out_channels)
        output = aggr_out + x_self_flat
        if self.bias is not None:
            output = output + self.bias
        return output


class PolRegGNN(nn.Module):
    """
    Сеть поляризованной динамики мнений.
    Содержит K слоёв PolarizedConv, затем линейный выходной слой для регрессии.
    Выход: предсказанное мнение (скаляр) каждого узла.
    """
    def __init__(self, in_channels=1, hidden_channels=64, num_layers=2,
                 dropout=0.5, heads=4):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        # Входной слой преобразует исходное мнение в скрытое представление
        self.embed = nn.Linear(in_channels, hidden_channels)

        # Стек поляризованных слоёв
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                PolarizedConv(hidden_channels, hidden_channels // heads,
                              heads=heads, dropout=dropout)
            )

        # Выходной слой: из скрытого представления в скаляр
        self.reg_head = nn.Linear(hidden_channels, 1)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.embed.weight)
        if self.embed.bias is not None:
            nn.init.zeros_(self.embed.bias)
        nn.init.xavier_uniform_(self.reg_head.weight)
        if self.reg_head.bias is not None:
            nn.init.zeros_(self.reg_head.bias)

    def forward(self, x, edge_index):
        # x: (N, in_channels)
        h = self.embed(x)          # (N, hidden)
        h = F.dropout(h, p=self.dropout, training=self.training)

        for conv in self.convs:
            h_new = conv(h, edge_index)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h_new

        # Финальное предсказание (мнение на следующем шаге)
        out = self.reg_head(h)     # (N, 1)
        return out.squeeze(-1)     # (N,)