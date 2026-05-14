import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class PolarizedConv(MessagePassing):
    """
    Слой поляризованной свёртки с единой матрицей W для сообщений и инерции.
    Внимание – многоголовое, свёрнутое в скаляр через конкатенацию и линейный слой.
    Согласие – одноголовое, основано на косинусном сходстве исходных мнений.

    Аргументы:
        in_channels: размерность входного скрытого представления h
        out_channels: размерность выходного скрытого представления (и размерность общей матрицы W)
        heads: число голов внимания
        opinion_dim: размерность вектора исходных мнений (для s_uv)
        dropout: dropout на весах внимания (не на сообщениях)
        negative_slope: параметр LeakyReLU для внимания
    """
    def __init__(self, in_channels, out_channels, heads=4,
                 dropout=0.0, negative_slope=0.2):
        super().__init__(aggr='add', node_dim=0)
        self.heads = heads
        self.out_channels = out_channels
        self.dropout = dropout

        # Общая матрица для сообщений и собственной инерции
        self.lin = nn.Linear(in_channels, out_channels, bias=False)

        # Проекция для многоголового внимания
        self.lin_att = nn.Linear(in_channels, heads * out_channels, bias=False)

        # Обучаемые параметры внимания (внутри каждой головы)
        self.att_src = nn.Parameter(torch.empty(1, heads, out_channels))
        self.att_dst = nn.Parameter(torch.empty(1, heads, out_channels))
        self.leaky_relu = nn.LeakyReLU(negative_slope)

        # Проекция для сведения голов в один скаляр
        self.att_proj = nn.Linear(heads, 1, bias=False)

        self.reset_parameters()

    def reset_parameters(self):
        gain_leaky = nn.init.calculate_gain('leaky_relu', self.leaky_relu.negative_slope)
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.xavier_uniform_(self.lin_att.weight, gain=gain_leaky)
        nn.init.xavier_uniform_(self.att_src)
        nn.init.xavier_uniform_(self.att_dst)
        nn.init.xavier_uniform_(self.att_proj.weight)

    def forward(self, h, opinion, edge_index):
        # h: (N, in_channels) – скрытое состояние узлов
        # opinion: (N, opinion_dim) – исходные мнения (для согласия)

        # === 1. Общее линейное преобразование (сообщение = инерция) ===
        msg = self.lin(h)  # (N, out_channels)

        # === 2. Многоголовое внимание (α_uv) → скаляр ===
        x_att = self.lin_att(h).view(-1, self.heads, self.out_channels)  # (N, H, C)
        x_att_src = x_att[edge_index[0]]  # (E, H, C)
        x_att_dst = x_att[edge_index[1]]  # (E, H, C)

        # Сырые веса для каждой головы
        alpha_heads = self.leaky_relu(
            (x_att_src * self.att_src).sum(dim=-1) + (x_att_dst * self.att_dst).sum(dim=-1)
        )  # (E, H)

        # Dropout на головы внимания
        alpha_heads = F.dropout(alpha_heads, p=self.dropout, training=self.training)

        # Конкатенация голов и проекция в один скаляр
        alpha_raw = self.att_proj(alpha_heads).squeeze(-1)  # (E,)

        # Softmax по соседям каждого узла
        edge_weights = softmax(alpha_raw, edge_index[1])  # (E,) – все положительные

        # === 3. Cогласие (s_uv) ===
        opinion_norm = F.normalize(opinion, p=2, dim=-1)           # (N, opinion_dim)
        cos_sim = (opinion_norm[edge_index[0]] * opinion_norm[edge_index[1]]).sum(dim=-1)  # (E,)
        s_uv = torch.tanh(3.0 * cos_sim)  # (E,)

        # === 4. Итоговый знаковый вес ===
        signed_weight = edge_weights * s_uv  # (E,)

        # === 5. Передача сообщений ===
        # В качестве исходных векторов передаём msg (одинаковые для src и dst)
        out = self.propagate(
            edge_index,
            x=(msg, msg),
            signed_weight=signed_weight,
            self_vec=msg          # инерция = собственному представлению
        )
        # out уже имеет форму (N, out_channels)
        return out

    def message(self, x_j, x_i, signed_weight):
        # x_j: (E, out_channels) – сообщение соседа
        # x_i: (E, out_channels) – сообщение самого узла
        diff = x_j - x_i                                 # (E, out_channels)
        # signed_weight: (E,) -> (E, 1)
        return signed_weight.unsqueeze(-1) * diff        # (E, out_channels)

    def update(self, aggr_out, self_vec):
        # aggr_out: (N, out_channels) – сумма взвешенных разностей от соседей
        # self_vec: (N, out_channels) – собственное состояние
        return aggr_out + self_vec


class PolRegGNN(nn.Module):
    """
    Нейросеть поляризованной динамики мнений.

    Параметры:
        in_channels: размерность вектора мнений (1 для скаляра, >1 для многомерного)
        hidden_channels: размерность скрытого представления (одно число, не зависит от голов)
        num_layers: количество слоёв PolarizedConv
        heads: число голов внимания в каждом слое
        dropout: dropout между слоями
    """
    def __init__(self, in_channels=1, hidden_channels=16, num_layers=2,
                 dropout=0.5, heads=4):
        super().__init__()
        self.embed = nn.Linear(in_channels, hidden_channels)
        self.num_layers = num_layers
        self.dropout = dropout

        # Стек поляризованных слоёв
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                PolarizedConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,   # сохраняем размерность
                    heads=heads,
                    # opinion_dim=in_channels,        # размерность исходных мнений
                    dropout=dropout
                )
            )

        # Выходной слой: предсказание мнений той же размерности
        self.reg_head = nn.Linear(hidden_channels, in_channels)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.embed.weight)
        if self.embed.bias is not None:
            nn.init.zeros_(self.embed.bias)
        nn.init.xavier_uniform_(self.reg_head.weight)
        if self.reg_head.bias is not None:
            nn.init.zeros_(self.reg_head.bias)

    def forward(self, x, edge_index):
        """
        x: (N, in_channels) – текущие мнения узлов
        edge_index: (2, E)
        Возвращает: (N, in_channels) – предсказанные мнения на следующем шаге
        """
        opinion = x  # исходные мнения для коэффициента согласия

        # Входное преобразование с нелинейностью
        h = self.embed(x)
        h = F.relu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)

        # Поляризованные слои
        for conv in self.convs:
            h_new = conv(h, opinion, edge_index)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h_new

        # Выходной слой
        out = self.reg_head(h)   # (N, in_channels)
        return out