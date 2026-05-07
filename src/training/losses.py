import torch
import torch.nn.functional as F


def mse_loss(pred, target):
    """
    Стандартная среднеквадратичная ошибка (MSE).
    pred, target: тензоры одинаковой формы, например (N, in_channels)
    Возвращает скаляр.
    """
    return F.mse_loss(pred, target)


def variance_loss(predictions, beta=0.1):
    """
    Регуляризатор, штрафующий падение дисперсии предсказаний ниже порога beta.

    Аргументы:
        predictions: тензор (N, d) — предсказанные значения (мнения узлов).
        beta: минимально допустимый уровень средней дисперсии по измерениям.

    Возвращает:
        Штраф = max(0, beta - средняя_дисперсия)
    """
    # Дисперсия по каждому измерению (каждая компонента мнения)
    var_per_dim = torch.var(predictions, dim=0) # (d,)
    mean_var = var_per_dim.mean()               # скаляр
    return torch.relu(beta - mean_var)


def combined_loss(pred, target, beta=0.1, lambda_reg=1.0):
    """
    Итоговая функция потерь: MSE + λ * регуляризатор дисперсии.

    Аргументы:
        pred, target: (N, d)
        beta: порог дисперсии
        lambda_reg: вес регуляризатора (λ)
    """
    mse = mse_loss(pred, target)
    var_reg = variance_loss(pred, beta)
    return mse + lambda_reg * var_reg