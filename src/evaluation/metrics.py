import torch

# ======================================================================
#                     МЕТРИКИ ТОЧНОСТИ ПРОГНОЗА
# ======================================================================

def mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Среднеквадратичная ошибка (MSE)."""
    return torch.mean((pred - target) ** 2)


def rmse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Корень из среднеквадратичной ошибки (RMSE)."""
    return torch.sqrt(mse(pred, target))


def mae(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Средняя абсолютная ошибка (MAE)."""
    return torch.mean(torch.abs(pred - target))


def mean_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Средняя ошибка (bias) по всем компонентам.
    Большое положительное значение означает систематическое завышение,
    большое отрицательное — занижение.
    """
    return torch.mean(pred - target)


def mean_pearson_corr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Средний коэффициент корреляции Пирсона по всем измерениям (темам).
    pred, target: (N, d)
    Возвращает скаляр — среднее r по темам.
    """
    pred_centered = pred - pred.mean(dim=0, keepdim=True)
    target_centered = target - target.mean(dim=0, keepdim=True)

    cov = (pred_centered * target_centered).sum(dim=0) / (pred.size(0) - 1)
    std_pred = torch.std(pred, dim=0, unbiased=True)
    std_target = torch.std(target, dim=0, unbiased=True)

    r = cov / (std_pred * std_target + 1e-8)
    return r.mean()


def variance_relative_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Относительная ошибка средней дисперсии (покомпонентно).
    var_pred = средняя по темам дисперсия предсказаний,
    var_true = средняя по темам дисперсия истинных значений.
    Метрика: |var_pred - var_true| / var_true.
    """
    var_pred = torch.var(pred, dim=0).mean()
    var_true = torch.var(target, dim=0).mean()
    return torch.abs(var_pred - var_true) / (var_true + 1e-8)


def mean_cosine_pred_test_similarity(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Среднее косинусное сходство между предсказанным и истинным вектором
    для каждого узла (по всем узлам).
    Возвращает значение от -1 до 1 (чем ближе к 1, тем точнее направление).
    """
    pred_norm = torch.nn.functional.normalize(pred, p=2, dim=1)
    target_norm = torch.nn.functional.normalize(target, p=2, dim=1)
    return (pred_norm * target_norm).sum(dim=1).mean()


def mean_cosine_pred_target_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Среднее косинусное расстояние между предсказанным и истинным вектором.
    0 – идеальное совпадение направлений, 2 – полная противоположность.
    """
    return 1.0 - mean_cosine_pred_test_similarity(pred, target)


def accuracy_sign_change(pred: torch.Tensor, target: torch.Tensor,
                         x_prev: torch.Tensor) -> float:
    """
    Доля случаев, где знак предсказанного изменения совпадает со знаком
    реального изменения (по всем узлам и всем темам).
    pred, target, x_prev: тензоры (N, d)
    Возвращает float от 0 до 1.
    """
    pred_change = pred - x_prev
    true_change = target - x_prev
    # Совпадение знака: >0 в обоих или <0 в обоих
    correct = (torch.sign(pred_change) == torch.sign(true_change))
    return correct.float().mean().item()


# ======================================================================
#                     МЕТРИКИ ПОЛЯРИЗАЦИИ
# ======================================================================

def mean_pred_pairwise_cosine_similarity(vectors: torch.Tensor) -> torch.Tensor:
    """
    Среднее косинусное сходство между всеми парами различных узлов
    внутри одного набора векторов.
    Характеризует общую согласованность / поляризацию:
        ~1  – все мнения направлены одинаково (консенсус),
        ~0  – мнения ортогональны,
        <0  – наличие поляризованных групп с противоположными направлениями.
    """
    vec_norm = torch.nn.functional.normalize(vectors, p=2, dim=1)
    cos_sim = vec_norm @ vec_norm.T
    n = cos_sim.size(0)
    mask = ~torch.eye(n, dtype=torch.bool, device=cos_sim.device)
    return cos_sim[mask].mean()


def pairwise_cosine_variance(vectors: torch.Tensor) -> torch.Tensor:
    """
    Дисперсия попарных косинусных сходств внутри набора векторов.
    Низкая дисперсия (все пары примерно одинаково похожи) – консенсус или шум.
    Высокая дисперсия – наличие одновременно очень похожих и очень непохожих пар,
    что указывает на выраженную кластерную структуру (поляризацию).
    """
    vec_norm = torch.nn.functional.normalize(vectors, p=2, dim=1)
    cos_sim = vec_norm @ vec_norm.T
    n = cos_sim.size(0)
    mask = ~torch.eye(n, dtype=torch.bool, device=cos_sim.device)
    return cos_sim[mask].var()


# ======================================================================
#                  АГРЕГИРУЮЩАЯ ФУНКЦИЯ ДЛЯ ОЦЕНКИ
# ======================================================================

def evaluate_all(pred: torch.Tensor, target: torch.Tensor,
                 x_prev: torch.Tensor = None) -> dict:
    """
    Вычисляет все основные метрики и возвращает словарь.
    pred, target: (N, d) – предсказанные и истинные мнения на текущем снимке.
    x_prev: (N, d) – мнения в предыдущий момент времени (для accuracy знака изменения).
    degrees: (N,) – степени узлов в графе (для MAE по группам степеней).
    num_degree_groups: число групп для разбиения по степени.
    """
    results = {}

    # --- Точность ---
    results['RMSE'] = rmse(pred, target).item()
    results['MAE'] = mae(pred, target).item()
    results['ME'] = mean_error(pred, target).item()
    results['PearsonR'] = mean_pearson_corr(pred, target).item()
    results['VarRelError'] = variance_relative_error(pred, target).item()
    results['CosineSim'] = mean_cosine_pred_test_similarity(pred, target).item()
    results['CosineDist'] = mean_cosine_pred_target_distance(pred, target).item()

    if x_prev is not None:
        results['SignChangeAcc'] = accuracy_sign_change(pred, target, x_prev)

    # --- Поляризация ---
    results['PairwiseCosSim_pred'] = mean_pred_pairwise_cosine_similarity(pred).item()
    results['PairwiseCosSim_target'] = mean_pred_pairwise_cosine_similarity(target).item()
    results['PairwiseCosVar_pred'] = pairwise_cosine_variance(pred).item()
    results['PairwiseCosVar_target'] = pairwise_cosine_variance(target).item()

    return results

if __name__ == "__main__":
    # Демонстрация
    N, d = 50, 12
    torch.manual_seed(0)
    pred = torch.randn(N, d) * 0.5
    target = torch.randn(N, d) * 0.5 + 0.1
    x_prev = torch.randn(N, d) * 0.5 - 0.05
    degrees = torch.randint(1, 10, (N,)).float()

    print("=== Метрики ===")
    metrics = evaluate_all(pred, target, x_prev=x_prev)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key:25s}: {value:.4f}")
        else:
            print(f"  {key:25s}: {value}")