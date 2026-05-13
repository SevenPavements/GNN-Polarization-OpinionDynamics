import torch
import torch.nn as nn
import numpy as np
import random
import pandas as pd
from tqdm import tqdm
from torch_geometric.data import Data
from src.training.losses import mse_loss, combined_loss
from src.evaluation.metrics import evaluate_all

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def create_model(model_name, hp, in_channels=12):
    # hp - hyperparametrs
    if model_name == 'GCN':
        from src.models.GCN_model import GCNRegression
        model = GCNRegression(in_channels=in_channels,
                              hidden_channels=hp['hidden'],
                              dropout=hp['dropout'])
    elif model_name == 'GAT':
        from src.models.GAT_model import GATRegression
        model = GATRegression(in_channels=in_channels,
                              hidden_channels=hp['hidden'],
                              heads=hp['heads'],
                              dropout=hp['dropout'],
                              attn_dropout=hp.get('attn_drop', 0.0))
    elif model_name == 'GraphSAGE':
        from src.models.GraphSAGE_model import GraphSAGERegression
        model = GraphSAGERegression(in_channels=in_channels,
                                    hidden_channels=hp['hidden'],
                                    dropout=hp['dropout'])
        # Изначально планировал еще и гиперпараметр aggr ввести - max или mean,
        # но в конструкторе захардкожен mean, так что пока не буду это трогать.
    elif model_name == 'PolReg':
        from src.models.PolReg_model import PolRegGNN
        model = PolRegGNN(in_channels=in_channels,
                          hidden_channels=hp['hidden'],
                          num_layers=hp['num_layers'],
                          dropout=hp['dropout'],
                          heads=hp['heads'])
    else:
        raise ValueError(f'Unknown model: {model_name}')
    return model.to(get_device())

def create_loss_fn(model_name, hp):
    if model_name == 'PolReg':
        # Для функции потерь PolReg используем combined_loss с параметрами из hp
        def loss_fn(pred, target):
            return combined_loss(pred, target,
                                 beta=hp['beta'],
                                 lambda_reg=hp['lambda'])
        return loss_fn
    else:
        return mse_loss

def train_one_epoch(model, train_data, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    # перемешиваем порядок снимков
    perm = torch.randperm(len(train_data))
    for idx in perm:
        snap = train_data[idx]
        x = snap.x.to(device)
        edge_index = snap.edge_index.to(device)
        y = snap.y.to(device)
        optimizer.zero_grad()
        pred = model(x, edge_index)
        loss = loss_fn(pred, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)   # умножаем на число узлов для правильного среднего
    return total_loss / (len(train_data) * train_data[0].x.size(0))

@torch.no_grad()
def evaluate_mse(model, data, device):
    model.eval()
    total_mse = 0.0
    total_nodes = 0
    for snap in data:
        x = snap.x.to(device)
        edge_index = snap.edge_index.to(device)
        y = snap.y.to(device)
        pred = model(x, edge_index)
        total_mse += torch.sum((pred - y) ** 2).item()
        total_nodes += y.size(0) * y.size(1)  # N * d
    return total_mse / total_nodes

@torch.no_grad()
def evaluate_on_test(model, test_data, device):
    model.eval()
    all_preds, all_targets, all_x_prev = [], [], []
    for snap in test_data:
        x = snap.x.to(device)
        edge_index = snap.edge_index.to(device)
        y = snap.y.to(device)
        pred = model(x, edge_index)
        all_preds.append(pred.cpu())
        all_targets.append(y.cpu())
        all_x_prev.append(x.cpu())
    preds_tensor = torch.cat(all_preds, dim=0)
    targets_tensor = torch.cat(all_targets, dim=0)
    x_prev_tensor = torch.cat(all_x_prev, dim=0)
    metrics = evaluate_all(preds_tensor, targets_tensor, x_prev=x_prev_tensor)
    return metrics

def train_with_early_stopping(model, train_data, val_data, loss_fn, optimizer,
                              max_epochs=500, patience=20, checkpoint_path=None,
                              history_path=None, device='cpu'):
    best_val_mse = float('inf')
    epochs_no_improve = 0
    best_epoch = 0
    history = []

    for epoch in range(1, max_epochs+1):
        train_loss = train_one_epoch(model, train_data, optimizer, loss_fn, device)
        val_mse = evaluate_mse(model, val_data, device)

        history.append({'epoch': epoch, 'train_loss': train_loss, 'val_mse': val_mse})

        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch
            epochs_no_improve = 0
            if checkpoint_path:
                torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    if history_path:
        pd.DataFrame(history).to_csv(history_path, index=False)

    return best_val_mse, best_epoch, checkpoint_path