import optuna
import optuna.trial
import matplotlib.pyplot as plt
import os
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import json
import sklearn
import platform
import time
import math
import pandas

from torch.utils.data import DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

from dataset import FashionDataset
from model import LSTMClassifier
from prepare_data import read_idx_images, read_idx_labels, RAW_DIR

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_TRIALS = 15
#N_TRIALS = 1
NUM_EPOCHS = 30
PATIENCE = 5
RESULTS_DIR = "results"

def main():

    os.makedirs(RESULTS_DIR, exist_ok=True)

    train_images_path = os.path.join(RAW_DIR, "train_images.gz")
    train_labels_path = os.path.join(RAW_DIR, "train_labels.gz")
    #test_images_path = os.path.join(RAW_DIR, "test_images.gz")
    #test_labels_path = os.path.join(RAW_DIR, "test_labels.gz")
    
    X_train = read_idx_images(train_images_path)
    y_train = read_idx_labels(train_labels_path)

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=SEED, stratify=y_train)

    train_ds = FashionDataset(X_tr, y_tr)
    val_ds = FashionDataset(X_val, y_val, normalize_stats=(train_ds.mean, train_ds.std))

    def objective(trial):
        try:
            #hidden_size = trial.suggest_categorical("hidden_size", [64, 128, 256])
            hidden_size = 256
            num_layers = trial.suggest_categorical("num_layers", [1, 2, 3])
            dropout = trial.suggest_categorical("dropout", [0.0, 0.1, 0.2, 0.3])
            #fc_hidden = trial.suggest_categorical("fc_hidden", [64, 128, 256])
            fc_hidden = 256
            num_fc_layers = trial.suggest_int("num_fc_layers", 0, 2)
            #batch_size = trial.suggest_categorical("batch_size", [32, 64, 128, 256])
            batch_size = 32
            lr = trial.suggest_float("lr", 3e-4, 1.5e-3, log=True)
            weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-4, log=True)
            
            random.seed(SEED)
            np.random.seed(SEED)
            torch.manual_seed(SEED)
            
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
            
            model = LSTMClassifier(input_size=28, hidden_size=hidden_size, num_classes=10,
                                    num_layers=num_layers, dropout=dropout,
                                    fc_hidden=fc_hidden, num_fc_layers=num_fc_layers).to(device=DEVICE)
            criterion = nn.CrossEntropyLoss()
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            
            best_val_loss = float('inf')
            best_f1 = 0.0
            best_epoch = 0
            f1_at_best_loss = 0.0
            epochs_no_improve = 0      # Счетчик эпох без улучшений
            
            for epoch in range(NUM_EPOCHS):
                model.train() # 1. Переводим модель в режим обучения (включает Dropout)
                train_loss = 0.0
                train_correct = 0
                train_total = 0
                    
                for images, labels in train_loader:
                    images = images.to(DEVICE)
                    labels = labels.to(DEVICE)
                    
                    optimizer.zero_grad()
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    optimizer.step() 
                    train_loss += loss.item() * images.size(0)          # Умножаем на размер батча для точного среднего
                    _, predicted = torch.max(outputs, 1)                # Берем индекс класса с максимальной вероятностью (0-9)
                    train_total += labels.size(0)                       # Считаем общее количество картинок
                    train_correct += (predicted == labels).sum().item() # Считаем сколько угадали
            
                epoch_train_loss = train_loss / len(train_ds)
                epoch_train_acc = train_correct / train_total
            
                model.eval()
                val_loss = 0.0
                val_preds = []
                val_true = []
                with torch.no_grad():
                    for images, labels in val_loader:
                        images = images.to(DEVICE)
                        labels = labels.to(DEVICE)
                        
                        outputs = model(images)
                        loss = criterion(outputs, labels)
                        val_loss += loss.item() * images.size(0)
                        
                        _, predicted = torch.max(outputs, 1)
                        val_preds.extend(predicted.cpu().numpy())
                        val_true.extend(labels.cpu().numpy())
                epoch_val_loss = val_loss / len(val_ds)
                epoch_val_acc = sum([1 for p, t in zip(val_preds, val_true) if p == t]) / len(val_true)
                epoch_val_f1 = f1_score(val_true, val_preds, average='macro')
            
                print(f"Trial {trial.number} | "
                      f"Эпоха {epoch+1}/{NUM_EPOCHS} | "
                      f"Loss (train): {epoch_train_loss:.4f} | Accuracy (train): {epoch_train_acc:.4f} | "
                      f"Loss (validation): {epoch_val_loss:.4f} | Accuracy (validation): {epoch_val_acc:.4f} | F1-score (validation): {epoch_val_f1:.4f}")
                        
                if not math.isfinite(epoch_val_loss):
                    trial.set_user_attr("error", "non-finite val_loss")
                    return float("inf")
            
                if epoch_val_f1 > best_f1:
                    best_f1 = epoch_val_f1
                        
                if epoch_val_loss < best_val_loss:
                    best_epoch = epoch + 1
                    best_val_loss = epoch_val_loss
                    f1_at_best_loss = epoch_val_f1
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    print(f"Нет улучшения Validation Loss уже {epochs_no_improve} эпох.")
                        
                if epochs_no_improve >= PATIENCE:
                    print(f"!!! Early stopping сработал на эпохе {epoch+1}. Обучение остановлено.")
                    break  # Прерываем цикл эпох
            
            trial.set_user_attr("best_f1", best_f1)
            trial.set_user_attr("f1_at_best_loss", f1_at_best_loss)
            trial.set_user_attr("best_epoch", best_epoch)
            trial.set_user_attr("n_epochs_run", epoch + 1)
            return best_val_loss
        except Exception as e:
            trial.set_user_attr("error", str(e))
            return float("inf")

    storage = f"sqlite:///{RESULTS_DIR}/optuna_study_refine.db"
    sampler = optuna.samplers.TPESampler(seed=SEED)
    #optuna.delete_study(study_name="fashion_lstm_v26", storage=storage)
    study = optuna.create_study(direction="minimize", sampler=sampler, storage=storage,
                                study_name="fashion_lstm_v26_refine", load_if_exists=True)
    study.optimize(objective, n_trials=N_TRIALS)

    print("Best value:", study.best_value)
    print("Best params:", study.best_params)
    print("Best user attrs:", study.best_trial.user_attrs)
    print("Number of trials:", len(study.trials))

    best_dict = {"best_params": study.best_params,
                 "best_value": study.best_value,
                 "best_user_attrs": study.best_trial.user_attrs,
                 "n_trials": len(study.trials)}

    with open(f"{RESULTS_DIR}/optuna_best_refine.json", "w", encoding="utf-8") as f:
        json.dump(best_dict, f, indent=2, ensure_ascii=False)

    df = study.trials_dataframe()
    df.to_csv(f"{RESULTS_DIR}/optuna_trials_refine.csv", index=False)
    print(f"Все trials сохранены в {RESULTS_DIR}/optuna_trials_refine.csv ({len(df)} строк)")

    # --- Топ-5 trials по val_loss ---
    completed = [t for t in study.trials if t.value is not None]
    completed.sort(key=lambda t: t.value)
    print("\nТоп-5 trials по val_loss:")
    for t in completed[:5]:
        print(f"  Trial {t.number}: val_loss={t.value:.4f} | best_f1={t.user_attrs.get('best_f1')} | params={t.params}")

if __name__ == "__main__":
    main()