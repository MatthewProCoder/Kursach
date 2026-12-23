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

from torch.utils.data import DataLoader

from dataset import FashionDataset
from model import LSTMClassifier
from prepare_data import read_idx_images, read_idx_labels, RAW_DIR #, FILES

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
#torch.cuda.manual_seed_all(SEED) # Если бы был GPU
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

if __name__ == "__main__":

    num_epochs = 30     # Количество эпох
    patience = 5        # Сколько эпох ждать улучшения

    os.makedirs('results', exist_ok=True)

    hyperparams = {
        "batch_size": 128,
        "input_size": 28,
        "hidden_size": 128,
        "num_layers": 2,
        "num_classes": 10,
        "dropout": 0.2,
        "fc_hidden": 128,
        "num_fc_layers": 2,
        "lr": 0.001,
        "weight_decay": 0.00005,
        "num_epochs": num_epochs,
        "patience": patience,
        "seed": SEED,
    }

    try:
        import psutil
        ram_total = psutil.virtual_memory().total
    except ImportError:
        ram_total = None

    environment = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": plt.matplotlib.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "ram_total_bytes": ram_total,
    }

    config = {"hyperparams": hyperparams, "environment": environment}

    with open("results/config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    train_images_path = os.path.join(RAW_DIR, "train_images.gz")
    train_labels_path = os.path.join(RAW_DIR, "train_labels.gz")
    test_images_path = os.path.join(RAW_DIR, "test_images.gz")
    test_labels_path = os.path.join(RAW_DIR, "test_labels.gz")

    X_train = read_idx_images(train_images_path)
    y_train = read_idx_labels(train_labels_path)
    X_test = read_idx_images(test_images_path)
    y_test = read_idx_labels(test_labels_path)

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)

    train_ds = FashionDataset(X_tr, y_tr)
    val_ds = FashionDataset(X_val, y_val, normalize_stats=(train_ds.mean, train_ds.std))
    test_ds = FashionDataset(X_test, y_test, normalize_stats=(train_ds.mean, train_ds.std))

    #print(f'Размер train: {len(train_ds)}')

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    #print(f"Количество батчей в train: {len(train_loader)}")
    #print(f"Количество батчей в val: {len(val_loader)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    #print(f"Используемое устройство: {device}")

    model = LSTMClassifier(input_size=28, hidden_size=128, num_layers=2, num_classes=10, dropout=0.2, fc_hidden=128, num_fc_layers=2).to(device=device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.00005)

    
    best_f1 = 0.0       # Переменные для сохранения лучшего результата
    best_epoch = 0
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': []
    }
    epochs_no_improve = 0      # Счетчик эпох без улучшений
    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        
        model.train() # 1. Переводим модель в режим обучения (включает Dropout)
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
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
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)

                _, predicted = torch.max(outputs, 1)
                val_preds.extend(predicted.cpu().numpy())
                val_true.extend(labels.cpu().numpy())
        epoch_val_loss = val_loss / len(val_ds)
        epoch_val_acc = sum([1 for p, t in zip(val_preds, val_true) if p == t]) / len(val_true)
        epoch_val_f1 = f1_score(val_true, val_preds, average='macro')

        print(f"Эпоха {epoch+1}/{num_epochs} | "
      f"Loss (train): {epoch_train_loss:.4f} | Accuracy (train): {epoch_train_acc:.4f} | "
      f"Loss (validation): {epoch_val_loss:.4f} | Accuracy (validation): {epoch_val_acc:.4f} | F1-score (validation): {epoch_val_f1:.4f}")

        if epoch_val_f1 > best_f1:
            best_f1 = epoch_val_f1
            best_epoch = epoch
            torch.save(model.state_dict(), "results/best_model.pth")
            print(f" --> Модель сохранена (F1: {best_f1:.4f})")

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"Нет улучшения Validation Loss уже {epochs_no_improve} эпох.")

        history['train_loss'].append(epoch_train_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_loss'].append(epoch_val_loss)
        history['val_acc'].append(epoch_val_acc)
        history['val_f1'].append(epoch_val_f1)

        if epochs_no_improve >= patience:
            print(f"!!! Early stopping сработал на эпохе {epoch+1}. Обучение остановлено.")
            break  # Прерываем цикл эпох

    # --- ПОСТРОЕНИЕ ГРАФИКОВ ---
    print("Строим графики...")
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # График 1: Функция потерь
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    ax1.set_title('Функция потерь (Loss) по эпохам')
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # График 2: Точность и F1
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
    ax2.plot(epochs, history['val_f1'], 'g--', label='Validation Macro-F1')
    ax2.set_title('Метрики качества по эпохам')
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Значение')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('results/training_curves.png', dpi=150)
    #plt.show() # Показываем окно с графиком
    plt.close()

    with open("results/history.json", 'w', encoding='utf-8') as f:
        json.dump(history, f, indent=2)