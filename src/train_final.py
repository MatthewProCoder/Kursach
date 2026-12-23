import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, json, math, time, random, shutil
import numpy as np
import torch
import torch.nn as nn
import psutil, threading
import platform, sklearn

from torch.utils.data import DataLoader
from model import LSTMClassifier
from dataset import FashionDataset
from prepare_data import read_idx_images, read_idx_labels, RAW_DIR

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, classification_report

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
FINAL_DIR = "results/final"
SEED_SPLIT = 42
SEEDS = [64, 128, 2048]
#SEEDS = [42]
NUM_EPOCHS = 30
PATIENCE = 5

BEST_PARAMS = {
    "hidden_size": 256,
    "num_layers": 2,
    "dropout": 0.0,
    "fc_hidden": 256,
    "num_fc_layers": 0,
    "batch_size": 32,
    "lr": 0.0011662622885340614,
    "weight_decay": 3.460152822614467e-05
}

CLASS_NAMES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

class PeakMemoryMonitor(threading.Thread):

    def __init__(self, interval=0.2):
        super().__init__(daemon=True)
        self.interval = interval
        self.peak = 0
        self._stop_event = threading.Event()
        self._proc = psutil.Process()

    def run(self):
        while not self._stop_event.is_set():
            rss = self._proc.memory_info().rss
            if rss > self.peak:
                self.peak = rss
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()
        self.join()

def save_history(history, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

def plot_curves(history, seed, path):
    epochs = range(1, len(history['train_loss']) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    # График 1: Функция потерь
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    ax1.set_title(f'Seed {seed} - функция потерь (Loss) по эпохам')
    ax1.set_xlabel('Эпоха')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    
    # График 2: Точность и F1
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train Accuracy')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy')
    ax2.plot(epochs, history['val_f1'], 'g--', label='Validation Macro-F1')
    ax2.set_title(f'Seed {seed} - метрики качества по эпохам')
    ax2.set_xlabel('Эпоха')
    ax2.set_ylabel('Значение')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)

def evaluate_on_loader(model, loader, device):
    model.eval()
    preds, true = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            preds.extend(predicted.cpu().numpy())
            true.extend(labels.cpu().numpy())
    return np.array(preds), np.array(true)

def train_one_seed(seed, train_loader, val_loader, n_train, n_val):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = LSTMClassifier(input_size=28, num_classes=10, hidden_size=BEST_PARAMS['hidden_size'],
                            dropout=BEST_PARAMS['dropout'], fc_hidden=BEST_PARAMS['fc_hidden'],
                            num_layers=BEST_PARAMS['num_layers'],
                            num_fc_layers=BEST_PARAMS['num_fc_layers']).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=BEST_PARAMS["lr"], weight_decay=BEST_PARAMS["weight_decay"])
    best_val_loss = float("inf")
    epoch_best_loss = 0
    f1_at_best_loss = 0.0
    best_val_f1 = 0.0
    epoch_best_f1 = 0
    val_loss_at_best_f1 = float("inf")
    epochs_no_improve = 0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_f1": []}
    model_path = os.path.join(FINAL_DIR, f"seed_{seed}_model.pth") 

    mon = PeakMemoryMonitor()
    mon.start()
    t0 = time.perf_counter()

    for epoch in range(NUM_EPOCHS):
        model.train()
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
        epoch_train_loss = train_loss / n_train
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
        epoch_val_loss = val_loss / n_val
        epoch_val_acc = sum([1 for p, t in zip(val_preds, val_true) if p == t]) / len(val_true)
        epoch_val_f1 = f1_score(val_true, val_preds, average='macro')

        print(f"Seed {seed} | "
              f"Эпоха {epoch+1}/{NUM_EPOCHS} | "
              f"Loss (train): {epoch_train_loss:.4f} | Accuracy (train): {epoch_train_acc:.4f} | "
              f"Loss (validation): {epoch_val_loss:.4f} | Accuracy (validation): {epoch_val_acc:.4f} | F1-score (validation): {epoch_val_f1:.4f}")         

        history['train_loss'].append(float(epoch_train_loss))
        history['train_acc'].append(float(epoch_train_acc))
        history['val_loss'].append(float(epoch_val_loss))
        history['val_acc'].append(float(epoch_val_acc))
        history['val_f1'].append(float(epoch_val_f1))

        if not math.isfinite(epoch_val_loss):
            break

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            epoch_best_loss = epoch + 1
            f1_at_best_loss = epoch_val_f1
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            print(f"Нет улучшения Validation Loss уже {epochs_no_improve} эпох.")

        if epoch_val_f1 > best_val_f1:
            best_val_f1 = epoch_val_f1
            epoch_best_f1 = epoch + 1
            val_loss_at_best_f1 = epoch_val_loss
            torch.save(model.state_dict(), model_path)
            print(f" --> Модель сохранена (F1: {best_val_f1:.4f})")

        if epochs_no_improve >= PATIENCE:
            print(f"!!! Early stopping сработал на эпохе {epoch+1}. Обучение остановлено.")
            break  # Прерываем цикл эпох

    mon.stop()                                        # ДОБАВЛЕНО
    train_time = time.perf_counter() - t0             # ДОБАВЛЕНО
    peak_ram = mon.peak                               # ДОБАВЛЕНО
    n_epochs_run = epoch + 1                          # ДОБАВЛЕНО

    history.update({                                  # ДОБАВЛЕНО
        "best_val_loss": float(best_val_loss),
        "epoch_best_loss": int(epoch_best_loss),
        "f1_at_best_loss": float(f1_at_best_loss),
        "best_val_f1": float(best_val_f1),
        "epoch_best_f1": int(epoch_best_f1),
        "val_loss_at_best_f1": float(val_loss_at_best_f1),
        "n_epochs_run": int(n_epochs_run),
        "train_time_sec": float(train_time),
        "peak_ram_bytes": int(peak_ram),
    })

    metrics = {                                       # ДОБАВЛЕНО
        "seed": int(seed),
        "best_val_loss": float(best_val_loss),
        "epoch_best_loss": int(epoch_best_loss),
        "f1_at_best_loss": float(f1_at_best_loss),
        "best_val_f1": float(best_val_f1),
        "epoch_best_f1": int(epoch_best_f1),
        "val_loss_at_best_f1": float(val_loss_at_best_f1),
        "n_epochs_run": int(n_epochs_run),
        "train_time_sec": float(train_time),
        "peak_ram_bytes": int(peak_ram),
    }

    return metrics, history    

def main():
    os.makedirs(FINAL_DIR, exist_ok=True)

    t_prep = time.perf_counter()

    train_images_path = os.path.join(RAW_DIR, "train_images.gz")
    train_labels_path = os.path.join(RAW_DIR, "train_labels.gz")
    test_images_path = os.path.join(RAW_DIR, "test_images.gz")
    test_labels_path = os.path.join(RAW_DIR, "test_labels.gz")
    
    X_train = read_idx_images(train_images_path)
    y_train = read_idx_labels(train_labels_path)
    X_test = read_idx_images(test_images_path)
    y_test = read_idx_labels(test_labels_path)

    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=SEED_SPLIT, stratify=y_train)

    train_ds = FashionDataset(X_tr, y_tr)
    val_ds = FashionDataset(X_val, y_val, normalize_stats=(train_ds.mean, train_ds.std))
    test_ds = FashionDataset(X_test, y_test, normalize_stats=(train_ds.mean, train_ds.std))
    
    train_loader = DataLoader(train_ds, batch_size=BEST_PARAMS['batch_size'], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BEST_PARAMS['batch_size'], shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BEST_PARAMS['batch_size'], shuffle=False, num_workers=0)

    print(len(train_ds), len(val_ds), len(test_ds))
    print(train_ds.mean, train_ds.std)  # среднее и σ пикселей train (0-1); используются для z-нормализации
    print(np.bincount(y_tr, minlength=10))
    print(np.bincount(y_val, minlength=10))
    print(np.bincount(y_test, minlength=10))

    prep_time = time.perf_counter() - t_prep  

    all_metrics = []
    for seed in SEEDS:
        metrics, history = train_one_seed(seed, train_loader, val_loader, len(train_ds), len(val_ds))
        save_history(history, os.path.join(FINAL_DIR, f"seed_{seed}_history.json"))
        plot_curves(history, seed, os.path.join(FINAL_DIR, f"seed_{seed}_curves.png"))
        
        model_path = os.path.join(FINAL_DIR, f"seed_{seed}_model.pth")
        model = LSTMClassifier(input_size=28, num_classes=10, hidden_size=BEST_PARAMS['hidden_size'],
                                    dropout=BEST_PARAMS['dropout'], fc_hidden=BEST_PARAMS['fc_hidden'],
                                    num_layers=BEST_PARAMS['num_layers'],
                                    num_fc_layers=BEST_PARAMS['num_fc_layers']).to(DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        test_preds, test_true = evaluate_on_loader(model, test_loader, DEVICE)
        test_acc = float(accuracy_score(test_true, test_preds))
        test_f1 = float(f1_score(test_true, test_preds, average='macro'))
        np.save(os.path.join(FINAL_DIR, f"seed_{seed}_test_preds.npy"), test_preds)
        np.save(os.path.join(FINAL_DIR, f"seed_{seed}_test_true.npy"), test_true)
        metrics["test_acc"] = test_acc
        metrics["test_f1"] = test_f1
        print(f"Seed {seed} | test_acc={test_acc:.4f} | test_f1={test_f1:.4f}")

        all_metrics.append(metrics)
        
    agg = {}
    for key in ["best_val_loss", "best_val_f1", "test_acc", "test_f1", "train_time_sec", "peak_ram_bytes"]:
        vals = [m[key] for m in all_metrics]                  # значения метрики по всем seed'ам
        agg[key] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)),
        }
    best_entry = max(all_metrics, key=lambda m: m["best_val_f1"])
    best_seed = best_entry["seed"]
    shutil.copyfile(
        os.path.join(FINAL_DIR, f"seed_{best_seed}_model.pth"),
        os.path.join(FINAL_DIR, "final_model.pth"),
    )
    print("\n=== Итоги по seed'ам ===")
    for m in all_metrics:
        print(f"  Seed {m['seed']}: "
            f"val_loss={m['best_val_loss']:.4f} | val_f1={m['best_val_f1']:.4f} | "
            f"test_acc={m['test_acc']:.4f} | test_f1={m['test_f1']:.4f} | "
            f"time={m['train_time_sec']:.1f}s | "
            f"peak_RAM={m['peak_ram_bytes'] / (1024 ** 2):.1f} MB")

    print("\n=== Агрегат (mean ± std по seed'ам) ===")
    for key in ["best_val_loss", "best_val_f1", "test_acc", "test_f1"]:
        print(f"  {key}: {agg[key]['mean']:.4f} ± {agg[key]['std']:.4f}")

    print(f"\nФинальная модель (по best_val_f1): seed {best_seed}")
    print(f"  final_test_metrics: test_acc={best_entry['test_acc']:.4f} | "
        f"test_f1={best_entry['test_f1']:.4f}")
    

    best_preds = np.load(os.path.join(FINAL_DIR, f"seed_{best_seed}_test_preds.npy"))
    best_true = np.load(os.path.join(FINAL_DIR, f"seed_{best_seed}_test_true.npy"))

    # 10.2. Confusion matrix 10×10
    cm = confusion_matrix(best_true, best_preds)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(f'Матрица ошибок (Test, seed {best_seed})')
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(CLASS_NAMES))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(CLASS_NAMES, rotation=45, ha='right')
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(CLASS_NAMES)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    horizontalalignment='center',
                    color='white' if cm[i, j] > thresh else 'black')

    ax.set_ylabel('Правильный класс')
    ax.set_xlabel('Предсказанный класс')
    fig.tight_layout()
    fig.savefig(os.path.join(FINAL_DIR, 'confusion_matrix_test.png'), dpi=150)
    plt.close(fig)

    # 10.3. Classification report (per-class precision/recall/F1 + macro/weighted avg)
    report = classification_report(best_true, best_preds, target_names=CLASS_NAMES, digits=4)
    with open(os.path.join(FINAL_DIR, 'classification_report_test.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    print("\nClassification report (test):")
    print(report)        

    environment = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "ram_total_bytes": int(psutil.virtual_memory().total),
        "device": str(DEVICE),
    }

    summary = {
        "best_params": BEST_PARAMS,
        "seeds": SEEDS,
        "split": {
            "test_size": 0.2,
            "random_state": SEED_SPLIT,
            "stratify": True,
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_test": len(test_ds),
        },
        "num_epochs": NUM_EPOCHS,
        "patience": PATIENCE,
        "prep_time_sec": float(prep_time),
        "per_seed": all_metrics,
        "aggregate": agg,
        "best_seed": int(best_seed),
        "final_test_metrics": {
            "test_acc": float(best_entry["test_acc"]),
            "test_f1": float(best_entry["test_f1"]),
        },
        "environment": environment,
    }

    summary_path = os.path.join(FINAL_DIR, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSummary сохранён: {summary_path}")

    print("\n=== Сохранённые файлы ===")
    for fname in sorted(os.listdir(FINAL_DIR)):
        fpath = os.path.join(FINAL_DIR, fname)
        print(f"  {fname} ({os.path.getsize(fpath)} байт)")

if __name__ == "__main__":
    main()