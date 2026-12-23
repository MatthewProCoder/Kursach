import os, json, time, random, math
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from dataset import FashionDataset
from model import LSTMClassifier
from prepare_data import read_idx_images, read_idx_labels, RAW_DIR
from train_final import PeakMemoryMonitor, BEST_PARAMS, SEED_SPLIT, DEVICE

FRACTIONS = [0.25, 0.5, 1.0]
RESULTS_DIR = "results"
BENCHMARK_PATH = "results/benchmark.json"


def run_train_epoch(model, loader, criterion, optimizer, device):
    """Одна эпоха обучения без подсчёта метрик (нужна только для замера времени/RAM)."""
    model.train()
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- Загрузка данных (test не нужен для benchmark) ---
    train_images_path = os.path.join(RAW_DIR, "train_images.gz")
    train_labels_path = os.path.join(RAW_DIR, "train_labels.gz")
    X_train = read_idx_images(train_images_path)
    y_train = read_idx_labels(train_labels_path)

    # Тот же split, что в train_final (val/test фиксированы)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=SEED_SPLIT, stratify=y_train
    )

    # Статистики нормализации — от ПОЛНОГО train (одни для всех фракций)
    norm = X_tr.astype(np.float32) / 255.0
    MEAN = float(norm.mean())
    STD = float(norm.std())
    del norm

    results = []

    # --- Цикл по фракциям ---
    for frac in FRACTIONS:
        # 1. Подготовка подвыборки (замер времени)
        t_prep = time.perf_counter()

        if frac == 1.0:
            X_sub, y_sub = X_tr, y_tr          # без копирования
        else:
            X_sub, _, y_sub, _ = train_test_split(
                X_tr, y_tr, train_size=frac, stratify=y_tr, random_state=SEED_SPLIT
            )

        sub_ds = FashionDataset(X_sub, y_sub, normalize_stats=(MEAN, STD))
        sub_loader = DataLoader(sub_ds, batch_size=BEST_PARAMS["batch_size"], shuffle=True, num_workers=0)

        prep_time = time.perf_counter() - t_prep

        # 2. Свежая модель и оптимизатор (одинаковая инициализация для всех фракций)
        random.seed(SEED_SPLIT)
        np.random.seed(SEED_SPLIT)
        torch.manual_seed(SEED_SPLIT)

        model = LSTMClassifier(
            input_size=28, num_classes=10,
            hidden_size=BEST_PARAMS["hidden_size"],
            num_layers=BEST_PARAMS["num_layers"],
            dropout=BEST_PARAMS["dropout"],
            fc_hidden=BEST_PARAMS["fc_hidden"],
            num_fc_layers=BEST_PARAMS["num_fc_layers"],
        ).to(DEVICE)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=BEST_PARAMS["lr"],
            weight_decay=BEST_PARAMS["weight_decay"],
        )

        # 3. Замер: 2 эпохи (1-я — прогрев, замеряем 2-ю)
        mon = PeakMemoryMonitor()
        mon.start()

        epoch_times = []
        for e in range(2):
            t_e = time.perf_counter()
            run_train_epoch(model, sub_loader, criterion, optimizer, DEVICE)
            epoch_times.append(time.perf_counter() - t_e)

        mon.stop()
        peak_ram = mon.peak
        measured_epoch_time = epoch_times[1]

        results.append({
            "fraction": frac,
            "n_objects": len(sub_ds),
            "prep_time_sec": float(prep_time),
            "epoch_time_sec": float(measured_epoch_time),
            "peak_ram_bytes": int(peak_ram),
        })

        print(f"frac={frac:.2f} | n={len(sub_ds):5d} | prep={prep_time:.2f}s | "
              f"epoch={measured_epoch_time:.1f}s | peak_RAM={peak_ram / (1024 ** 2):.1f} MB")

    # --- Сохранение ---
    payload = {
        "fractions": FRACTIONS,
        "batch_size": BEST_PARAMS["batch_size"],
        "n_full_train": len(X_tr),
        "results": results,
        "environment": {
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
        },
    }
    with open(BENCHMARK_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nСохранено: {BENCHMARK_PATH}")


if __name__ == "__main__":
    main()