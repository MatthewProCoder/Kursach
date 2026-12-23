import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import json
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from dataset import FashionDataset
from model import LSTMClassifier
from prepare_data import read_idx_images, read_idx_labels, RAW_DIR

CLASS_NAMES = ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

with open("results/config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

def main():
    hp = config["hyperparams"]
    #en = config["environment"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("Загрузка данных...")
    X_train_full = read_idx_images(os.path.join(RAW_DIR, "train_images.gz"))
    y_train_full = read_idx_labels(os.path.join(RAW_DIR, "train_labels.gz"))

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
    )
    
    train_ds = FashionDataset(X_tr, y_tr)
    val_ds = FashionDataset(X_val, y_val, normalize_stats=(train_ds.mean, train_ds.std))
    
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

    # 2. Загрузка лучшей модели
    print("Загрузка лучшей модели...")
    model = LSTMClassifier(
        input_size=hp["input_size"], 
        hidden_size=hp["hidden_size"],    
        num_layers=hp["num_layers"],       
        num_classes=hp["num_classes"], 
        dropout=hp["dropout"],
        fc_hidden=hp["fc_hidden"],
        num_fc_layers=hp["num_fc_layers"]
    ).to(device)
    
    # Загружаем веса (best_model.pth)
    model.load_state_dict(torch.load("results/best_model.pth", map_location=device))
    model.eval()

    # 3. Прогон по валидационным данным
    print("Тестирование на валидации...")
    val_preds = []
    val_true = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            val_preds.extend(predicted.cpu().numpy())
            val_true.extend(labels.numpy())

    # 4. Метрики
    acc = accuracy_score(val_true, val_preds)
    f1 = f1_score(val_true, val_preds, average='macro')
    print(f"Accuracy (val): {acc:.4f} | Macro-F1 (val): {f1:.4f}")

    # 5. Матрица ошибок
    cm = confusion_matrix(val_true, val_preds)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Матрица ошибок (Validation)')
    #plt.colorbar()
    tick_marks = np.arange(len(CLASS_NAMES))
    plt.xticks(tick_marks, CLASS_NAMES, rotation=45, ha='right')
    plt.yticks(tick_marks, CLASS_NAMES)
    
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.ylabel('Правильный класс')
    plt.xlabel('Предсказанный класс')
    plt.tight_layout()
    plt.savefig('results/confusion_matrix_val.png', dpi=150)
    plt.show()

if __name__ == "__main__":
    main()