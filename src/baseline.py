import numpy as np
import os, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from dataset import FashionDataset
from prepare_data import read_idx_images, read_idx_labels, RAW_DIR

SEED_SPLIT = 42
BASELINE_PATH = "results/baseline.json"
RESULTS_DIR = "results"

def main():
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
    X_tr_flat = train_ds.images.reshape(len(train_ds), -1)
    X_val_flat = val_ds.images.reshape(len(val_ds), -1)
    X_test_flat = test_ds.images.reshape(len(test_ds), -1)

    print()