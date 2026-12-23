import os, gzip, struct, hashlib, json, urllib.request
from datetime import datetime, timezone
import numpy as np

RAW_DIR = "data/raw"
LOG_DIR = "results"
LOG_PATH = os.path.join(LOG_DIR, "data_verification_log.json")

FILES = {

    'train_images': {
        'url': 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-images-idx3-ubyte.gz',
        'md5': '8d4fb7e6c68d591d4c3dfef9ec88bf0d'
    },

    'train_labels': {
        'url': 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/train-labels-idx1-ubyte.gz',
        'md5': '25c81989df183df01b3e8a0aad5dffbe'
    },

    'test_images': {
        'url': 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-images-idx3-ubyte.gz',
        'md5': 'bef4ecab320f06d8554ea6380940ec79'
    },

    'test_labels': {
        'url': 'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/t10k-labels-idx1-ubyte.gz',
        'md5': 'bb300cfdad3c16e7a12a480ee83cd310'
    },
}

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def download(url, dst):
    if os.path.exists(dst):
        print(f"Файл уже существует: {dst}")
        return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    print(f"Скачивание {url}...")
    urllib.request.urlretrieve(url, tmp)
    os.replace(tmp, dst)
    return True

def read_idx_images(path):
    with gzip.open(path, "rb") as f:
        magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051, f"Неверный magic number: {magic}"
        buf = f.read()
    data = np.frombuffer(buf, dtype=np.uint8)
    return data.reshape(num, rows, cols)

def read_idx_labels(path):
    with gzip.open(path, "rb") as f:
        magic, num = struct.unpack(">II", f.read(8))
        assert magic == 2049, f"Неверный magic number: {magic}"
        buf = f.read()
    data = np.frombuffer(buf, dtype=np.uint8)
    return data

def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    log = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "Fashion-MNIST (D8)",
        "license": "MIT",
        "files": {},
    }

    paths = {}
    for name, meta in FILES.items():
        dst = os.path.join(RAW_DIR, f"{name}.gz")
        downloaded = download(meta["url"], dst)
        paths[name] = dst
        
        got_md5 = md5(dst)
        got_sha = sha256(dst)
        size = os.path.getsize(dst)
        
        log["files"][name] = {
            "url": meta["url"],
            "downloaded_now": downloaded,
            "size_bytes": size,
            "md5": got_md5,
            "md5_expected": meta["md5"],
            "md5_ok": got_md5 == meta["md5"],
            "sha256": got_sha,
        }
        print(f"{name}: {size} байт, MD5 совпадает: {got_md5 == meta['md5']}")

    X_train = read_idx_images(paths["train_images"])
    y_train = read_idx_labels(paths["train_labels"])
    X_test = read_idx_images(paths["test_images"])
    y_test = read_idx_labels(paths["test_labels"])

    checks = {
        "train_images_shape": list(X_train.shape),
        "test_images_shape": list(X_test.shape),
        "train_count_ok": X_train.shape[0] == 60000,
        "test_count_ok": X_test.shape[0] == 10000,
        "image_size_ok": X_train.shape[1:] == (28, 28),
        "train_labels_in_range": bool(np.all((y_train >= 0) & (y_train <= 9))),
        "test_labels_in_range": bool(np.all((y_test >= 0) & (y_test <= 9))),
        "train_label_counts": np.bincount(y_train, minlength=10).tolist(),
        "pixel_min": int(min(X_train.min(), X_test.min())),
        "pixel_max": int(max(X_train.max(), X_test.max())),
    }
    log["checks"] = checks

    # Сохраняем журнал
    with open(LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    print("\n--- Результаты проверки ---")
    for k, v in checks.items():
        print(f"{k}: {v}")
    print(f"\nЖурнал сохранен в {LOG_PATH}")

if __name__ == "__main__":
    main()