import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import FashionDataset 

def main():
    # Для теста создадим фейковые данные (чтобы не читать реальные файлы)
    # 10 картинок 28x28 и 10 меток
    dummy_images = np.random.randint(0, 256, size=(10, 28, 28))
    dummy_labels = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

    print("Создаем Train датасет...")
    train_ds = FashionDataset(dummy_images, dummy_labels)
    print(f"Размер датасета: {len(train_ds)}")
    print(f"Среднее: {train_ds.mean:.4f}, Std: {train_ds.std:.4f}")
    
    # Проверим один элемент
    img, lbl = train_ds[0]
    print(f"\nФорма тензора картинки: {img.shape}") # Должно быть torch.Size([28, 28])
    print(f"Тип данных картинки: {img.dtype}")     # Должно быть torch.float32
    print(f"Тип данных метки: {lbl.dtype}")        # Должно быть torch.int64

    print("\nСоздаем Test датасет (передаем статистики от трейна)...")
    test_ds = FashionDataset(dummy_images, dummy_labels, normalize_stats=(train_ds.mean, train_ds.std))
    print("Готово!")

    print("\nПроверка DataLoader (создаем батч):")
    loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    for batch_imgs, batch_lbls in loader:
        print(f"Форма батча картинок: {batch_imgs.shape}") # Должно быть torch.Size([4, 28, 28])
        print(f"Форма батча меток: {batch_lbls.shape}")   # Должно быть torch.Size([4])
        break # Смотрим только первый батч

if __name__ == "__main__":
    main()