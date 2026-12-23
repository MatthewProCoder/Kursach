import torch
from torch.utils.data import Dataset
import numpy as np

class FashionDataset(Dataset):

    def __init__(self, images, labels, normalize_stats=None):
        self.images = images.astype(np.float32)
        self.labels = labels

        if normalize_stats is None:
            normalized_01 = self.images / 255.0
            self.mean = np.mean(normalized_01)
            self.std = np.std(normalized_01)
        else:
            self.mean, self.std = normalize_stats

        self.images = (self.images / 255.0 - self.mean) / (self.std + 1e-8)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = self.images[index]
        label = self.labels[index]

        image_tensor = torch.tensor(image, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return image_tensor, label_tensor