
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class T15Dataset(Dataset):

    def __init__(self, X, y, indices, transform=None):

        self.X = X
        self.y = y
        self.indices = indices
        self.transform = transform

    def __len__(self):

        return len(self.indices)

    def __getitem__(self, idx):

        real_idx = self.indices[idx]

        image = self.X[real_idx]
        label = self.y[real_idx]

        image = torch.from_numpy(image.copy())
        image = image.permute(2, 0, 1)
        image = image.float() / 255.0

        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(
            label, dtype=torch.long
        )

        return image, label


def make_loaders(
    X, y,
    train_indices,
    val_indices,
    test_indices,
    batch_size=128,
    seed=42,
    augment=True,
    normalization=None
):

    train_ops = []

    if augment:
        train_ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(64, padding=4)
        ])

    eval_ops = []

    if normalization is not None:
        mean, std = normalization

        train_ops.append(
            transforms.Normalize(mean, std)
        )

        eval_ops.append(
            transforms.Normalize(mean, std)
        )

    train_transform = transforms.Compose(train_ops)
    eval_transform = transforms.Compose(eval_ops)

    train_dataset = T15Dataset(
        X, y, train_indices, train_transform
    )

    val_dataset = T15Dataset(
        X, y, val_indices, eval_transform
    )

    test_dataset = T15Dataset(
        X, y, test_indices, eval_transform
    )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader
