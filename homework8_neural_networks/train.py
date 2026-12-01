import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


SEED = 42
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_history():
    return {
        "train_loss": [],
        "train_accuracy": [],
        "evaluation_loss": [],
        "evaluation_accuracy": [],
    }


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    loss_sum = 0.0
    correct = 0
    examples = 0
    for images, labels in loader:
        images = images.to(device)
        targets = labels.float().view(-1, 1).to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        loss_sum += loss.item() * batch_size
        predictions = (torch.sigmoid(logits) >= 0.5).view(-1)
        correct += (predictions == labels.to(device).bool()).sum().item()
        examples += batch_size
    return loss_sum / examples, correct / examples


def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum = 0.0
    correct = 0
    examples = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            targets = labels.float().view(-1, 1).to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            batch_size = images.size(0)
            loss_sum += loss.item() * batch_size
            predictions = (torch.sigmoid(logits) >= 0.5).view(-1)
            correct += (predictions == labels.to(device).bool()).sum().item()
            examples += batch_size
    return loss_sum / examples, correct / examples


def save_history(history, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default=".")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Seed before datasets, loaders, model, and optimizer are constructed.
    set_seed()
    device = torch.device("cpu")

    evaluation_transform = transforms.Compose([
        transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    baseline_train_transform = transforms.Compose([
        transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    augmented_train_transform = transforms.Compose([
        transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.RandomRotation(
            50,
            interpolation=transforms.InterpolationMode.NEAREST,
        ),
        transforms.RandomResizedCrop(
            200,
            scale=(0.9, 1.0),
            ratio=(0.9, 1.1),
            interpolation=transforms.InterpolationMode.BILINEAR,
        ),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    train_dataset = datasets.ImageFolder(data_dir / "train", transform=baseline_train_transform)
    evaluation_dataset = datasets.ImageFolder(data_dir / "test", transform=evaluation_transform)
    assert train_dataset.class_to_idx == {"curly": 0, "straight": 1}, train_dataset.class_to_idx
    assert evaluation_dataset.class_to_idx == {"curly": 0, "straight": 1}, evaluation_dataset.class_to_idx
    assert len(train_dataset) == 800, len(train_dataset)
    assert len(evaluation_dataset) == 201, len(evaluation_dataset)

    loader_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        train_dataset, batch_size=20, shuffle=True, num_workers=0,
        generator=loader_generator,
    )
    evaluation_loader = DataLoader(
        evaluation_dataset, batch_size=20, shuffle=False, num_workers=0,
    )

    model = HairModel().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)
    parameter_count = sum(p.numel() for p in model.parameters())

    baseline = make_history()
    for epoch in range(10):
        train_loss, train_accuracy = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        evaluation_loss, evaluation_accuracy = evaluate(
            model, evaluation_loader, criterion, device
        )
        baseline["train_loss"].append(train_loss)
        baseline["train_accuracy"].append(train_accuracy)
        baseline["evaluation_loss"].append(evaluation_loss)
        baseline["evaluation_accuracy"].append(evaluation_accuracy)
        print(
            f"Baseline epoch {epoch + 1:02d}/10: "
            f"train_loss={train_loss:.6f} train_acc={train_accuracy:.6f} "
            f"eval_loss={evaluation_loss:.6f} eval_acc={evaluation_accuracy:.6f}",
            flush=True,
        )
    save_history(baseline, output_dir / "history_baseline.json")

    # Keep the same dataset, loader, model, optimizer, and evaluation set.
    train_dataset.transform = augmented_train_transform
    augmented = make_history()
    for epoch in range(10):
        train_loss, train_accuracy = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        evaluation_loss, evaluation_accuracy = evaluate(
            model, evaluation_loader, criterion, device
        )
        augmented["train_loss"].append(train_loss)
        augmented["train_accuracy"].append(train_accuracy)
        augmented["evaluation_loss"].append(evaluation_loss)
        augmented["evaluation_accuracy"].append(evaluation_accuracy)
        print(
            f"Augmented epoch {epoch + 1:02d}/10: "
            f"train_loss={train_loss:.6f} train_acc={train_accuracy:.6f} "
            f"eval_loss={evaluation_loss:.6f} eval_acc={evaluation_accuracy:.6f}",
            flush=True,
        )
    save_history(augmented, output_dir / "history_augmented.json")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_to_idx": train_dataset.class_to_idx,
            "architecture": "HairModel",
            "seed": SEED,
        },
        output_dir / "hair_model_final.pt",
    )

    summary = {
        "parameter_count": parameter_count,
        "baseline_train_accuracy_median": round(float(np.median(baseline["train_accuracy"])), 2),
        "baseline_train_loss_population_std": round(float(np.std(baseline["train_loss"], ddof=0)), 3),
        "augmented_evaluation_loss_mean": round(float(np.mean(augmented["evaluation_loss"])), 3),
        "augmented_last_five_evaluation_accuracy_mean": round(float(np.mean(augmented["evaluation_accuracy"][-5:])), 2),
    }
    with open(output_dir / "answers.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nFINAL ANSWERS")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
