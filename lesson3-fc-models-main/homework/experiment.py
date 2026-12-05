import argparse
import csv
import logging
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

# Подключаем исходные файлы из папки преподавателя.
HOMEWORK = Path(__file__).resolve().parent
sys.path.insert(0, str(HOMEWORK.parent))

from fully_connected_basics.datasets import get_mnist_loaders, get_cifar_loaders
from fully_connected_basics.models import FullyConnectedModel


def create_model(input_size, widths, dropout=0.0, momentum=None, activation="relu"):
    """widths — количество нейронов в каждом скрытом слое."""
    layers = []

    for width in widths:
        layers.append({"type": "linear", "size": width})

        if momentum is not None:
            layers.append({"type": "batch_norm"})

        layers.append({"type": activation})

        if dropout > 0:
            layers.append({"type": "dropout", "rate": dropout})

    # Исходный класс сам добавляет выходной слой на 10 классов.
    model = FullyConnectedModel(
        input_size=input_size,
        num_classes=10,
        layers=layers,
    )

    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm1d):
            layer.momentum = momentum

    return model


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Считаем ошибку и долю правильных ответов с фиксированными весами."""
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        scores = model(images)
        total_loss += criterion(scores, labels).item() * len(labels)
        correct += (scores.argmax(dim=1) == labels).sum().item()
        count += len(labels)

    return total_loss / count, correct / count


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def save_curves(history, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    epochs = [row["epoch"] for row in history]

    for ax, metric in zip(axes, ["loss", "accuracy"]):
        for split in ["train", "val", "test"]:
            values = [row[f"{split}_{metric}"] for row in history]
            ax.plot(epochs, values, label=split)
        ax.set_xlabel("Эпоха")
        ax.set_ylabel(metric)
        ax.legend()

    fig.tight_layout()
    fig.savefig(folder / "curves.png")
    plt.close(fig)


def save_weights(model, folder):
    """Отдельная гистограмма весов для каждого линейного слоя."""
    layers = [layer for layer in model.modules() if isinstance(layer, nn.Linear)]
    fig, axes = plt.subplots(
        1, len(layers), figsize=(3 * len(layers), 3), squeeze=False
    )

    for index, layer in enumerate(layers):
        values = layer.weight.detach().cpu().flatten().numpy()
        axes[0, index].hist(values, bins=40)
        axes[0, index].set_title(f"Слой {index + 1}")
        axes[0, index].set_xlabel("Вес")

    fig.tight_layout()
    fig.savefig(folder / "weights.png")
    plt.close(fig)


def run_experiments(group, variants):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mnist", "cifar10"], default="mnist")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--only", help="Запустить одну модель по имени")
    parser.add_argument("--activation", choices=["relu", "tanh", "sigmoid"],
                        default="relu")
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("Число эпох должно быть не меньше 1")
    if args.only:
        variants = [v for v in variants if v["name"] == args.only]
        if not variants:
            parser.error("Проверь имя модели в параметре --only")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.dataset == "mnist":
        source, test_loader = get_mnist_loaders(batch_size=128)
        input_size = 28 * 28
    else:
        source, test_loader = get_cifar_loaders(batch_size=128)
        input_size = 32 * 32 * 3

    # Одни и те же 10% учебных данных оставляем для выбора модели.
    data = source.dataset
    val_size = len(data) // 10
    train_data, val_data = random_split(
        data,
        [len(data) - val_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    check_loaders = {
        "train": DataLoader(train_data, batch_size=256),
        "val": DataLoader(val_data, batch_size=256),
        "test": test_loader,
    }

    root = (HOMEWORK / "results" / group / args.dataset /
            f"{args.activation}_{args.epochs}epochs_{args.only or 'all'}")
    root.mkdir(parents=True, exist_ok=True)
    summary = []

    for config in variants:
        name = config["name"]
        folder = root / name
        folder.mkdir(exist_ok=True)

        # Каждая архитектура получает одинаковый порядок учебных примеров.
        torch.manual_seed(42)
        train_loader = DataLoader(
            train_data, batch_size=128, shuffle=True,
            generator=torch.Generator().manual_seed(42),
        )

        model = create_model(
            input_size,
            config["widths"],
            dropout=config.get("dropout", 0.0),
            momentum=config.get("momentum"),
            activation=args.activation,
        ).to(device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=0.001,
            weight_decay=config.get("weight_decay", 0.0),
        )
        history = []
        train_seconds = 0.0

        for epoch in range(1, args.epochs + 1):
            model.train()

            if config.get("adaptive"):
                # Начинаем с заданного Dropout и снижаем его к последней эпохе.
                rate = config["dropout"] * (
                    1 - (epoch - 1) / max(1, args.epochs - 1)
                )
                for layer in model.modules():
                    if isinstance(layer, nn.Dropout):
                        layer.p = rate

            start = perf_counter()
            for images, labels in train_loader:
                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()            # Очищаем старые градиенты.
                scores = model(images)            # Получаем 10 оценок классов.
                loss = criterion(scores, labels)  # Сравниваем с верной меткой.
                loss.backward()                   # Autograd вычисляет градиенты.
                optimizer.step()                  # Adam обновляет веса.

            if device.type == "cuda":
                torch.cuda.synchronize()
            train_seconds += perf_counter() - start

            row = {"epoch": epoch}
            for split, loader in check_loaders.items():
                error, accuracy = evaluate(model, loader, criterion, device)
                row[f"{split}_loss"] = error
                row[f"{split}_accuracy"] = accuracy

            history.append(row)
            logging.info(
                "%s | эпоха %d/%d | train %.3f | val %.3f | test %.3f",
                name, epoch, args.epochs, row["train_accuracy"],
                row["val_accuracy"], row["test_accuracy"],
            )

        save_csv(folder / "history.csv", history)
        save_curves(history, folder)
        if group == "regularization":
            save_weights(model, folder)

        best = max(history, key=lambda row: row["val_accuracy"])
        summary.append({
            "model": name,
            "parameters": sum(p.numel() for p in model.parameters()),
            "train_seconds": round(train_seconds, 2),
            "best_epoch": best["epoch"],
            "best_val_accuracy": best["val_accuracy"],
            "test_at_best_epoch": best["test_accuracy"],
            "final_train_accuracy": history[-1]["train_accuracy"],
            "final_test_accuracy": history[-1]["test_accuracy"],
        })
        save_csv(root / "summary.csv", summary)

    winner = max(summary, key=lambda row: row["best_val_accuracy"])
    print("Лучшая модель по проверочной точности:", winner["model"])
    print("Папка с результатами:", root)
    return root, summary