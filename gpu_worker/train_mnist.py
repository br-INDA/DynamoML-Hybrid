import argparse
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 0.001


class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Dropout(0.25), nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--job-id", default="")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise SystemExit("epochs, batch-size and learning-rate must be positive")

    print("Device:", DEVICE)
    if DEVICE.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
        torch.cuda.reset_peak_memory_stats()

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    print("\nLoading MNIST dataset...")
    train_dataset = datasets.MNIST(root=str(DATA_DIR), train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root=str(DATA_DIR), train=False, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = MNIST_CNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    suffix = f"_{args.job_id}" if args.job_id else ""
    metrics_path = RESULTS_DIR / (f"training_metrics{suffix}.csv" if suffix else "training_metrics.csv")
    checkpoint_path = CHECKPOINT_DIR / (f"mnist_cnn{suffix}.pth" if suffix else "mnist_cnn.pth")

    with open(metrics_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "training_loss", "test_accuracy_percent", "epoch_time_seconds", "peak_gpu_memory_mb"])
        for epoch in range(args.epochs):
            start = time.time()
            model.train()
            total_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(DEVICE), labels.to(DEVICE)
                    predictions = model(images).argmax(dim=1)
                    total += labels.size(0)
                    correct += (predictions == labels).sum().item()
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
                peak_memory = torch.cuda.max_memory_allocated() / 1024**2
            else:
                peak_memory = 0
            accuracy = 100 * correct / total
            avg_loss = total_loss / len(train_loader)
            elapsed = time.time() - start
            writer.writerow([epoch + 1, round(avg_loss, 4), round(accuracy, 2), round(elapsed, 2), round(peak_memory, 2)])
            file.flush()
            print(f"Epoch [{epoch + 1}/{args.epochs}] Loss: {avg_loss:.4f} Accuracy: {accuracy:.2f}% Time: {elapsed:.2f}s Peak GPU Memory: {peak_memory:.2f} MB")
            torch.save({"epoch": epoch + 1, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(), "accuracy": accuracy}, checkpoint_path)
    print("\nTraining completed!")
    print("Metrics saved to:", metrics_path)
    print("Checkpoint saved to:", checkpoint_path)


if __name__ == "__main__":
    main()
