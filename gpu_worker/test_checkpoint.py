
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parents[1]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MNIST_CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def main():
    checkpoint_path = ROOT / "checkpoints" / "mnist_cnn.pth"

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    test_data = datasets.MNIST(
        root=str(ROOT / "datasets"),
        train=False,
        download=False,
        transform=transform
    )

    model = MNIST_CNN().to(DEVICE)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    image, actual_label = test_data[0]

    with torch.no_grad():
        prediction = model(image.unsqueeze(0).to(DEVICE))
        predicted_label = prediction.argmax(dim=1).item()

    print("Checkpoint loaded successfully!")
    print("Device:", DEVICE)
    print("Saved training epoch:", checkpoint["epoch"])
    print("Saved accuracy:", checkpoint["accuracy"], "%")
    print("Actual digit:", actual_label)
    print("Predicted digit:", predicted_label)
    print("Prediction:", "CORRECT" if actual_label == predicted_label else "INCORRECT")


if __name__ == "__main__":
    main()
