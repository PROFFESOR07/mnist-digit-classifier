import torch
import torch.nn as nn
import torch.optim as optim

from utils import get_mnist_dataloaders
from model import CNN


def train():
    # ----------------------------
    # 1. Setup
    # ----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 64
    num_epochs = 5
    learning_rate = 0.001

    # ----------------------------
    # 2. Data
    # ----------------------------
    train_loader, test_loader = get_mnist_dataloaders(batch_size=batch_size)

    # ----------------------------
    # 3. Model, Loss, Optimizer
    # ----------------------------
    model = CNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # ----------------------------
    # 4. Training Loop
    # ----------------------------
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)

        # ----------------------------
        # 5. Evaluation
        # ----------------------------
        model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                _, predicted = torch.max(outputs, 1)

                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Loss: {avg_loss:.4f} "
            f"Test Accuracy: {accuracy:.2f}%"
        )

    # ----------------------------
    # 6. Save Model
    # ----------------------------
    torch.save(model.state_dict(), "mnist_cnn.pth")
    print("Model saved as mnist_cnn.pth")


if __name__ == "__main__":
    train()
