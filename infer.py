import torch
import random
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from model import CNN


def predict_digit_from_mnist(index=None, model_path="mnist_cnn.pth", show_image=True):
    # ----------------------------
    # 1. Setup
    # ----------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load trained model
    model = CNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # ----------------------------
    # 2. Data & Preprocessing
    # ----------------------------
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    test_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    # Pick random index if not provided
    if index is None:
        index = random.randint(0, len(test_dataset) - 1)

    image, true_label = test_dataset[index]

    # Show the image (optional)
    if show_image:
        plt.imshow(image.squeeze(), cmap="gray")
        plt.title(f"True Label: {true_label}")
        plt.axis("off")
        plt.show(block=False)
        plt.pause(2)   # show for 2 seconds
        plt.close()


    # Prepare for model
    image = image.unsqueeze(0).to(device)

    # ----------------------------
    # 3. Inference
    # ----------------------------
    with torch.no_grad():
        output = model(image)
        predicted_digit = torch.argmax(output, dim=1).item()

    return predicted_digit, true_label, index


if __name__ == "__main__":
    predicted, actual, index = predict_digit_from_mnist()

    print(f"Sample Index   : {index}")
    print(f"True Digit     : {actual}")
    print(f"Predicted Digit: {predicted}")
