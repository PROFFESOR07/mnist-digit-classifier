from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_mnist_dataloaders(batch_size=64):
    """
    Loads MNIST dataset and returns train and test DataLoaders.
    """

    # Define transformations
    transform = transforms.Compose([
        transforms.ToTensor(),               # Convert image to tensor
        transforms.Normalize((0.1307,), (0.3081,))  # Normalize MNIST
    ])

    # Load training dataset
    train_dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    # Load test dataset
    test_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, test_loader
