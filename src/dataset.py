import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader

def get_data_loaders():
    transform = transforms.ToTensor()

    train_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = torchvision.datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=100,
        shuffle=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=100,
        shuffle=False
    )
    return train_loader,test_loader

train_loader,test_loader=get_data_loaders()
images,labels=next(iter(train_loader))

print(images.shape,labels.shape)