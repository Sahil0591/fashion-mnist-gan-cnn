import torch
import torchvision
import torchvision.transforms as T


def get_fashion_mnist_loaders(data_root="./data", batch_size=64, shuffle_train=True):
    transform = T.Compose([T.ToTensor(), T.Normalize((0.5,), (0.5,))])

    trainset = torchvision.datasets.FashionMNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    testset = torchvision.datasets.FashionMNIST(
        root=data_root, train=False, download=True, transform=transform
    )

    trainloader = torch.utils.data.DataLoader(
        trainset, batch_size=batch_size, shuffle=shuffle_train
    )
    testloader = torch.utils.data.DataLoader(
        testset, batch_size=batch_size, shuffle=False
    )

    return trainloader, testloader
