import torch 
from torchvision import datasets , transforms
from torch.utils.data import DataLoader



#dataset creation
def dataset_():
    transform = transforms.ToTensor()
    train_data = datasets.mnist(
        root = './data/MNIST_DATA',
        train= True,
        transform = transform,
        download = True
    )
    test_data = DataLoader(
        test_data,
        batch_size=64
        ,shuffle=True
    )
