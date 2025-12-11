import torch
import torch.nn as nn
from torch.utils.data import dataloader
from torchvision import datasets , transforms
from model import Digit_Classifier


def train():
    transform = transforms.ToTensor()
    train_data = datasets.MNIST(
        root="data",
        train=True, 
        transform=transform,
        download=True)
    train_loader = DataLoader(
        train_data , 
        batch_size=64, 
        shuffle=True)

    model = DigitClassifier()

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    num_epochs = 5
    for epoch in range(num_epochs):
        total_loss = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")
        torch.save(model.state_dict(),"models/digit_model.pth")


if __name__ == '__main__':
    train()
