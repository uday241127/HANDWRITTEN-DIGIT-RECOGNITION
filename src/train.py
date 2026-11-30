import torch
import torch.nn as nn
import torch.optim as optim

from src.dataset import get_data_loaders
from src.model import CNN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model=CNN().to(device)
criterion=nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(),lr=0.001)

epochs=30

train_loader,test_loader=get_data_loaders()

for epoch in range(epochs):
    model.train()
    total_loss=0
    for images,labels in train_loader:
        images=images.to(device)
        labels=labels.to(device)

        outputs=model(images)
        loss=criterion(outputs,labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss+=loss.item()

    avg_loss=total_loss/len(train_loader)
    print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

model.eval()
correct=0
with torch.no_grad():
    for images,labels in test_loader:
        images=images.to(device)
        labels=labels.to(device)
        outputs=model(images)
        predictions=outputs.argmax(dim=1)
        correct+=(predictions==labels).sum().item()

accuracy=(correct/len(test_loader.dataset))*100
print(accuracy,"%")

torch.save(model.state_dict(),"models/mnist_cnn.pth")