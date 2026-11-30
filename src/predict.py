import torch
from src.model import CNN
from src.preprocess import preprocess_image
from functools import lru_cache

device=torch.device("cuda" if torch.cuda.is_available() else "cpu")

@lru_cache(maxsize=1)
def load_model():
    model=CNN().to(device)
    model.load_state_dict(torch.load("models/mnist_cnn.pth",map_location=device,weights_only=True))
    model.eval()
    return model

def predict(image):
    tensor=preprocess_image(image)
    model=load_model()
    tensor=tensor.to(device)
    with torch.no_grad():
        output=model(tensor)
        predictions=output.argmax(dim=1)
        probabilities=torch.softmax(output,dim=1)
        confidence=probabilities.max().item()*100
        return predictions.item(),confidence

if __name__=="__main__":
    from PIL import Image

    img=Image.open("src/dig.png")
    digit,confidence=predict(img)


