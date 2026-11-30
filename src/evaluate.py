import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, classification_report

from src.dataset import get_data_loaders
from src.model import CNN


def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_data_loaders()

    model = CNN().to(device)
    model.load_state_dict(
        torch.load("models/mnist_cnn.pth", map_location=device, weights_only=True)
    )
    model.eval()

    correct = 0
    total = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())

    accuracy = 100 * correct / total

    print(f"Test Accuracy: {accuracy:.2f}%")

    print("\nClassification Report:")
    print(classification_report(all_labels, all_predictions))

    cm = confusion_matrix(all_labels, all_predictions)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.title("MNIST Confusion Matrix")
    plt.show()


if __name__ == "__main__":
    evaluate_model()

