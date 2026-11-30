# Handwritten Digit Recognition

A handwritten digit recognition application built using **PyTorch, CNNs, Streamlit, and Docker**.

Draw a digit (0–9) using your mouse, and the trained CNN predicts the digit along with its confidence.

## Features

- CNN trained on the MNIST dataset.
- 98.84% test accuracy.
- Interactive drawing canvas using Streamlit.
- Image preprocessing with bounding-box cropping, resizing, and centering.
- Real-time digit prediction with confidence scores.
- Dockerized application for easy deployment.

## Model Architecture

The CNN consists of:

1. Convolutional layer: 1 → 16 channels.
2. ReLU activation.
3. Max pooling.
4. Convolutional layer: 16 → 32 channels.
5. ReLU activation.
6. Max pooling.
7. Flatten layer.
8. Fully connected layer: 1568 → 10 outputs.

## Project Structure

```text
HANDWRITTEN-DIGIT-RECOGNITION/
│
├── models/
│   └── mnist_cnn.pth
│
├── src/
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   └── preprocess.py
│
├── app.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── README.md
└── .gitignore
```

## Run Locally

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd HANDWRITTEN-DIGIT-RECOGNITION
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Run Using Docker

Build the Docker image:

```bash
docker build -t digit-recognition .
```

Run the container:

```bash
docker run -d -p 8501:8501 --name digit-app digit-recognition
```

Open:

```text
http://localhost:8501
```

Stop the container:

```bash
docker stop digit-app
```

Remove the container:

```bash
docker rm digit-app
```

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Pillow
- Streamlit
- Docker
- MNIST Dataset

## Results

**MNIST Test Accuracy: 98.84%**

The model was evaluated using a separate MNIST test dataset.

---

Built as a hands-on deep learning project to understand CNNs and deploy a trained model as an interactive application.