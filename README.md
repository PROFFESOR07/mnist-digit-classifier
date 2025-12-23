#  MNIST Digit Classification Pipeline

**Goal:** Build an end-to-end machine learning pipeline that takes an image of a handwritten digit and outputs the predicted digit as text.

---

##  What This Project Does
- Trains a **Convolutional Neural Network (CNN)** on the MNIST dataset
- Implements a clear **pipeline**:
  - setup → data loading → training → evaluation → inference
- Takes an **image as input** (MNIST test image)
- Outputs the **predicted digit as text**

---

##  Dataset
- **MNIST handwritten digit dataset** (0–9)
- 28×28 grayscale images
- Loaded using `torchvision.datasets.MNIST` (official loader)

---

##  Model
- Simple CNN with:
  - 2 convolution layers
  - ReLU activations
  - Max pooling
  - Fully connected classifier
- Loss: CrossEntropyLoss  
- Optimizer: Adam

---

## ▶ How to Run

1. Install dependencies:
```bash
pip install -r requirements.txt
```
2. Train the model
```bash
python train.py
```
3. Run inference
```bash
python infer.py
```
This will:

->Randomly select an MNIST test image
->Display the image
->Print the predicted digit as text

---

## Project Structure
```text
mnist-digit-classifier/
├── utils.py        # Data loading & preprocessing
├── model.py        # CNN architecture
├── train.py        # Training & evaluation pipeline
├── infer.py        # Inference on a single image
├── requirements.txt
└── README.md
```
---

## Takeaway

This project demonstrates that a cleanly structured ML pipeline with a simple CNN can effectively perform handwritten digit recognition, while clearly separating training and inference stages as required.

