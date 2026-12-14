# Basic Neural Network from Scratch

A neural network that classifies handwritten digits (0-9), built with **NumPy only**. No machine learning libraries such as TensorFlow, PyTorch or scikit-learn are used. Forward propagation, backpropagation and gradient descent are all written by hand.

## Results

| Metric | Value |
|---|---|
| Test accuracy (epoch 10) | **97.41%** |
| Best test accuracy (epoch 9) | 97.52% |
| Training loss (epoch 1 → 10) | 0.2345 → 0.0502 |

Training log:

| Epoch | Loss | Test accuracy |
|---|---|---|
| 1 | 0.2345 | 93.32% |
| 2 | 0.1688 | 94.76% |
| 3 | 0.1513 | 95.12% |
| 4 | 0.1026 | 96.76% |
| 5 | 0.0901 | 97.02% |
| 6 | 0.0756 | 97.07% |
| 7 | 0.0666 | 97.27% |
| 8 | 0.0603 | 97.39% |
| 9 | 0.0531 | 97.52% |
| 10 | 0.0502 | 97.41% |

## What This Project Covers

- Forward propagation with ReLU and Softmax activation functions
- Cross-entropy loss and accuracy calculation
- Backpropagation with hand-derived gradients
- Mini-batch gradient descent
- Visualization of the training loss, the accuracy curves and sample predictions

## Tech Stack

Python, NumPy, Matplotlib, Jupyter Notebook

## Dataset

[MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz): 60,000 training images and 10,000 test images of handwritten digits, each 28x28 pixels in grayscale.

Preprocessing:
- Flatten each image into 784 values
- Scale pixel values to the range 0-1
- One-hot encode the training labels

## Model

| Layer | Size | Activation |
|---|---|---|
| Input | 784 | none |
| Hidden | 128 | ReLU |
| Output | 10 | Softmax |

| Setting | Value |
|---|---|
| Loss function | Cross-entropy |
| Optimizer | Mini-batch gradient descent |
| Learning rate | 0.1 |
| Batch size | 64 |
| Epochs | 10 |
| Weight initialization | He initialization (random normal) |
| Bias initialization | Zeros |

## How It Works

1. **Forward pass:** `Z1 = X·W1 + b1`, then `A1 = ReLU(Z1)`, then `A2 = Softmax(A1·W2 + b2)`.
2. **Loss:** cross-entropy between the predicted probabilities and the one-hot labels.
3. **Backward pass:**
   - `dZ2 = (A2 - Y) / batch_size`
   - `dW2 = A1ᵀ · dZ2`
   - `dZ1 = (dZ2 · W2ᵀ) * (Z1 > 0)`
   - `dW1 = Xᵀ · dZ1`
4. **Update:** each weight moves against its gradient, scaled by the learning rate.

## Project Structure

```
.
├── BASIC NEURAL NETWORK FROM SCRATCH.ipynb
├── data/
│   └── mnist.npz        (download separately, not tracked by Git)
├── .gitignore
└── README.md
```

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/<your-username>/<repo-name>.git
   cd <repo-name>
   ```
2. Install the dependencies:
   ```bash
   pip install numpy matplotlib notebook
   ```
3. Download [mnist.npz](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz) and place it in the `data/` folder.
4. Start Jupyter and run all cells in order:
   ```bash
   jupyter notebook
   ```

## Future Improvements

- Add a confusion matrix and inspect the misclassified digits
- Compare different learning rates and hidden layer sizes
- Use a validation split for choosing hyperparameters
- Add a second hidden layer, momentum or the Adam optimizer
- Add regularization such as L2 or dropout

## Author

Sanket Abnave
