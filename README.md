# Neural Network from Scratch: Handwritten Digit Classification

A simple neural network that classifies handwritten digits (0-9), built with **NumPy only**. No machine learning libraries are used.

## Features

- Forward propagation with ReLU and Softmax
- Backpropagation written by hand
- Mini-batch gradient descent
- Loss and accuracy tracking
- Confusion matrix and wrong-prediction plots
- Learning rate and hidden layer size experiments

## Tech Stack

Python, NumPy, Matplotlib, Jupyter Notebook

## Dataset

[MNIST](https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz): 60,000 training and 10,000 test images, each 28x28 grayscale.

Preprocessing:
- Flatten each image to 784 values
- Scale pixels to the range 0-1
- One-hot encode the training labels

## Network Architecture

| Layer | Size | Activation |
|---|---|---|
| Input | 784 | - |
| Hidden | 128 | ReLU |
| Output | 10 | Softmax |

## Training Setup

| Setting | Value |
|---|---|
| Loss | Cross-entropy |
| Learning rate | 0.1 |
| Batch size | 64 |
| Epochs | 10 |
| Weight initialization | He (random normal) |

## How to Run

1. Install the dependencies:
   ```bash
   pip install numpy matplotlib notebook
   ```
2. Download `mnist.npz` from the link above and place it in the project folder.
3. Start Jupyter and run all cells in order:
   ```bash
   jupyter notebook nn.ipynb
   ```

## Results

| Metric | Value |
|---|---|
| Final training loss | _add your value_ |
| Training accuracy | _add your value_ |
| Test accuracy | _add your value_ |

### Experiments (5 epochs each)

| Learning rate | Hidden size | Test accuracy |
|---|---|---|
| 0.01 | 128 | _add_ |
| 0.1 | 128 | _add_ |
| 0.5 | 128 | _add_ |
| 0.1 | 32 | _add_ |
| 0.1 | 256 | _add_ |

## Observations

- _Which digit pairs does the model confuse most?_
- _What do the wrongly predicted images have in common?_
- _How did learning rate and hidden size affect accuracy?_

## Future Improvements

- Use a validation split for choosing settings
- Add a second hidden layer
- Add momentum or the Adam optimizer
- Add regularization such as L2 or dropout

## Author

Sanket Abnave
