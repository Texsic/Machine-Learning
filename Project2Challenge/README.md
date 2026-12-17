# Project 2 Challenge: Neural Network from Scratch in NumPy

Mohammad implemented a two-layer neural network for MNIST using only NumPy: no TensorFlow, Keras or PyTorch. He wrote the forward pass, the loss, backpropagation and mini-batch gradient descent himself.

Notebook: [`neural_network_from_scratch.ipynb`](neural_network_from_scratch.ipynb)

## Dataset

- MNIST (`mnist_784`) loaded from OpenML with `sklearn.datasets.fetch_openml`.
- 70,000 images, pixel values scaled to [0, 1], split 80/20 into 56,000 training and 14,000 test images (`random_state=42`).

## Architecture

```
Input (784) -> Hidden (128, ReLU) -> Output (10, softmax)
```

## What he implemented

| Component | Implementation |
|---|---|
| Activations | `relu`, `relu_derivative`, and a numerically stable `softmax` (subtracts the row max before `exp`) |
| Labels | `one_hot_encode` for the 10 digit classes |
| Initialization | He initialization for the hidden layer, Xavier-style scaling for the output layer, zero biases |
| Forward pass | `Z1 = X W1 + b1`, `A1 = ReLU(Z1)`, `Z2 = A1 W2 + b2`, `A2 = softmax(Z2)`, with a cache for backprop |
| Loss | Cross-entropy with clipping to avoid `log(0)` |
| Backpropagation | Gradients `dW1`, `db1`, `dW2`, `db2` using `dZ2 = A2 - y` and the ReLU derivative |
| Optimizer | Plain gradient descent parameter updates |
| Training loop | Shuffled mini-batch generator plus a `train_neural_network` function that tracks loss and accuracy per epoch |

Training settings: hidden size 128, learning rate 0.1, 20 epochs, batch size 128.

## Results

From the notebook output:

| Metric | Value |
|---|---|
| Final training accuracy | 0.9870 |
| Test accuracy | 97.16% |
| Final training loss | 0.0529 |

Note: the per-epoch "validation" numbers in the notebook are computed on the same 14,000-image test split, so they are not a separate validation set.

**Tools:** Python, NumPy, scikit-learn (data loading, split, accuracy), matplotlib, seaborn.
