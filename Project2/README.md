# Project 2: MNIST Digit Classifier with TensorFlow/Keras

Mohammad built and trained a fully connected neural network in Keras that recognizes handwritten digits from the MNIST dataset.

Notebook: [`mnist_neural_network.ipynb`](mnist_neural_network.ipynb)

## Dataset

- MNIST, loaded with `keras.datasets.mnist.load_data()`.
- 60,000 training images and 10,000 test images, each 28 x 28 grayscale.

## Model

| Layer | Details |
|---|---|
| Input | 784 values (flattened 28 x 28 image) |
| Dense | 128 units, ReLU |
| Dropout | 20% |
| Dense | 64 units, ReLU |
| Dense (output) | 10 units, softmax |

Total parameters: 109,386. Compiled with the Adam optimizer and categorical cross-entropy loss. Trained for 15 epochs, batch size 128, with 20% of the training set held out for validation.

## Results

From the notebook output:

| Metric | Value |
|---|---|
| Final training accuracy | 98.82% |
| Final validation accuracy | 97.78% |
| Test accuracy | 97.80% |
| Test loss | 0.0835 |
| Misclassified test images | 220 of 10,000 (2.20% error rate) |

**Tools:** Python, TensorFlow 2.19 / Keras, NumPy, pandas, matplotlib, seaborn, scikit-learn.
