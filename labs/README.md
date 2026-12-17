# Labs

Shorter in-session labs from the bootcamp, kept here when they include Mohammad's own changes and outputs.

| Lab | What it is |
|---|---|
| [`word_embeddings_lab.ipynb`](word_embeddings_lab.ipynb) | Trains 2-dimensional word embeddings with a tiny Keras network |
| [`fashion_mnist_pytorch.ipynb`](fashion_mnist_pytorch.ipynb) | Trains a small PyTorch classifier on Fashion-MNIST with a hand-written train and test loop |

## Word embeddings lab

A code-along lab that shows where word embeddings come from. The network learns to predict the next word in a sentence, and the weights of its 2-unit hidden layer become a 2D embedding for each word.

Steps in the notebook:

1. Define a two-sentence corpus and a 6-word vocabulary, then one-hot encode each word.
2. Build (current word, next word) training pairs.
3. Build a Keras `Sequential` model: `Dense(2)` hidden layer followed by a `Dense(6)` softmax output (32 parameters in total).
4. Plot the hidden-layer weights before training, train for 3,000 epochs with Adam and categorical cross-entropy, and plot them again.

The lab came with example sentences. Mohammad replaced them with his own two sentences and vocabulary (the original lines are still in the notebook as comments) and ran it end to end. The printed embeddings and plots in the notebook come from his run.

How to run: open in Google Colab or Jupyter with TensorFlow installed (`pip install tensorflow numpy pandas matplotlib seaborn`) and run all cells.
