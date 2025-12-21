[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/mqq35hGU)
# Neural Network from Scratch: The MLB Project 2 Challenge 

---

## 1) What this project is about

This is the **advanced challenge project** where you'll build a complete **neural network from scratch** using **only NumPy**—no TensorFlow, no Keras, no shortcuts!

You'll implement every component yourself:
- Weight initialization
- Activation functions (ReLU, Softmax)
- Forward propagation (making predictions)
- Cross-entropy loss calculation
- Backward propagation (computing gradients)
- Gradient descent (updating weights)
- Mini-batch training loop
- Model evaluation and visualization

You'll use the same MNIST dataset to recognize handwritten digits, but this time **you're the framework**. You'll write the code that makes deep learning actually work.

By the end, you'll have a **deep, fundamental understanding** of neural networks. When you use TensorFlow or PyTorch in the future, you'll know exactly what's happening under the hood.

---

## 2) Why build from scratch? (The "aha!" moment)

### You'll never take `model.fit()` for granted again

When you use Keras, this single line does magic:
```python
model.fit(X_train, y_train, epochs=10)
```

But **what's actually happening?** In this project, you'll find out by implementing:
- How weights are initialized to prevent vanishing/exploding gradients
- How data flows forward through matrix multiplications and activations
- How the chain rule computes gradients backwards through each layer
- How gradient descent updates billions of parameters efficiently
- How mini-batches balance speed and accuracy

### Deep understanding vs surface-level usage

- **Most projects:** "Import keras, call fit(), get 98% accuracy" 
- **This project:** "Build the neural network engine yourself, understand why it works" 

### Career advantage

In technical interviews and real ML work, you'll be asked:
- "How does backpropagation work?"
- "Why use ReLU instead of sigmoid?"
- "What's the difference between batch and stochastic gradient descent?"

After this project, you'll **actually know** the answers!

---

## 3) What you'll implement (the math made real)

### Architecture
```
Input (784 pixels) → Hidden Layer (128 neurons, ReLU) → Output (10 classes, Softmax)
```

### Forward Propagation
You'll implement the forward pass:
```python
Z1 = X @ W1 + b1          # Linear transformation
A1 = ReLU(Z1)              # Activation (introduce non-linearity)
Z2 = A1 @ W2 + b2          # Linear transformation
A2 = Softmax(Z2)           # Output probabilities
```

### Backward Propagation (the magic!)
Using calculus's **chain rule**, you'll compute gradients:
```python
dZ2 = A2 - Y               # Output layer gradient
dW2 = A1.T @ dZ2 / m       # Weight gradient
db2 = sum(dZ2) / m         # Bias gradient

dA1 = dZ2 @ W2.T           # Hidden layer gradient
dZ1 = dA1 * ReLU'(Z1)      # Apply activation derivative
dW1 = X.T @ dZ1 / m        # Weight gradient
db1 = sum(dZ1) / m         # Bias gradient
```

### Gradient Descent
Update weights to reduce error:
```python
W1 = W1 - learning_rate * dW1
b1 = b1 - learning_rate * db1
W2 = W2 - learning_rate * dW2
b2 = b2 - learning_rate * db2
```

### Training Loop
Orchestrate everything:
```python
for epoch in range(epochs):
    for batch in mini_batches:
        # Forward pass
        predictions = forward_propagation(batch)
        
        # Compute loss
        loss = cross_entropy(predictions, labels)
        
        # Backward pass
        gradients = backward_propagation(batch, labels)
        
        # Update parameters
        parameters = gradient_descent(parameters, gradients)
```

**You'll write every line of this yourself!**

---

## 4) The dataset (same MNIST, different journey)

- **60,000 training images** of handwritten digits
- **10,000 test images**
- **28×28 pixels** per image (784 features)
- **Grayscale** values 0-255 (you'll normalize to 0-1)

The difference? Instead of loading with `keras.datasets.mnist`, you'll:
- Load with `sklearn.datasets.fetch_openml`
- Manually normalize the data
- Implement one-hot encoding yourself
- Handle all preprocessing explicitly

---

## 5) Project files

- **`project_2_nn_from_scratch.ipynb`** (the notebook you'll complete)
- **This README (`README.md`)**: instructions + context

---

## 6) How to open and run in **Google Colab** (recommended)

### Upload the notebook
1. Download the notebook from Canvas
2. Go to <https://colab.research.google.com/>
3. Click **Upload** → select `mnist_neural_network_from_scratch.ipynb`
4. You'll need NumPy, matplotlib, sklearn, and seaborn (all pre-installed in Colab)
5. Click **Runtime → Run all** and complete the TODOs

### Required libraries (already in Colab)
```python
import numpy as np                    # The ONLY library for neural network math
import matplotlib.pyplot as plt       # Visualization
from sklearn.datasets import fetch_openml   # Load MNIST
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns                 # Pretty confusion matrix
```

### Expected runtime
- **Data loading:** ~30 seconds (downloads MNIST)
- **Training:** 2-5 minutes for 20 epochs
- **Total:** ~5-10 minutes end-to-end

---

## 7) How we'll grade (submission criteria)

To receive credit:

1. **Complete ALL TODO sections in the notebook**
   - ✅ Implement ReLU and its derivative
   - ✅ Implement one-hot encoding
   - ✅ Initialize weights and biases (The initialization)
   - ✅ Implement forward propagation
   - ✅ Implement cross-entropy loss
   - ✅ Implement backward propagation (the big one!)
   - ✅ Implement parameter updates
   - ✅ Complete the training loop

2. **The notebook must run end-to-end without errors**
   - Click **Runtime → Restart and run all** before submitting
   - All cells should execute successfully
   - No "NameError" or "AttributeError" messages

3. **Achieve test accuracy of 90% or higher**
   - TensorFlow version hits 97-98%
   - From scratch, **90%+ is excellent** and shows your implementation works!
   - Below 90% usually means a bug in backpropagation

4. **Push your work to your GitHub Classroom repo**
   - If working in Colab:
     - **File → Save a copy in GitHub** → choose your **Classroom repo**
     - Commit message: "Completed neural network from scratch"
     - If this doesn't work, or you can't see your repo, then no worries, upload the notebook manually!
   - Or download `.ipynb` and push with Git:
     ```bash
     git clone <your-classroom-repo-url>
     cd <repo>
     git add mnist_neural_network_from_scratch.ipynb
     git commit -m "Completed challenge project"
     git push origin main
     ```
   - Verify the notebook is in your repo on GitHub

6. **Submit on Canvas**
   - Post your **GitHub username** (e.g., `octocat`)
   - Post your **commit SHA** (the full hex string)
     - Find it: GitHub repo → **Commits** → copy the SHA of your final commit

> Your Canvas submission must include **both** your GitHub username and **exact commit SHA** to get credit.

---

## 8) Tips & common pitfalls

### General debugging
- **Print shapes obsessively:** Use `print(f"Shape: {array.shape}")` everywhere to catch dimension mismatches
- **Test small batches first:** Before training on 60K samples, test your functions on 5-10 samples
- **Check gradients:** Your backward pass gradients should have the same shapes as your weights

### Common mistakes

#### 1. Shape mismatches (the #1 bug)
```python
# Wrong: Z1 shape doesn't match
Z1 = np.dot(W1, X) + b1  # ❌ Wrong order!

# Correct:
Z1 = np.dot(X, W1) + b1  # ✅ X is (m, 784), W1 is (784, 128)
```

#### 2. Forgetting to normalize data
```python
# Wrong:
X_train = X  # ❌ Values are 0-255
# Correct:
X_train = X / 255.0  # ✅ Values are 0-1
```

#### 3. ReLU derivative confusion
```python
# Wrong:
def relu_derivative(z):
    return z > 0  # ❌ Returns boolean!

# Correct:
def relu_derivative(z):
    return (z > 0).astype(float)  # ✅ Returns 0.0 or 1.0
```

#### 4. Backward propagation errors
The most common issues:
- Using `*` instead of `@` (element-wise vs matrix multiplication)
- Forgetting to transpose matrices (`.T`)
- Not dividing by batch size (`m`)
- Wrong order in chain rule calculations

**Pro tip:** If accuracy is stuck around 10% (random guessing), your backprop has a bug!

#### 5. Learning rate issues
```python
# Too high: loss explodes or oscillates wildly
learning_rate = 1.0  # ❌ Way too high

# Too low: training is incredibly slow
learning_rate = 0.0001  # ❌ Too low

# Just right:
learning_rate = 0.1  # ✅ Good starting point
```

### Debugging checklist
If your model isn't learning (accuracy stuck at ~10%):
- [ ] Did you normalize the data (X / 255.0)?
- [ ] Are all matrix dimensions compatible?
- [ ] Is your ReLU derivative returning floats, not booleans?
- [ ] Did you implement the backward pass correctly?
- [ ] Are you updating ALL four parameters (W1, b1, W2, b2)?
- [ ] Is your learning rate reasonable (0.01 - 0.5)?

If accuracy is stuck at 70-85%:
- [ ] Train for more epochs (try 30-50)
- [ ] Try a larger hidden layer (256 neurons)
- [ ] Adjust learning rate (try 0.05 or 0.2)

### Expected results after implementation
- **Epoch 1:** ~85-90% accuracy (model is learning!)
- **Epoch 5:** ~93-95% accuracy
- **Epoch 10:** ~95-96% accuracy
- **Epoch 20:** ~95-97% accuracy (should plateau here)
- **Final test:** **95%+ accuracy** = you nailed it! 🎉

---

## 9) Group Work

You all are free to work in groups, around 2-3 people! Just please submit a copy of your code anyway, it just helps us keep track of who submitted what work.
---

## 10) Need help?

### Before asking for help
1. Read the error message carefully—it often tells you exactly what's wrong
2. Check shapes: `print(X.shape, W1.shape, Z1.shape)` at every step
3. Test on small data first (5 samples instead of 60,000)
4. Compare your math to the formulas in the notebook comments

### Resources
- **NumPy documentation:** <https://numpy.org/doc/stable/>
- **Matrix multiplication:** Remember: `(m, n) @ (n, p) → (m, p)`
- **Backpropagation tutorial:** 3Blue1Brown's YouTube series on neural networks (highly recommended!)

### Getting help
- Re-read the detailed comments in each notebook cell
- Check the formulas carefully—backprop is all about getting the math right
- Common issue: "My loss isn't decreasing"
  - Print intermediate values to debug
  - Check if gradients are NaN or infinity
  - Verify learning rate isn't too high
- Reach out to us!

---

## 11) What you'll gain from this challenge

### Technical skills
- ✅ **Deep understanding** of how neural networks actually work
- ✅ Implementing forward and backward propagation from scratch
- ✅ Understanding gradient descent and optimization
- ✅ Debugging complex numerical algorithms
- ✅ Working with NumPy for efficient matrix operations

### Conceptual mastery
- ✅ Why activation functions matter
- ✅ How the chain rule enables backpropagation
- ✅ What mini-batch training does
- ✅ Why normalization is crucial
- ✅ How weights are initialized properly

### Career readiness
This project prepares you for:
- **Technical interviews:** "Explain backpropagation" → You'll actually know!
- **Research:** Understanding papers that propose new architectures
- **Advanced ML:** CNNs, RNNs, Transformers—they all use these same fundamentals
- **Framework mastery:** PyTorch, TensorFlow will make much more sense

---

## 12) The big picture

This project is your opportunity to truly understand how a NN works under the hood, it's a fantastic opportunity to learn!

---

**Ready to take on the challenge? Let's build a neural network from scratch! 🚀🧠**

Good luck—you've got this! 💪
