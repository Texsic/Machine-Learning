# Machine Learning Projects

Machine learning projects I built in the Nittany AI Student Society (NAISS) Machine Learning Bootcamp at Penn State, Fall 2025. They go from classic ML to neural networks to modern NLP: retrieval-augmented generation and fine-tuning of language and embedding models.

| Project | What it does | Result |
|---|---|---|
| [Linear Regression](Project1LinearRegression/) | Predicts a student performance index from study habits | Test R² 0.9890 |
| [Fraud Detection](Project1Challenge/) | Class-weighted decision tree over 6.36 million transactions (0.129% fraud) | Fraud recall 0.9610 at precision 0.0799, ROC AUC 0.9928 |
| [MNIST Neural Network](Project2/) | Keras dense network with dropout for handwritten digits | Test accuracy 97.80% |
| [Neural Network from Scratch](Project2Challenge/) | Two-layer network in pure NumPy with hand-written backpropagation | Test accuracy 97.16% |
| [RAG Chatbot](Project3/) | Answers questions over a 21-page IT handbook with a custom vector database, MiniLM embeddings and FLAN-T5 | Working chatbot |
| [LLM Fine-Tuning](Project4/) | Fine-tunes DistilBERT for Amazon review sentiment | Test accuracy 0.9187, F1 0.9091 |
| [Embedding Fine-Tuning](Project4Challenge/) | Fine-tunes BGE-base on financial Q&A with Matryoshka loss (768 to 64 dimensions) | NDCG@10 at 768 dims: 0.7443 to 0.8066 |
| [Labs](labs/) | Word embeddings (Keras) and a Fashion-MNIST classifier (PyTorch) | |

**Tools:** Python, NumPy, pandas, scikit-learn, TensorFlow/Keras, PyTorch, Hugging Face Transformers, sentence-transformers, Google Colab (T4 GPU).

## Run
Open a notebook in Google Colab or Jupyter. Projects 4 and 4 Challenge need a GPU. Each project README lists its data source.
