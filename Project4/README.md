# Project 4: Fine-Tuning DistilBERT for Review Sentiment

Mohammad fine-tuned the pre-trained `distilbert-base-uncased` model to classify Amazon product reviews as positive or negative, using the Hugging Face `Trainer`.

Notebook: [`distilbert_sentiment_finetuning.ipynb`](distilbert_sentiment_finetuning.ipynb)

## Dataset

- `amazon_polarity` from the Hugging Face Hub (binary labels: 0 = negative, 1 = positive).
- The first 5,000 reviews of the train split, with title and content joined into one text field.
- Split 70/15/15 (`seed=42`): 3,500 training, 750 validation and 750 test reviews.

## Model and training setup

| Setting | Value |
|---|---|
| Base model | `distilbert-base-uncased` (66,955,010 parameters, all trainable) |
| Head | `AutoModelForSequenceClassification` with 2 labels |
| Max sequence length | 128 tokens |
| Epochs | 3 |
| Batch size | 16 |
| Learning rate | 2e-5, weight decay 0.01, 100 warmup steps |
| Model selection | Best checkpoint by validation accuracy (evaluated each epoch) |
| Hardware | GPU (CUDA available in the Colab runtime) |

## Results

From the notebook output:

| Split | Accuracy | F1 | Precision | Recall | Loss |
|---|---|---|---|---|---|
| Validation | 0.9333 | 0.9290 | 0.9316 | 0.9263 | 0.2341 |
| Test | 0.9187 | 0.9091 | 0.9132 | 0.9050 | 0.3013 |

Training took 167.64 seconds with a final training loss of 0.2301.

Sample predictions from the notebook show clear positive and negative reviews classified with over 99% confidence. Mixed or sarcastic reviews were harder: "Not bad, but not great either. It's okay for the price." came out NEGATIVE at 67.10%, and the sarcastic "Oh great, another thing that breaks in five minutes. Just what I needed." came out POSITIVE at 78.26%. This is expected for a binary model with no neutral class.

**Tools:** Python, PyTorch, Hugging Face Transformers (`AutoTokenizer`, `AutoModelForSequenceClassification`, `Trainer`, `TrainingArguments`), Hugging Face Datasets, scikit-learn metrics, NumPy, pandas.
