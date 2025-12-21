[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/C7r-Qj8n)
# MLB Project 4 Challenge - Fine-Tuning Embedding Models for RAG with Matryoshka Representation Learning

---

## 1) What this project is about

You'll learn how to **fine-tune an embedding model** to dramatically improve retrieval performance in RAG (Retrieval-Augmented Generation) systems. This advanced project teaches you how to create domain-specific embeddings using Matryoshka Representation Learning, a cutting-edge technique that allows one model to work at multiple embedding dimensions.

You'll use a provided notebook (`MLB_Project_EmbeddingFineTuning_Template.ipynb`) that walks you through:
- Preparing question-answer datasets for embedding fine-tuning
- Establishing baseline performance with pre-trained embeddings
- Implementing Matryoshka Representation Learning (MRL)
- Fine-tuning embeddings with contrastive learning
- Evaluating with Information Retrieval metrics (NDCG@10)
- Comparing performance across different embedding dimensions
- Understanding the trade-off between speed and accuracy

By the end, you'll understand how embedding models work, why domain-specific fine-tuning matters, and how to create efficient embeddings that maintain performance at much smaller sizes.

---

## 2) What are Embedding Models and Matryoshka Learning (in plain English)

### Embedding Models

**Embedding models** convert text into numerical vectors (lists of numbers) that capture semantic meaning. Similar texts have similar vectors.

Example:
- "The cat sat on the mat" → [0.2, -0.5, 0.8, ..., 0.3] (768 numbers)
- "A feline rested on the rug" → [0.19, -0.48, 0.82, ..., 0.29] (768 numbers)
- These vectors are close together because the meaning is similar!

### Why Fine-Tune Embeddings?

Pre-trained embedding models are trained on general text (Wikipedia, books). They work okay for everything but aren't optimized for anything specific.

When you fine-tune on your domain (financial docs, legal text, medical papers):
- **7-22% better** at finding relevant documents
- **Fewer mistakes** in retrieval
- **More relevant** context for your RAG system

### Matryoshka Representation Learning (MRL)

This is like Russian nesting dolls for embeddings! You train ONE model that works at MULTIPLE sizes:

**Normal embedding model:**
- One size: 768 dimensions
- Need different models for different sizes

**Matryoshka model:**
- Works at: 768, 512, 256, 128, 64 dimensions
- Same model, just truncate to the size you need!
- 128 dimensions = 6x smaller, 6x faster, 99% performance
- 64 dimensions = 12x smaller, 12x faster, 95% performance

**Why this matters:**
- Store 6x more documents in the same space
- Search 6x faster with minimal accuracy loss
- Choose your speed/accuracy trade-off on the fly
- One model for all use cases!

### How Fine-Tuning Works

1. **Start with pre-trained model** (knows general language)
2. **Gather domain data** (question-answer pairs from your documents)
3. **Contrastive learning** (pull similar pairs together, push different pairs apart)
4. **Train at all dimensions** (using Matryoshka loss)
5. **Evaluate** (measure retrieval quality at each dimension)

---

## 3) The components (what you'll build)

This project has several key components:

### Dataset Preparation
- Load financial Q&A pairs from NVIDIA SEC filings
- Rename columns for Sentence Transformers format
- Split into train (90%) and test (10%) sets
- Create corpus for evaluation

### Baseline Evaluation System
- Load pre-trained BGE embedding model
- Create evaluation corpus (all documents)
- Set up queries (test questions)
- Define relevant documents mapping
- Evaluate at multiple dimensions (768, 512, 256, 128, 64)

### Matryoshka Training Pipeline
- Configure MultipleNegativesRankingLoss (contrastive learning)
- Wrap with MatryoshkaLoss for multi-dimension training
- Set training hyperparameters
- Train with automatic evaluation

### Evaluation Metrics
- **NDCG@10** (Normalized Discounted Cumulative Gain)
  - Measures ranking quality (0-1, higher better)
  - Takes position into account
  - Industry standard for retrieval

### Models and Data Used
- **Base Model**: `BAAI/bge-base-en-v1.5` (109M parameters, 768 dimensions)
  - Top open-source embedding model
  - 63.55 score on MTEB Leaderboard
- **Dataset**: Financial Q&A pairs (7,000 examples from NVIDIA SEC filings)
- **Loss Function**: MultipleNegativesRankingLoss + MatryoshkaLoss

---

## 4) Project files

- **`MLB_Project_4_Challenge_EmbeddingFineTuning_Template.ipynb`** (the notebook you'll complete)
- **This README (`README_EmbeddingFineTuning.md`)**: instructions + context

---

## 5) How to open and run in **Google Colab** (STRONGLY recommended)

### Upload the notebook file directly
1. Download the template notebook from Canvas
2. Go to <https://colab.research.google.com/>
3. Click **Upload** → select `MLB_Project_EmbeddingFineTuning_Template.ipynb`
4. **CRITICAL**: Enable GPU acceleration
   - Click **Runtime → Change runtime type**
   - Set **Hardware accelerator** to **T4 GPU** (or any available GPU)
   - Click **Save**
   - **Without GPU, evaluation alone takes 30+ minutes!**
5. The first cell will install required packages:
   ```python
   !pip install torch tensorboard -q
   !pip install --upgrade "sentence-transformers>=3" "datasets" "transformers" -q
   ```
6. Click **Runtime → Run all** and follow the TODOs

### ⚠️ GPU is REQUIRED for this project

**This project cannot reasonably run on CPU.** Here's why:
- **Baseline evaluation**: 20-30 minutes on GPU, 4+ hours on CPU
- **Training**: 3-5 minutes on GPU, 2+ hours on CPU
- **Final evaluation**: 20-30 minutes on GPU, 4+ hours on CPU
- **Total**: ~1 hour on GPU, 10+ hours on CPU

**Solution**: Use Google Colab's free GPU! It's designed for exactly this use case.

### Running locally (only if you have a GPU)
If you have an NVIDIA GPU with 16GB+ VRAM:
1. Install CUDA-enabled PyTorch: <https://pytorch.org/>
2. Install dependencies: `pip install sentence-transformers datasets transformers`
3. Run: `jupyter notebook MLB_Project_EmbeddingFineTuning_Template.ipynb`

---

## 6) Important: Training time and resource requirements

### Expected times with Colab T4 GPU (FREE):

**Baseline evaluation**: 15-20 minutes
- Encodes 7,000 documents and 700 queries
- Tests 5 different dimensions

**Fine-tuning**: 3-5 minutes
- 4 epochs on 6,300 samples
- Evaluates after each epoch

**Final evaluation**: 15-20 minutes
- Re-encodes everything with fine-tuned model
- Tests all 5 dimensions again

**Total project time**: 45-60 minutes of GPU time

### First run downloads:
- BGE model: ~400 MB
- Dataset: ~20 MB  
- Takes 5-10 minutes on fast internet

### Memory requirements:
- **GPU VRAM**: 4GB minimum (T4 has 16GB ✓)
- **System RAM**: 8GB minimum
- **Disk space**: ~2GB for models and datasets

---

## 7) How we'll grade (submission criteria)

To receive credit:

1. **Complete the notebook**  
   - Fill in all the `# TODO:` sections with working code
   - The notebook should **run end-to-end** without errors
   - It should produce:
     - Loaded and prepared dataset (7,000 samples)
     - Baseline evaluation results for all 5 dimensions
     - Successfully trained Matryoshka model
     - Fine-tuned evaluation results
     - Performance comparison table showing improvement

2. **Achieve reasonable performance**
   - Your fine-tuned model should show:
     - **Improvement at all dimensions** vs baseline
     - **At least 5% improvement** at 128 dimensions
     - **Typical improvements**: 7-22% across dimensions
   - Training loss should decrease over epochs
   - NDCG@10 scores should be reasonable (>0.75)

3. **Understand the results**
   - Complete the comparison analysis
   - Demonstrate understanding of:
     - Why smaller dimensions work well after fine-tuning
     - The trade-off between size and performance
     - When to use different dimensions

4. **Test with sample queries**
   - Run retrieval on at least 3 financial questions
   - Show that fine-tuned embeddings retrieve better results
   - Display similarity scores

5. **Push your work to your GitHub Classroom repo**
   - If working in Colab:
     - **File → Save a copy in GitHub** → choose your **Classroom repo** → commit message like "Completed Embedding Fine-Tuning project"
     - Or download the `.ipynb` and use Git locally:
       ```bash
       git clone <your-classroom-repo-url>
       cd <repo>
       git add MLB_Project_EmbeddingFineTuning_Template.ipynb
       git commit -m "Completed Embedding Fine-Tuning project"
       git push origin main
       ```
   - Verify your notebook is visible in your repo on GitHub

6. **Submit on Canvas**
   - Post your **GitHub username** (e.g., `octocat`)
   - Post your **commit SHA** (a long hex string like `3f5c2a9...`)
     - How to find it: open your repo on GitHub → **Commits** → copy the **full SHA** of your final submission commit

> Your Canvas submission must include **both** your GitHub username and the **exact commit SHA** to get credit.

---

## 8) Tips & common pitfalls

### General tips
- **Use GPU**: This project is designed for GPU. CPU will take 10+ hours.
- **Be patient**: Evaluations take time even on GPU (encoding 7,000+ documents)
- **Watch the metrics**: NDCG@10 should increase after fine-tuning
- **Save your work**: Training creates checkpoints automatically
- **Run incrementally**: Test each cell as you complete it

### Common issues and solutions

**"CUDA out of memory" error:**
- Reduce batch size from 32 to 16 in configuration
- Reduce gradient accumulation from 16 to 8
- Restart runtime and try again
- Make sure no other notebooks are using GPU

**"No GPU available" warning:**
- Check: **Runtime → Change runtime type → T4 GPU**
- If quota exceeded, try:
  - Kaggle Notebooks (free GPU alternative)
  - Google Colab Pro ($10/month, priority GPU)
  - Wait a few hours and try again

**"Dataset loading very slow":**
- The dataset is small but downloads from Hugging Face
- First load takes 2-3 minutes (then cached)
- If stuck, restart runtime and try again

**Baseline evaluation taking forever (>1 hour):**
- You're probably on CPU - check GPU settings!
- Should take 15-20 minutes on GPU

**Training loss not decreasing:**
- Check learning rate (should be 2e-5)
- Verify data loaded correctly (print a sample)
- Make sure loss function is configured properly

**NDCG@10 scores seem low (<0.5):**
- Check that corpus and queries are set up correctly
- Verify relevant_docs mapping is correct
- Make sure you're using the right dataset split

**All dimensions showing same performance:**
- Matryoshka loss might not be configured correctly
- Check dimensions list: should be [768, 512, 256, 128, 64]
- Verify truncate_dim is set in evaluators

### Colab-specific tips
- **Monitor GPU usage**: Click RAM/Disk indicator at top
- **Save checkpoints**: Model saves after each epoch automatically
- **Free tier limits**: ~12 hours GPU per day
- **Session timeout**: 90 minutes idle, 12 hours maximum
- **Download results**: Save comparison table and metrics!

---

## 9) Group Work

You are free to work in groups of 2-3 people! Just please submit a copy of your code anyway, it helps us keep track of who submitted what work.

When working in groups:
- Each person should run the complete notebook
- Make sure everyone understands Matryoshka learning
- Discuss why different dimensions perform differently
- You can divide analysis tasks
- But everyone should submit their own working notebook with results

---

## 10) Understanding the code structure

To help you complete the TODOs, here's how the pieces fit together:

```
1. Dataset Loading
   └─> Load financial Q&A → rename columns → add IDs → split train/test

2. Baseline Evaluation Setup
   └─> Load pre-trained model → create corpus/queries → set up evaluators

3. Run Baseline
   └─> Evaluate at 768, 512, 256, 128, 64 dimensions → record scores

4. Prepare for Training
   └─> Reload model with SDPA → configure loss functions

5. Training Configuration
   └─> Set hyperparameters → create Trainer → define metrics

6. Fine-Tuning
   └─> Train 4 epochs → evaluate after each → save best model

7. Final Evaluation
   └─> Load fine-tuned model → evaluate all dimensions → compare to baseline

8. Analysis
   └─> Create comparison table → analyze improvements → test retrieval
```

The evaluation steps (2, 3, 7) take the longest. Training (step 6) is relatively quick!

---

## 11) What you'll learn

By completing this project, you'll gain hands-on experience with:

✅ **Embedding models** - How semantic search actually works  
✅ **Matryoshka Representation Learning** - State-of-the-art efficient embeddings  
✅ **Contrastive learning** - How to train embeddings with MultipleNegativesRankingLoss  
✅ **Information retrieval metrics** - NDCG, precision, recall for search  
✅ **Domain adaptation** - Fine-tuning for specific use cases  
✅ **Performance trade-offs** - Balancing speed, storage, and accuracy  
✅ **Sentence Transformers** - Industry-standard embedding library  
✅ **RAG optimization** - Making retrieval systems work better  

These skills are directly applicable to:
- Building production RAG systems
- Improving search engines
- Creating recommendation systems
- Optimizing document retrieval
- Reducing storage and compute costs

---

## 12) Extra challenges (optional, not graded)

Want to go beyond the basics? Try these:

1. **More training data**:
   - Use the full dataset (not just 5,000 samples)
   - See how performance scales with data

2. **Different domains**:
   - Find a different Q&A dataset (legal, medical, code)
   - Fine-tune embeddings for that domain

3. **Optimize for different dimensions**:
   - Change `metric_for_best_model` to optimize for 64 or 256 dimensions
   - See how it affects the trade-offs

4. **Advanced evaluation**:
   - Plot performance vs dimension size
   - Calculate storage savings
   - Measure actual search speed differences

5. **Integrate with RAG**:
   - Use your fine-tuned embeddings in a RAG chatbot
   - Compare answers with baseline embeddings

6. **Experiment with hyperparameters**:
   - Try different batch sizes
   - Adjust learning rate
   - Train for more epochs

7. **Try other base models**:
   - Fine-tune `bge-large-en-v1.5` (better quality, slower)
   - Try `e5-base-v2` (different architecture)

---

## 13) Resources for learning more

Want to dive deeper?

- [Matryoshka Representation Learning Paper](https://arxiv.org/abs/2205.13147) - Original research
- [Sentence Transformers Docs](https://sbert.net/) - Comprehensive guide
- [BGE Model Card](https://huggingface.co/BAAI/bge-base-en-v1.5) - About the base model
- [MTEB Leaderboard](https://huggingface.co/spaces/mteb/leaderboard) - Embedding benchmarks
- [Philipp Schmid's Blog](https://www.philschmid.de/) - Advanced embedding tutorials

---

## 14) Need help?

- Re-read the notebook comments and hints
- Check the evaluation outputs - they show what's happening
- Review Sections 2 and 10 of this README
- Compare to the answer key (but try solving it first!)
- Ask questions in office hours

**Common debugging steps:**
1. Verify GPU is being used (check "CUDA available: True")
2. Print dataset samples to verify loading
3. Check baseline scores are reasonable (0.65-0.80 range)
4. Monitor training loss (should decrease)
5. Compare your fine-tuned scores to baseline

**Expected performance:**

**Baseline (pre-trained BGE):**
- 768 dim: ~0.768 NDCG@10
- 512 dim: ~0.764
- 256 dim: ~0.755
- 128 dim: ~0.723
- 64 dim: ~0.644

**After fine-tuning (typical):**
- 768 dim: ~0.825 (+7.4%)
- 512 dim: ~0.827 (+8.3%)
- 256 dim: ~0.823 (+9.0%)
- 128 dim: ~0.818 (+13.1%)
- 64 dim: ~0.789 (+22.5%)

If your improvements are in this ballpark, you're doing great!

---

## 15) FAQ

**Q: Why does evaluation take so long?**  
A: We're encoding 7,000 documents and calculating similarity for 700 queries against all documents. That's ~5 million comparisons per dimension! This is normal for embedding evaluation.

**Q: Can I skip the baseline evaluation?**  
A: No - you need it to measure improvement. Fine-tuning without a baseline is meaningless.

**Q: Why not just use the largest dimension (768)?**  
A: Storage and speed! In production:
- 128 dims = 6x less storage cost
- 128 dims = 6x faster similarity search
- Matryoshka lets you choose based on your needs

**Q: How long should this project take?**  
A: Plan for 2-3 hours total:
- 30 min: Setup and understanding concepts
- 30 min: Completing TODOs
- 45 min: Running evaluations and training (mostly waiting)
- 30 min: Analysis and testing
- 15 min: Submission

**Q: Do I need a Hugging Face account?**  
A: No! Everything works without an account.

**Q: Can I use this on my own RAG system?**  
A: Yes! That's the point. Fine-tuning embeddings on your data improves RAG performance.

**Q: What if I don't have access to GPU?**  
A: You must use Colab or Kaggle free GPUs. This project is not feasible on CPU.

**Q: Why financial data specifically?**  
A: It's a great example of domain-specific text that benefits from fine-tuning. The techniques apply to any domain.

**Q: My fine-tuned model is worse than baseline. What happened?**  
A: Check:
- Training completed successfully (loss decreased)
- Used the right evaluation dataset (test, not train)
- Model saved and loaded correctly
- Try training for more epochs

---

## 16) Understanding NDCG@10

**NDCG (Normalized Discounted Cumulative Gain)** is the gold standard metric for ranking quality.

**What it measures:**
- Did we retrieve relevant documents?
- Are they ranked highly (top 10)?
- Are more relevant docs ranked higher?

**Score interpretation:**
- 1.0 = Perfect ranking (relevant doc in position 1)
- 0.9 = Excellent (relevant doc in top 2-3)
- 0.8 = Good (relevant doc in top 5)
- 0.7 = Okay (relevant doc in top 10)
- <0.5 = Poor

**Why @10:**
- Users typically only look at top 10 results
- In RAG, you usually retrieve 3-5 chunks
- Top-10 is industry standard

---

## 17) Understanding the improvements

**Why does fine-tuning help so much?**

1. **Domain adaptation**: Model learns financial terminology
2. **Task alignment**: Trained specifically for Q&A retrieval
3. **Contrastive learning**: Learns to distinguish similar from dissimilar
4. **Matryoshka effect**: Smaller dims improve more (forced to be efficient)

**Why do smaller dimensions improve more?**

- Baseline model wasn't optimized for truncation
- Fine-tuning explicitly trains all dimensions
- Forces important information into early dimensions
- 64-dim fine-tuned can beat 768-dim baseline!

**Real-world impact:**

For a RAG system with 1 million documents:
- **Baseline 768**: 3GB storage, 200ms search
- **Fine-tuned 128**: 0.5GB storage, 33ms search, better results!
- That's 6x cheaper and 6x faster with higher quality

---

## 18) Production deployment considerations

After completing this project, here's what you'd do in production:

1. **Choose your dimension** based on requirements:
   - 768: Maximum quality, expensive
   - 256: Great balance
   - 128: Sweet spot (our recommendation)
   - 64: Maximum speed, still good quality

2. **Deploy to vector database**:
   - Pinecone, Weaviate, Qdrant, etc.
   - Store embeddings at chosen dimension
   - Enable similarity search

3. **Integrate with RAG pipeline**:
   - User asks question
   - Embed question (same dimension)
   - Retrieve top-k similar documents
   - Pass to LLM for answer generation

4. **Monitor and iterate**:
   - Track retrieval quality metrics
   - Gather feedback
   - Retrain periodically with new data

---

Good luck building cutting-edge embedding systems! 

Remember: You're learning the exact techniques used in production at companies like OpenAI (ChatGPT with web search), Anthropic (Claude with documents), and Google (Search + Bard). Embedding fine-tuning is one of the highest-impact ML techniques with immediate ROI.

---

**Industry insight**: Many companies see 2-5x improvement in RAG quality just from fine-tuning embeddings. It's often the single best improvement you can make to a RAG system, better than prompt engineering or using larger LLMs!

**Cost savings**: Using 128-dim Matryoshka embeddings instead of 768-dim can reduce vector database costs by 83% while maintaining 99% of the performance. For companies spending $100k/year on vector storage, that's $83k saved!
