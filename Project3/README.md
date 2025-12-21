[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/wnJa01ti)
# MLB Project 3 - RAG Chatbot: TechNova IT Handbook Assistant

---

## 1) What this project is about

You'll build a **RAG (Retrieval-Augmented Generation) chatbot** that can answer questions about a PDF document by combining two powerful AI concepts:
- **Retrieval**: Finding relevant information from a document using embeddings and vector similarity
- **Generation**: Using a language model (LLM) to generate natural language answers

You'll use a provided notebook (`MLB_Project3_RAG_Chatbot.ipynb`) that walks you through:
- Building a vector database to store document chunks as embeddings
- Processing and chunking PDF documents
- Implementing similarity search using Euclidean distance
- Creating a complete RAG pipeline that retrieves context and generates answers
- Interacting with your chatbot through a Q&A interface

By the end, you'll understand how modern AI chatbots work, how embeddings represent meaning, and how to combine retrieval with generation for accurate, context-aware responses.

---

## 2) What is RAG (in plain English)

**RAG (Retrieval-Augmented Generation)** is a technique that makes language models smarter by giving them access to specific documents.

Here's how it works:
1. **Split documents into chunks**: Break a large document into smaller, manageable pieces
2. **Convert to embeddings**: Transform text chunks into numerical vectors that capture their meaning
3. **Store in a database**: Save these vectors so you can search through them quickly
4. **Search when asked**: When a user asks a question, find the most relevant chunks
5. **Generate an answer**: Give those chunks to an LLM as context, then generate a natural answer

### Why it's useful
- Makes LLMs answer questions about YOUR specific documents (not just general knowledge)
- Reduces "hallucinations" by grounding answers in real content
- Allows chatbots to work with proprietary or recent information
- More cost-effective than fine-tuning models

### Key concepts you'll learn
- **Embeddings**: Numerical representations of text that capture semantic meaning
- **Vector similarity**: How to measure if two pieces of text are about the same thing
- **Chunking**: Breaking documents into optimal sizes for retrieval
- **Prompt engineering**: How to structure prompts to get good LLM responses

---

## 3) The components (what you'll build)

This project has several key components:

### VectorDB Class
A custom vector database that:
- Stores text chunks as embeddings
- Implements Euclidean similarity search
- Retrieves the most relevant chunks for any query

### PDF Processing
- Extracts text from PDF pages
- Cleans and preprocesses the text
- Creates overlapping chunks for better context preservation

### Question Answering System
- Searches the vector database for relevant context
- Constructs prompts with context and questions
- Generates answers using a language model

### Models Used
- **Embedding Model**: `all-MiniLM-L12-v2` (converts text to vectors)
- **Default Language Model Used: "google/flan-t5-base"**
- **You can use other language models!**: Multiple options available:
  - `SmolLM2-135M-Instruct` (fastest, best for slower computers)
  - `Qwen/Qwen2.5-0.5B-Instruct` (good balance)
  - `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (decent quality)
  - `microsoft/phi-2` (best quality, slowest)

---

## 4) Project files

- **`MLB_Project3_RAG_Chatbot.ipynb`** (the notebook you'll complete)
- **`TechNova_IT_Handbook.pdf`** (the document your chatbot will answer questions about)
- **This README (`README.md`)**: instructions + context

---

## 5) How to open and run in **Google Colab** (recommended)

### Upload the notebook file directly
1. Download the notebook and PDF from Canvas
2. Go to <https://colab.research.google.com/>
3. Click **Upload** → select `MLB_Project3_RAG_Chatbot.ipynb`
4. The first cell will install required packages automatically:
   ```python
   !pip install sentence-transformers pypdf transformers huggingface_hub torch tqdm -q
   ```
5. **Important**: Upload the PDF file
   - In Colab, left sidebar **Files** → **Upload** → select `TechNova_IT_Handbook.pdf`
   - Make sure it's in the same directory as your notebook
6. Choose your LLM model (see Section 7 for speed recommendations)
7. Click **Runtime → Run all**. Follow the TODOs in the notebook.

### Running locally (optional)
If you want to run on your own computer:
1. Install Python 3.8 or higher
2. Install Jupyter: `pip install jupyter`
3. Install dependencies: `pip install sentence-transformers pypdf transformers huggingface_hub torch tqdm`
4. Place the PDF in the same folder as the notebook
5. Run: `jupyter notebook MLB_Project3_RAG_Chatbot.ipynb`

---

## 6) Important: Model speed and performance

**⚠️ The default model may be slow on CPU!**

Answer generation may take some time! Expect **20-60 seconds per question** on CPU. Here are your options:

### Choose your model based on your computer:

**Fast computers / Have GPU:**
- Keep the default `"google/flan-t5-base"`

**Slower computers / No GPU (RECOMMENDED):**
- Change to `HuggingFaceTB/SmolLM2-135M-Instruct`
- This is **8x smaller** and will answer in ~3-5 seconds
- Simply uncomment this line in the configuration cell:
  ```python
  LLM_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"  # ⚡ FASTEST
  ```

**Best balance:**
- Use `Qwen/Qwen2.5-0.5B-Instruct`
- Answers in ~8-12 seconds with good quality

### First run will be slow
The first time you run the notebook, it needs to download the models (~2-4 GB total). This takes 5-10 minutes depending on your internet speed. After that, everything runs from cache and is much faster!

---

## 7) How we'll grade (submission criteria)

To receive credit:

1. **Complete the notebook**  
   - Fill in all the `# TODO:` sections with working code
   - The notebook should **run end-to-end** without errors
   - It should produce:
     - A working VectorDB class with all methods implemented
     - Successful PDF processing with chunks added to the database
     - A functional `generateAnswer()` function
     - At least **3 test questions** with answers from your chatbot
     - Your chatbot should provide relevant answers based on the PDF content

2. **Test your chatbot**
   - Ask at least 3 different questions about the TechNova IT Handbook
   - Include these questions and answers in your notebook
   - Example questions:
     - "What is the password policy?"
     - "How do I report a security incident?"
     - "What are the remote work guidelines?"

3. **Push your work to your GitHub Classroom repo**
   - If working in Colab:
     - **File → Save a copy in GitHub** → choose your **Classroom repo** → commit message like "Completed RAG Chatbot project"
     - Or download the `.ipynb` and use Git locally:
       ```bash
       git clone <your-classroom-repo-url>
       cd <repo>
       git add MLB_Project3_RAG_Chatbot.ipynb
       git commit -m "Completed RAG Chatbot project"
       git push origin main
       ```
   - Verify your notebook is visible in your repo on GitHub
   - If the above fails, manually uploading to GitHub totally works!

4. **Submit on Canvas**
   - Post your **GitHub username** (e.g., `octocat`)
   - Post your **commit SHA** (a long hex string like `3f5c2a9...`)
     - How to find it: open your repo on GitHub → **Commits** → copy the **full SHA** of your final submission commit

> Your Canvas submission must include **both** your GitHub username and the **exact commit SHA** to get credit.

---

## 8) Tips & common pitfalls

### General tips
- **Run All:** Use **Runtime → Run all** after edits to ensure the notebook still works start-to-finish
- **Be patient:** The first run downloads models and may take 10-15 minutes total
- **Test incrementally:** Run each cell individually as you complete it to catch errors early
- **Read the hints:** Every TODO section has hints showing you exactly what functions to use

### Common issues and solutions

**"PDF not found" error:**
- Make sure you uploaded `TechNova_IT_Handbook.pdf` to Colab
- Check that the filename matches exactly (case-sensitive)
- In the Files sidebar, verify the PDF is in the `/content/` directory

**"Model is too slow" / Long wait times:**
- Switch to SmolLM2-135M as described in Section 6
- Reduce `max_new_tokens` from 150 to 50 for faster (but shorter) answers
- Use fewer retrieval chunks: change `n_return=3` to `n_return=2`

**"ValueError: Input length exceeds max_length":**
- This should be fixed in the provided notebook
- If you see it, make sure you're using `max_new_tokens` instead of `max_length`

**"Out of memory" errors:**
- Close other programs and browser tabs
- Restart the Colab runtime: **Runtime → Restart runtime**
- Switch to a smaller model (SmolLM2-135M)

**Answers don't make sense:**
- Check that your PDF was processed correctly (look at the chunk count)
- Verify your search function returns relevant chunks
- Try adjusting your prompt in the `generateAnswer()` function

**Installation errors:**
- Make sure the first cell with `!pip install` runs successfully
- If a package is missing, install it individually: `!pip install <package-name>`

### Colab-specific tips
- **Save frequently:** Colab sessions time out after ~90 minutes of inactivity
- **Download your work:** Periodically download your notebook as backup
- **GPU not needed:** This project works fine on CPU (though GPU is faster)

---

## 9) Group Work

You all are free to work in groups, around 2-3 people! Just please submit a copy of your code anyway, it just helps us keep track of who submitted what work.

When working in groups:
- Each person should run and test the complete notebook
- Make sure everyone understands how each component works
- You can divide tasks (e.g., one person works on VectorDB, another on PDF processing)
- But everyone should submit their own working notebook

---

## 10) Understanding the code structure

To help you complete the TODOs, here's how the pieces fit together:

```
1. VectorDB.__init__
   └─> Loads the embedding model and initializes storage

2. VectorDB.addToDatabase
   └─> Converts text to embeddings and stores them

3. VectorDB.search
   └─> Finds similar chunks using euclideanSim

4. chunksFromText
   └─> Splits long text into overlapping pieces

5. chunksFromPDF
   └─> Reads PDF → extracts text → creates chunks → adds to VectorDB

6. generateAnswer
   └─> Search VectorDB → build prompt → generate with LLM
```

Each step builds on the previous one, so complete them in order!

---

## 11) What you'll learn

By completing this project, you'll gain hands-on experience with:

✅ **Vector embeddings** - How text is converted to numbers that capture meaning  
✅ **Similarity search** - How to find relevant information using math  
✅ **Document processing** - Handling PDFs and chunking strategies  
✅ **Language models** - Using LLMs to generate natural language  
✅ **RAG architecture** - The foundation of modern AI chatbots  
✅ **Python libraries** - SentenceTransformers, Transformers, PyPDF  

These are the same techniques used in production chatbots at companies like OpenAI (ChatGPT with plugins), Anthropic (Claude with documents), and Microsoft (Copilot)!

---

## 12) Extra challenges (optional, not graded)

Want to go beyond the basics? Try these:

1. **Improve the prompt**: Modify the prompt in `generateAnswer()` to get better answers
2. **Add citations**: Make your chatbot cite which page number the answer came from
3. **Try different similarity metrics**: Implement cosine similarity instead of Euclidean
4. **Experiment with chunk sizes**: Test different chunk_size and overlap values
5. **Use a different PDF**: Try your chatbot on a different document
6. **Add a chat history**: Make the chatbot remember previous questions in the conversation
7. **Build a web interface**: Use Gradio or Streamlit to create a UI for your chatbot

---

## 13) Resources for learning more

Want to dive deeper into RAG systems?

- [LangChain Documentation](https://python.langchain.com/docs/get_started/introduction) - Popular framework for RAG
- [SentenceTransformers Docs](https://www.sbert.net/) - Learn about embeddings
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/) - Guide to using LLMs
- [RAG Paper (Lewis et al.)](https://arxiv.org/abs/2005.11401) - Original research paper
- [Vector Databases Explained](https://www.pinecone.io/learn/vector-database/) - Deep dive into vector search

---

## 14) Need help?

- Re-read the comments and hints in the notebook cells
- Check the Colab console output for error messages—they often tell you exactly what's wrong
- Review the concepts in Sections 2 and 10 of this README
- Ask questions in office hours or on the course forum
- Reach out to us directly!

**Common debugging steps:**
1. Read the error message carefully
2. Check which cell caused the error
3. Verify all previous cells ran successfully
4. Look at the variable values using `print()` statements
5. Compare your code to the hints provided

---

## 15) FAQ

**Q: Do I need a Hugging Face API key?**  
A: No! The code will work without one. The API key is optional and only helps avoid rate limits if many people are downloading models at once.

**Q: How long should this project take?**  
A: Plan for 2-4 hours total:
- 30 min: Setup and understanding the concepts
- 1-2 hours: Completing the TODOs
- 30 min: Testing and debugging
- 30 min: Submission

**Q: Can I use a different PDF document?**  
A: Yes! Just make sure to update the filename in the notebook. The PDF should be text-based (not scanned images).

**Q: My answers are very short/incomplete. Is that normal?**  
A: Adjust `max_new_tokens` to a higher value (e.g., 200) for longer answers. Also check that your search function is finding relevant chunks.

**Q: Can I use ChatGPT/Claude to help with the code?**  
A: Yes, but make sure you understand what the code does! You'll need to explain your project, and you should be able to answer questions about how it works.

**Q: What if Colab runs out of resources?**  
A: Switch to the smallest model (SmolLM2-135M), restart the runtime, and try again. You can also reduce batch sizes or the number of chunks processed.

---

Good luck—and have fun building your first RAG chatbot! 🤖✨

Remember: RAG is one of the most important techniques in modern AI. You're learning skills that are directly applicable to real-world AI products!
