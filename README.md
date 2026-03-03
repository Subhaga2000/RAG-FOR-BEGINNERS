# 🚀 RAG For Beginners  
### Retrieval-Augmented Generation using LangChain + Chroma + OpenAI

A complete hands-on implementation of a **Retrieval-Augmented Generation (RAG)** system built from scratch using modern AI tooling.

This project demonstrates how Large Language Models (LLMs) can be enhanced with external knowledge using vector databases and embeddings.

---

# 📌 What is Retrieval-Augmented Generation (RAG)?

Retrieval-Augmented Generation (RAG) improves LLM responses by:

1. Retrieving relevant documents from a knowledge base
2. Injecting retrieved context into the prompt
3. Generating grounded answers using that context

Instead of relying only on model memory, the system searches your data first, making answers more accurate and contextual.

---

# 🧠 System Architecture

```
User Query
    ↓
Retriever (Chroma Vector DB)
    ↓
Top-K Relevant Chunks
    ↓
ChatOpenAI (LLM)
    ↓
Grounded Answer
```

---

# 🗂 Project Structure

```
RAG-FOR-BEGINNERS/
│
├── docs/                         # Source knowledge documents
│   ├── amazon_wiki_detailed.txt
│   ├── apple_wiki_detailed.txt
│   ├── google_wiki_detailed.txt
│   ├── microsoft_wiki_detailed.txt
│   └── tesla_wiki_detailed.txt
│
├── db/                           # Chroma vector database (auto-generated)
│
├── ingestion_pipeline.py         # Loads & embeds documents
├── 2_retrieval_pipeline.py       # Basic retrieval logic
├── 3_answer_generation.py        # RAG answer generation
├── 4_history_aware_generation.py # Conversational RAG
├── 5_character_text_splitter.py  # Character-based chunking
├── 6_semantic_chunking.py        # Semantic chunking
├── 7_agentic_chunking.py         # Agent-assisted chunking
├── 9_retrivel_methods.py         # Retrieval strategy comparison
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

# 🔥 Features

- ✅ Document ingestion pipeline  
- ✅ OpenAI embedding generation  
- ✅ Chroma vector store integration  
- ✅ Similarity-based retrieval  
- ✅ Configurable Top-K search  
- ✅ History-aware conversational RAG  
- ✅ Multiple chunking strategies  
- ✅ Modular pipeline architecture  

---

# 🛠 Technologies Used

- Python 3.9+
- LangChain
- OpenAI API
- ChromaDB
- python-dotenv

---

# ⚙️ Installation Guide

## 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/RAG-FOR-BEGINNERS.git
cd RAG-FOR-BEGINNERS
```

---

## 2️⃣ Create Virtual Environment

### Windows
```bash
python -m venv venv
venv\Scripts\activate
```

### Mac/Linux
```bash
python -m venv venv
source venv/bin/activate
```

---

## 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4️⃣ Add Your OpenAI API Key

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your_openai_api_key_here
```


---

# 🚀 How to Run the Project

## Step 1: Ingest Documents into Vector Database

```bash
python ingestion_pipeline.py
```

This will:
- Load documents from `/docs`
- Split them into chunks
- Generate embeddings
- Store them in ChromaDB

---

## Step 2: Test Basic Retrieval

```bash
python 2_retrieval_pipeline.py
```

---

## Step 3: Generate RAG Answer

```bash
python 3_answer_generation.py
```

---

## Step 4: Run Conversational (History-Aware) RAG

```bash
python 4_history_aware_generation.py
```

---

# 🧩 Chunking Strategies Explained

### 1️⃣ Character Text Splitter
Splits documents into fixed-length chunks.

### 2️⃣ Semantic Chunking
Splits text based on semantic meaning rather than character length.

### 3️⃣ Agentic Chunking
Uses LLM logic to intelligently determine chunk boundaries.

Each strategy affects retrieval accuracy differently.

---

# 📊 Retrieval Methods

This project explores:

- Top-K Similarity Search
- Similarity Score Threshold
- HNSW cosine similarity
- Adjustable retrieval parameters

---

# 🎯 Learning Outcomes

After completing this project, you will understand:

- How embeddings work
- How vector databases store semantic meaning
- How retrieval improves LLM accuracy
- How to build a modular RAG pipeline
- How to design production-style AI systems

---

# 🌍 Possible Future Improvements

- Add Streamlit UI
- Add FastAPI backend
- Deploy to cloud (Render / Railway / AWS)
- Add evaluation metrics (RAGAS)
- Add document upload support
- Convert into API service


---

# ⭐ If You Found This Useful

Give this repository a ⭐ on GitHub!