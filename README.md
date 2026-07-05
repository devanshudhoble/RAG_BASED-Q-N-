# 🧠 RAG-based Question Answering System

An intelligent document question-answering system powered by **Retrieval Augmented Generation (RAG)**. Upload your documents (PDF, DOCX, TXT) and ask questions — the AI will answer based on your document content with source citations.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![LangChain](https://img.shields.io/badge/LangChain-0.3-orange)
![Docker](https://img.shields.io/badge/Docker-Ready-blue)
![Render](https://img.shields.io/badge/Deploy-Render-purple)

## 🚀 Features

- **📄 Multi-format Support**: Upload PDF, DOCX, and TXT files
- **🔍 Intelligent Retrieval**: FAISS vector search for relevant context
- **🤖 AI-Powered Answers**: Groq LLM (Llama 3.1) for fast, accurate responses
- **📌 Source Citations**: Every answer includes source references
- **🎨 Modern UI**: Beautiful dark-mode glassmorphism interface
- **🐳 Docker Ready**: One-command deployment with Docker
- **☁️ Render Deploy**: Pre-configured for Render cloud deployment

## 🏗️ Architecture

```
User Query → Text Embedding → FAISS Vector Search → Context Retrieval → Groq LLM → Answer + Sources
```

### Tech Stack
| Component | Technology |
|-----------|------------|
| Backend | FastAPI (Python) |
| LLM | Groq (Llama 3.1 8B) |
| Embeddings | Sentence-Transformers (all-MiniLM-L6-v2) |
| Vector Store | FAISS |
| Framework | LangChain |
| Frontend | HTML/CSS/JS (Dark Mode) |
| Deployment | Docker + Render |

## 📦 Quick Start

### Prerequisites
- Python 3.11+
- Groq API Key ([Get one free](https://console.groq.com))

### Local Setup

1. **Clone the repository**
```bash
git clone https://github.com/devanshudhoble/RAG_BASED-Q-N-.git
cd RAG_BASED-Q-N-
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Set environment variables**
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

5. **Run the application**
```bash
python -m app.main
```

6. **Open in browser**: http://localhost:8000

### 🐳 Docker Setup

```bash
# Build and run
docker-compose up --build

# Or with Docker directly
docker build -t rag-qa-system .
docker run -p 8000:8000 -e GROQ_API_KEY=your_key rag-qa-system
```

## ☁️ Deploy to Render

1. Push this repo to GitHub
2. Go to [Render Dashboard](https://dashboard.render.com)
3. Click **New** → **Web Service**
4. Connect your GitHub repository
5. Render will auto-detect the `render.yaml` configuration
6. Add your `GROQ_API_KEY` in the Environment Variables
7. Click **Deploy**

## 📖 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Web interface |
| POST | `/api/upload` | Upload a document |
| POST | `/api/query` | Ask a question |
| GET | `/api/stats` | System statistics |
| DELETE | `/api/clear` | Clear all documents |
| GET | `/api/health` | Health check |

## 🧪 How RAG Works

1. **Document Ingestion**: Upload documents → Extract text → Split into chunks
2. **Embedding**: Convert text chunks into vector embeddings using Sentence-Transformers
3. **Storage**: Store embeddings in FAISS vector database
4. **Retrieval**: When a question is asked, find the most similar chunks
5. **Generation**: Send question + relevant context to Groq LLM
6. **Response**: Return AI answer with source citations

## 📄 License

MIT License

## 🙏 Acknowledgments

- [LangChain](https://langchain.com) - RAG framework
- [Groq](https://groq.com) - Ultra-fast LLM inference
- [FAISS](https://github.com/facebookresearch/faiss) - Vector similarity search
- [Sentence-Transformers](https://sbert.net) - Text embeddings
