# Enterprise Jarvis 🤖

**Production-Quality RAG-Based Enterprise AI Assistant**

A minimal, CPU-optimized, production-ready RAG (Retrieval-Augmented Generation) system designed for AMD hardware. Built for technical evaluations and placement demonstrations.

## 🎯 Features

- **CPU-Only Processing**: No GPU dependencies, optimized for AMD CPU hardware
- **Modular Architecture**: Clean, swappable components
- **Production-Ready**: FastAPI backend with comprehensive error handling
- **Interactive UI**: Streamlit-based chatbot interface
- **Document Support**: PDF, DOCX, TXT, Markdown
- **Vector Search**: Pinecone-powered semantic search
- **Flexible LLM**: OpenAI API with easy migration to self-hosted models

## 🏗️ Architecture

```
┌─────────────────┐
│  Streamlit UI   │  ← User Interface
└────────┬────────┘
         │
┌────────▼────────┐
│   FastAPI API   │  ← REST Backend
└────────┬────────┘
         │
    ┌────▼─────────────────┐
    │   RAG Pipeline       │
    └──┬───┬───┬──────────┘
       │   │   │
   ┌───▼───▼───▼───────┐
   │ Document Processing│
   │ ├─ Loader          │
   │ └─ Chunker         │
   └────────────────────┘
       │   │   │
   ┌───▼───▼───▼───────┐
   │ Embeddings (CPU)  │  ← SentenceTransformers
   │ all-MiniLM-L6-v2  │
   └────────────────────┘
       │   │   │
   ┌───▼───▼───▼───────┐
   │ Vector DB         │  ← Pinecone
   │ Semantic Search   │
   └────────────────────┘
       │   │   │
   ┌───▼───▼───▼───────┐
   │ LLM (Modular)     │  ← OpenAI/Local
   │ GPT-3.5/4 or      │
   │ Self-hosted LLaMA │
   └────────────────────┘
```

## 📁 Project Structure

```
enterprise-jarvis/
├── config/
│   ├── __init__.py
│   ├── config.yaml          # Configuration settings
│   └── settings.py          # Settings loader
├── src/
│   ├── document_processing/
│   │   ├── __init__.py
│   │   ├── loader.py        # Multi-format document loader
│   │   └── chunker.py       # Intelligent text chunking
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedder.py      # CPU-optimized embeddings
│   ├── vector_db/
│   │   ├── __init__.py
│   │   └── pinecone_client.py  # Pinecone operations
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── base.py          # LLM interface
│   │   ├── openai_client.py # OpenAI implementation
│   │   └── factory.py       # LLM factory
│   └── rag/
│       ├── __init__.py
│       └── pipeline.py      # End-to-end RAG pipeline
├── api.py                   # FastAPI backend
├── app.py                   # Streamlit UI
├── requirements.txt         # Dependencies
├── .env.example             # Environment template
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- OpenAI API key
- Pinecone account (free tier available)

### Installation

1. **Clone or navigate to the project:**
   ```bash
   cd H:\Placements\Diligent
   ```

2. **Create virtual environment:**
   ```bash
   python -m venv venv
   
   # Windows
   .\venv\Scripts\activate
   
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment:**
   ```bash
   # Copy example env file
   cp .env.example .env
   
   # Edit .env with your credentials:
   # - OPENAI_API_KEY
   # - PINECONE_API_KEY
   # - PINECONE_ENVIRONMENT
   ```

### Running the Application

#### 1. Start the FastAPI Backend

```bash
python api.py
```

The API will be available at: `http://localhost:8000`

API Documentation (Swagger): `http://localhost:8000/docs`

#### 2. Start the Streamlit UI

In a new terminal:

```bash
streamlit run app.py
```

The UI will open automatically at: `http://localhost:8501`

## 📚 Usage

### Via Streamlit UI

1. **Check System Health**: Click "Check Health" in the sidebar
2. **Upload Documents**: Use the file uploader to add knowledge
3. **Ask Questions**: Type queries in the chat interface
4. **Review Sources**: Expand sources to see relevant document chunks

### Via API

#### Health Check
```bash
curl http://localhost:8000/health
```

#### Upload Document
```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@document.pdf"
```

#### Query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the main topic?", "temperature": 0.7}'
```

#### Get Statistics
```bash
curl http://localhost:8000/stats
```

## 🔧 Configuration

Edit `config/config.yaml` to customize:

- **Embedding Model**: Choose different SentenceTransformer models
- **Chunk Size**: Adjust text chunking parameters
- **Top-K Results**: Number of documents to retrieve
- **LLM Parameters**: Temperature, max tokens, etc.
- **API Settings**: Host, port, CORS settings

## 🔌 LLM Provider Configuration

### OpenAI (Default)
```yaml
llm:
  provider: "openai"
  model: "gpt-3.5-turbo"
```

### Self-Hosted LLaMA (Future)
```yaml
llm:
  provider: "local"
  model: "llama-2-7b"
  base_url: "http://localhost:8080"
```

## 📊 Performance Considerations

- **Embedding Model**: `all-MiniLM-L6-v2` is lightweight (80MB), fast on CPU
- **Batch Processing**: Configured for optimal CPU utilization
- **No GPU Required**: Runs efficiently on AMD CPU hardware
- **Scalability**: Pinecone handles millions of vectors

## 🧪 Testing Components

### Test Embeddings
```python
from src.embeddings import EmbeddingService

embedder = EmbeddingService()
embedding = embedder.embed_text("Hello world")
print(f"Dimension: {embedder.dimension}, Shape: {embedding.shape}")
```

### Test Document Processing
```python
from src.document_processing import DocumentLoader, TextChunker

loader = DocumentLoader()
text = loader.load("document.pdf")

chunker = TextChunker(chunk_size=512)
chunks = chunker.chunk(text)
print(f"Created {len(chunks)} chunks")
```

## 🎓 Key Engineering Highlights

### For Technical Interviews

1. **Modular Design**: 
   - Clear separation of concerns
   - Easy to test and maintain
   - Swappable components (LLM, vector DB)

2. **Production Patterns**:
   - Configuration management
   - Health checks
   - Error handling
   - Logging
   - API documentation

3. **CPU Optimization**:
   - No GPU dependencies
   - Batch processing
   - Efficient embeddings

4. **Scalability**:
   - Stateless API design
   - Vector DB for large-scale retrieval
   - Async-ready (FastAPI)

5. **Best Practices**:
   - Type hints
   - Docstrings
   - Environment variables
   - Clean code structure

## 🔐 Security Notes

- Never commit `.env` file
- Use environment variables for secrets
- Implement authentication for production
- Validate file uploads
- Rate limit API endpoints

## 📈 Future Enhancements

- [ ] Self-hosted LLaMA integration
- [ ] Authentication & authorization
- [ ] Document versioning
- [ ] Multi-tenant support
- [ ] Caching layer (Redis)
- [ ] Advanced retrieval (hybrid search)
- [ ] Monitoring & observability
- [ ] Docker containerization

## 🤝 Contributing

This is a demonstration project for placement purposes. For production use, consider:

- Adding comprehensive tests
- Implementing proper authentication
- Setting up CI/CD pipelines
- Adding monitoring and alerting
- Implementing rate limiting

## 📄 License

MIT License - Free for educational and commercial use

## 👤 Author

Built for technical evaluation and placement demonstrations.

## 🆘 Troubleshooting

### API Not Starting
- Check if ports 8000/8501 are available
- Verify environment variables in `.env`
- Check Python version (3.9+ required)

### Embedding Model Download
- First run downloads the model (~80MB)
- Ensure internet connection
- Model cached in `~/.cache/huggingface`

### Pinecone Connection
- Verify API key and environment
- Check if index exists
- Confirm dimension matches (384 for all-MiniLM-L6-v2)

### Out of Memory
- Reduce batch size in config
- Use smaller chunk size
- Process fewer documents at once

---

**Enterprise Jarvis** - Production-Ready RAG for AMD CPU Hardware 🚀
