# RAG-Based Document Q&A System

An intelligent Document-Based Q&A System using **Django**, **LangChain**, **Google Gemini**, and **ChromaDB** for Retrieval Augmented Generation (RAG).

## 🚀 Features

- **Document Upload**: Support for PDF, TXT, and DOCX files
- **Semantic Search**: Vector embeddings using Google Gemini's embedding model
- **RAG Pipeline**: Context-aware Q&A using retrieval and LLM generation
- **REST API**: Clean, well-documented API endpoints
- **Persistent Storage**: ChromaDB for vector storage, SQLite for metadata

## 🏗️ Architecture

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   User Query    │────▶│  Semantic Search │────▶│    ChromaDB     │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                                │                        │
                                ▼                        │
                        ┌──────────────────┐            │
                        │ Relevant Chunks  │◀───────────┘
                        └──────────────────┘
                                │
                                ▼
                        ┌──────────────────┐
                        │  Gemini LLM      │
                        │  (Context + Q)   │
                        └──────────────────┘
                                │
                                ▼
                        ┌──────────────────┐
                        │  Final Answer    │
                        └──────────────────┘
```

## 📋 Requirements

- Python 3.10+
- Google Gemini API Key (free at [Google AI Studio](https://ai.google.dev/))

## 🛠️ Installation & Setup

### 1. Clone the Repository

```bash
cd eccomerceragdjango
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

```bash
# Copy the example file
copy .env.example .env  # Windows
cp .env.example .env    # Linux/Mac

# Edit .env and add your Google API key
GOOGLE_API_KEY=your_actual_api_key_here
```

### 5. Run Migrations

```bash
python manage.py migrate
```

### 6. Start the Server

```bash
python manage.py runserver
```

The API will be available at `http://localhost:8000`

## 📡 API Endpoints

### Health Check
```
GET /api/health/
```
Returns system status and statistics.

### Upload Document
```
POST /api/documents/upload/
Content-Type: multipart/form-data

Parameters:
- file: The document file (PDF, TXT, or DOCX)
- title: (Optional) Document title
```

**Example (curl):**
```bash
curl -X POST http://localhost:8000/api/documents/upload/ \
  -F "file=@sample.pdf" \
  -F "title=My Document"
```

### List Documents
```
GET /api/documents/
```
Returns all uploaded documents with processing status.

### Get Document Details
```
GET /api/documents/{id}/
```

### Delete Document
```
DELETE /api/documents/{id}/
```
Removes document and its vectors from the store.

### Query Knowledge Base
```
POST /api/query/
Content-Type: application/json

{
    "question": "What is the document about?",
    "top_k": 3  // Optional, default: 3
}
```

**Example (curl):**
```bash
curl -X POST http://localhost:8000/api/query/ \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main topics covered?"}'
```

**Response:**
```json
{
    "question": "What are the main topics covered?",
    "answer": "Based on the documents, the main topics covered include...",
    "sources": [
        {
            "title": "Document Title",
            "source_file": "filename.pdf",
            "similarity_score": 0.89,
            "text_preview": "Preview of the matching text..."
        }
    ],
    "confidence": 0.87
}
```

## 🔧 Design Decisions

### Why Django + DRF?
- Robust ORM for document metadata management
- Built-in admin interface for monitoring
- Excellent ecosystem and documentation
- Easy to extend and scale

### Why ChromaDB?
- Local, persistent vector storage (no external service needed)
- Simple API, integrates well with LangChain
- Free and open-source
- Suitable for development and small-scale production

### Why Google Gemini?
- Free tier available for development
- High-quality embeddings (embedding-001 model)
- Fast inference with gemini-1.5-flash
- Good performance on Q&A tasks

### RAG Pipeline Design
1. **Document Processing**: Extract text → Split into chunks (1000 chars, 200 overlap)
2. **Embedding**: Generate vectors using Gemini embedding model
3. **Storage**: Store in ChromaDB with metadata
4. **Retrieval**: Semantic search for top-k relevant chunks
5. **Generation**: LLM generates answer using retrieved context

## 📁 Project Structure

```
eccomerceragdjango/
├── config/                    # Django project settings
│   ├── settings.py           # Main configuration
│   ├── urls.py               # Root URL routing
│   └── wsgi.py               # WSGI entry point
├── rag_app/                   # RAG application
│   ├── models.py             # Document model
│   ├── views.py              # API views
│   ├── urls.py               # App URL routing
│   ├── serializers.py        # DRF serializers
│   ├── admin.py              # Admin configuration
│   └── services/             # Core services
│       ├── document_processor.py  # Text extraction & chunking
│       ├── embedding_service.py   # Vector embeddings
│       └── rag_service.py         # RAG Q&A pipeline
├── media/documents/           # Uploaded files storage
├── chroma_db/                 # Vector database storage
├── manage.py
├── requirements.txt
├── .env.example
└── README.md
```

## 🧪 Testing

### Manual Testing with Sample Document

1. Create a test document (`test.txt`):
```
This is a test document about artificial intelligence.
AI is transforming various industries including healthcare, finance, and education.
Machine learning is a subset of AI that enables systems to learn from data.
```

2. Upload the document:
```bash
curl -X POST http://localhost:8000/api/documents/upload/ \
  -F "file=@test.txt" \
  -F "title=AI Overview"
```

3. Query the system:
```bash
curl -X POST http://localhost:8000/api/query/ \
  -H "Content-Type: application/json" \
  -d '{"question": "What industries are being transformed by AI?"}'
```

## 🔐 Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `GOOGLE_API_KEY` | Google Gemini API key | Yes |
| `DEBUG` | Django debug mode (default: True) | No |
| `SECRET_KEY` | Django secret key | No (auto-generated) |
| `ALLOWED_HOSTS` | Allowed hostnames | No |

## 📈 Future Improvements

- [ ] Add authentication/authorization
- [ ] Support more file formats (Markdown, HTML)
- [ ] Implement conversation history
- [ ] Add document update functionality
- [ ] Implement caching for frequent queries
- [ ] Add rate limiting
- [ ] Deploy with Docker

## 📝 License

This project is created as an assignment for Vikashan Technologies.

---

Built with ❤️ using Django, LangChain, Google Gemini, and ChromaDB
#   e c c o m e r c e d j a n g o r a g  
 #   e c c o m e r c e d j a n g o r a g  
 #   e c c o m e r c e d j a n g o r a g  
 