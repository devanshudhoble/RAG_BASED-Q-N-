"""
FastAPI Application — RAG-based Q&A System

Exposes REST endpoints for document upload, question answering,
system statistics, and health checks.
"""

import os
import logging
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field
from starlette.requests import Request

from app.config import settings
from app.rag_engine import RAGEngine

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="RAG-based Q&A System",
    description=(
        "A professional Retrieval-Augmented Generation backend that lets you "
        "upload documents (PDF, DOCX, TXT), index them with FAISS, and ask "
        "natural-language questions answered by a Groq-hosted LLM."
    ),
    version="1.0.0",
)

# CORS — allow all origins for development convenience
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files & templates
static_dir = Path("static")
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

templates_dir = Path("app/templates")
templates_dir.mkdir(parents=True, exist_ok=True)
templates = Jinja2Templates(directory=str(templates_dir))

# RAG Engine singleton
rag_engine = RAGEngine()

# Allowed upload extensions
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    """Request body for the /api/query endpoint."""
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask against the uploaded documents.",
    )


# ---------------------------------------------------------------------------
# Startup event
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event() -> None:
    """Ensure the uploads directory exists when the app starts."""
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    logger.info("Upload directory ready: %s", settings.UPLOAD_DIR)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
async def index(request: Request):
    """Render the main UI page."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a document for RAG indexing.

    Supported formats: PDF, DOCX, TXT.
    Maximum file size is controlled by MAX_FILE_SIZE_MB in settings.
    """
    try:
        # Validate file extension
        filename = file.filename or "unknown"
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type '{ext}'. Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}",
            )

        # Read and validate file size
        contents = await file.read()
        size_mb = len(contents) / (1024 * 1024)
        if size_mb > settings.MAX_FILE_SIZE_MB:
            raise HTTPException(
                status_code=400,
                detail=f"File size ({size_mb:.1f} MB) exceeds the {settings.MAX_FILE_SIZE_MB} MB limit.",
            )

        # Persist to disk
        file_path = os.path.join(settings.UPLOAD_DIR, filename)
        with open(file_path, "wb") as fh:
            fh.write(contents)

        # Process through RAG engine
        result = rag_engine.process_file(file_path, filename)

        if result.get("status") == "error":
            raise HTTPException(status_code=500, detail=result.get("message", "Processing failed."))

        stats = rag_engine.get_stats()

        return JSONResponse(
            content={
                "result": result,
                "stats": stats,
            }
        )

    except HTTPException:
        raise
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.error("Upload error: %s", e)
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")


@app.post("/api/query")
async def query_documents(body: QueryRequest):
    """Ask a question against the uploaded and indexed documents."""
    try:
        result = rag_engine.query(body.question)
        return JSONResponse(content=result)
    except Exception as e:
        logger.error("Query error: %s", e)
        raise HTTPException(status_code=500, detail=f"An error occurred while answering: {e}")


@app.get("/api/stats")
async def get_stats():
    """Return current system statistics."""
    try:
        return JSONResponse(content=rag_engine.get_stats())
    except Exception as e:
        logger.error("Stats error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/clear")
async def clear_documents():
    """Clear all indexed documents and reset the vector store."""
    try:
        rag_engine.clear()
        return JSONResponse(
            content={
                "status": "success",
                "message": "All documents and vectors have been cleared.",
            }
        )
    except Exception as e:
        logger.error("Clear error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    """Lightweight health-check endpoint."""
    return JSONResponse(
        content={
            "status": "healthy",
            "version": "1.0.0",
        }
    )


# ---------------------------------------------------------------------------
# Entrypoint for direct execution / Render deployment
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
