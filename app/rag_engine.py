"""
RAG Engine Module

Core retrieval-augmented generation engine that handles document processing,
embedding generation, vector storage, and LLM-powered question answering.
"""

import os
import logging
from typing import Optional

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document, HumanMessage

from PyPDF2 import PdfReader
from docx import Document as DocxDocument

from app.config import settings

logger = logging.getLogger(__name__)

RAG_PROMPT_TEMPLATE = """You are an expert AI assistant. Answer the question based ONLY on the provided context.
If the context doesn't contain enough information, say so clearly.
Provide a detailed, well-structured answer with proper formatting.

Context:
{context}

Question: {question}

Instructions:
- Answer based strictly on the provided context
- If you're unsure, indicate your confidence level
- Use bullet points and clear formatting for readability
- Cite which parts of the context support your answer"""


class RAGEngine:
    """
    Retrieval-Augmented Generation engine that processes documents,
    stores embeddings in FAISS, and answers questions using Groq LLM.
    """

    def __init__(self) -> None:
        """Initialize the RAG engine with embeddings, LLM, and storage."""
        try:
            logger.info("Initializing RAG Engine...")

            # Initialize the embedding model
            self.embeddings = HuggingFaceEmbeddings(
                model_name=settings.EMBEDDING_MODEL,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )

            # Initialize the Groq LLM
            self.llm = ChatGroq(
                api_key=settings.GROQ_API_KEY,
                model_name=settings.MODEL_NAME,
                temperature=0.3,
            )

            # Vector store and document tracking
            self.vector_store: Optional[FAISS] = None
            self.documents: list[dict] = []
            self.total_chunks: int = 0

            # Ensure the upload directory exists
            os.makedirs(settings.UPLOAD_DIR, exist_ok=True)

            logger.info("RAG Engine initialized successfully.")
        except Exception as e:
            logger.error("Failed to initialize RAG Engine: %s", e)
            raise

    # ------------------------------------------------------------------
    # Document processing
    # ------------------------------------------------------------------

    def _extract_text_from_pdf(self, file_path: str) -> list[str]:
        """Extract text from a PDF file, returning a list of page texts."""
        try:
            reader = PdfReader(file_path)
            pages: list[str] = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return pages
        except Exception as e:
            logger.error("Error extracting text from PDF '%s': %s", file_path, e)
            raise ValueError(f"Failed to read PDF file: {e}") from e

    def _extract_text_from_docx(self, file_path: str) -> list[str]:
        """Extract text from a DOCX file, returning a list of paragraph texts."""
        try:
            doc = DocxDocument(file_path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return paragraphs
        except Exception as e:
            logger.error("Error extracting text from DOCX '%s': %s", file_path, e)
            raise ValueError(f"Failed to read DOCX file: {e}") from e

    def _extract_text_from_txt(self, file_path: str) -> list[str]:
        """Extract text from a plain-text file."""
        try:
            with open(file_path, "r", encoding="utf-8") as fh:
                content = fh.read()
            return [content] if content.strip() else []
        except Exception as e:
            logger.error("Error reading TXT file '%s': %s", file_path, e)
            raise ValueError(f"Failed to read TXT file: {e}") from e

    def process_file(self, file_path: str, filename: str) -> dict:
        """
        Process an uploaded file: extract text, chunk it, and index in FAISS.

        Args:
            file_path: Absolute path to the saved file on disk.
            filename: Original name of the uploaded file.

        Returns:
            A dict containing processing statistics.
        """
        try:
            ext = os.path.splitext(filename)[1].lower()

            # Extract raw text based on file type
            if ext == ".pdf":
                raw_pages = self._extract_text_from_pdf(file_path)
            elif ext == ".docx":
                raw_pages = self._extract_text_from_docx(file_path)
            elif ext == ".txt":
                raw_pages = self._extract_text_from_txt(file_path)
            else:
                raise ValueError(f"Unsupported file type: {ext}")

            if not raw_pages:
                raise ValueError("No text content could be extracted from the file.")

            full_text = "\n\n".join(raw_pages)

            # Split into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=settings.CHUNK_SIZE,
                chunk_overlap=settings.CHUNK_OVERLAP,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""],
            )

            chunks = text_splitter.create_documents(
                texts=[full_text],
                metadatas=[{"source": filename, "file_type": ext}],
            )

            # Add page/section metadata to each chunk
            for idx, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = idx
                chunk.metadata["total_chunks"] = len(chunks)

            # Create or update the FAISS vector store
            if self.vector_store is None:
                self.vector_store = FAISS.from_documents(chunks, self.embeddings)
            else:
                self.vector_store.add_documents(chunks)

            # Track document metadata
            doc_info = {
                "filename": filename,
                "file_type": ext,
                "pages": len(raw_pages),
                "chunks": len(chunks),
                "characters": len(full_text),
            }
            self.documents.append(doc_info)
            self.total_chunks += len(chunks)

            logger.info(
                "Processed '%s': %d pages/sections, %d chunks created.",
                filename,
                len(raw_pages),
                len(chunks),
            )

            return {
                "filename": filename,
                "pages": len(raw_pages),
                "chunks": len(chunks),
                "characters": len(full_text),
                "status": "success",
                "message": f"Successfully processed '{filename}'.",
            }

        except ValueError:
            raise
        except Exception as e:
            logger.error("Error processing file '%s': %s", filename, e)
            return {
                "filename": filename,
                "status": "error",
                "message": f"Failed to process file: {e}",
            }

    # ------------------------------------------------------------------
    # Question answering
    # ------------------------------------------------------------------

    def query(self, question: str) -> dict:
        """
        Answer a question using retrieval-augmented generation.

        Args:
            question: The user's natural-language question.

        Returns:
            A dict with the answer, supporting sources, and confidence.
        """
        if self.vector_store is None:
            return {
                "answer": "No documents have been uploaded yet. Please upload documents before asking questions.",
                "sources": [],
                "confidence": "none",
            }

        try:
            # Retrieve the most relevant chunks
            retrieved_docs = self.vector_store.similarity_search_with_score(
                question, k=settings.TOP_K
            )

            if not retrieved_docs:
                return {
                    "answer": "No relevant information was found in the uploaded documents.",
                    "sources": [],
                    "confidence": "low",
                }

            # Build context from retrieved documents
            context_parts: list[str] = []
            sources: list[dict] = []
            total_score: float = 0.0

            for doc, score in retrieved_docs:
                context_parts.append(doc.page_content)
                sources.append(
                    {
                        "content": doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""),
                        "metadata": doc.metadata,
                        "relevance_score": round(float(score), 4),
                    }
                )
                total_score += float(score)

            context = "\n\n---\n\n".join(context_parts)

            # Determine confidence based on average similarity score
            avg_score = total_score / len(retrieved_docs) if retrieved_docs else 0
            if avg_score < 0.5:
                confidence = "high"
            elif avg_score < 1.0:
                confidence = "medium"
            else:
                confidence = "low"

            # Build the prompt and call the LLM
            prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)
            response = self.llm.invoke([HumanMessage(content=prompt)])

            answer = response.content if hasattr(response, "content") else str(response)

            logger.info("Answered question (confidence=%s): %s", confidence, question[:80])

            return {
                "answer": answer,
                "sources": sources,
                "confidence": confidence,
            }

        except Exception as e:
            logger.error("Error answering question: %s", e)
            return {
                "answer": f"An error occurred while processing your question: {e}",
                "sources": [],
                "confidence": "error",
            }

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def get_stats(self) -> dict:
        """Return current statistics about the RAG engine state."""
        return {
            "total_documents": len(self.documents),
            "total_chunks": self.total_chunks,
            "processed_files": self.documents,
            "vector_store_ready": self.vector_store is not None,
        }

    def clear(self) -> None:
        """Reset the vector store and all tracked documents."""
        self.vector_store = None
        self.documents = []
        self.total_chunks = 0
        logger.info("RAG Engine cleared — all documents and vectors removed.")
