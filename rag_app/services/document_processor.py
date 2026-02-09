"""
Document processing service for extracting text from various file formats.
"""

import os
import logging
from typing import List, Dict, Any

from django.conf import settings
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """
    Service for processing uploaded documents.
    Extracts text from PDF, TXT, and DOCX files and splits into chunks.
    """
    
    def __init__(self):
        """Initialize the document processor with text splitter."""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    
    def extract_text_from_pdf(self, file_path: str) -> str:
        """
        Extract text from a PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Extracted text as a string
        """
        try:
            from PyPDF2 import PdfReader
            
            reader = PdfReader(file_path)
            text_parts = []
            
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            
            return "\n".join(text_parts)
        except Exception as e:
            logger.error(f"Error extracting text from PDF: {e}")
            raise ValueError(f"Failed to process PDF: {str(e)}")
    
    def extract_text_from_txt(self, file_path: str) -> str:
        """
        Extract text from a TXT file.
        
        Args:
            file_path: Path to the TXT file
            
        Returns:
            Extracted text as a string
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
        except Exception as e:
            logger.error(f"Error extracting text from TXT: {e}")
            raise ValueError(f"Failed to process TXT: {str(e)}")
    
    def extract_text_from_docx(self, file_path: str) -> str:
        """
        Extract text from a DOCX file.
        
        Args:
            file_path: Path to the DOCX file
            
        Returns:
            Extracted text as a string
        """
        try:
            from docx import Document
            
            doc = Document(file_path)
            text_parts = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_parts.append(paragraph.text)
            
            return "\n".join(text_parts)
        except Exception as e:
            logger.error(f"Error extracting text from DOCX: {e}")
            raise ValueError(f"Failed to process DOCX: {str(e)}")
    
    def extract_text(self, file_path: str, file_type: str) -> str:
        """
        Extract text from a document based on its type.
        
        Args:
            file_path: Path to the document file
            file_type: Type of the document (pdf, txt, docx)
            
        Returns:
            Extracted text as a string
        """
        extractors = {
            'pdf': self.extract_text_from_pdf,
            'txt': self.extract_text_from_txt,
            'docx': self.extract_text_from_docx,
        }
        
        extractor = extractors.get(file_type.lower())
        if not extractor:
            raise ValueError(f"Unsupported file type: {file_type}")
        
        return extractor(file_path)
    
    def split_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """
        Split text into chunks with metadata.
        
        Args:
            text: The text to split
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List of dictionaries containing chunk text and metadata
        """
        if not text.strip():
            return []
        
        chunks = self.text_splitter.split_text(text)
        
        result = []
        for i, chunk in enumerate(chunks):
            chunk_data = {
                'text': chunk,
                'chunk_index': i,
                'total_chunks': len(chunks),
            }
            if metadata:
                chunk_data.update(metadata)
            result.append(chunk_data)
        
        return result
    
    def process_document(self, file_path: str, file_type: str, document_id: int, title: str) -> List[Dict[str, Any]]:
        """
        Process a document: extract text and split into chunks.
        
        Args:
            file_path: Path to the document file
            file_type: Type of the document
            document_id: ID of the document in the database
            title: Title of the document
            
        Returns:
            List of chunks with metadata
        """
        logger.info(f"Processing document: {title} (ID: {document_id})")
        
        # Extract text
        text = self.extract_text(file_path, file_type)
        
        # Create metadata
        metadata = {
            'document_id': document_id,
            'title': title,
            'file_type': file_type,
            'source': os.path.basename(file_path),
        }
        
        # Split into chunks
        chunks = self.split_text(text, metadata)
        
        logger.info(f"Created {len(chunks)} chunks from document: {title}")
        
        return chunks
