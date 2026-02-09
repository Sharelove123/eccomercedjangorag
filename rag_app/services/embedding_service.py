"""
Embedding service for generating and storing vector embeddings using ChromaDB.
"""

import logging
from typing import List, Dict, Any, Optional

from django.conf import settings

import chromadb
from chromadb.config import Settings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Service for managing vector embeddings using ChromaDB and Google Gemini.
    """
    
    COLLECTION_NAME = "document_embeddings"
    
    def __init__(self):
        """Initialize the embedding service with ChromaDB and Gemini embeddings."""
        self._client = None
        self._collection = None
        self._embeddings = None
    
    @property
    def embeddings(self) -> GoogleGenerativeAIEmbeddings:
        """Get or initialize the Gemini embeddings model."""
        if self._embeddings is None:
            api_key = settings.GOOGLE_API_KEY
            if not api_key:
                raise ValueError("GOOGLE_API_KEY is not configured")
            
            self._embeddings = GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=api_key
            )
        return self._embeddings
    
    @property
    def client(self) -> chromadb.Client:
        """Get or initialize the ChromaDB client."""
        if self._client is None:
            persist_dir = str(settings.CHROMA_PERSIST_DIRECTORY)
            self._client = chromadb.PersistentClient(
                path=persist_dir,
                settings=Settings(anonymized_telemetry=False)
            )
        return self._client
    
    @property
    def collection(self):
        """Get or create the ChromaDB collection."""
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"description": "Document embeddings for RAG Q&A system"}
            )
        return self._collection
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """
        Generate embeddings for a list of texts.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            List of embedding vectors
        """
        if not texts:
            return []
        
        try:
            embeddings = self.embeddings.embed_documents(texts)
            return embeddings
        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise ValueError(f"Failed to generate embeddings: {str(e)}")
    
    def add_documents(self, chunks: List[Dict[str, Any]]) -> int:
        """
        Add document chunks to the vector store.
        
        Args:
            chunks: List of chunk dictionaries with 'text' and metadata
            
        Returns:
            Number of chunks added
        """
        if not chunks:
            return 0
        
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.generate_embeddings(texts)
        
        # Prepare data for ChromaDB
        ids = []
        metadatas = []
        
        for i, chunk in enumerate(chunks):
            # Create unique ID
            doc_id = chunk.get('document_id', 0)
            chunk_idx = chunk.get('chunk_index', i)
            ids.append(f"doc_{doc_id}_chunk_{chunk_idx}")
            
            # Prepare metadata (ChromaDB requires specific types)
            metadata = {
                'document_id': str(doc_id),
                'title': chunk.get('title', ''),
                'chunk_index': chunk_idx,
                'total_chunks': chunk.get('total_chunks', 1),
                'source': chunk.get('source', ''),
                'file_type': chunk.get('file_type', ''),
            }
            metadatas.append(metadata)
        
        # Add to collection
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        logger.info(f"Added {len(chunks)} chunks to vector store")
        return len(chunks)
    
    def search(self, query: str, top_k: int = 3, filter_dict: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Search for similar documents using semantic search.
        
        Args:
            query: The search query
            top_k: Number of results to return
            filter_dict: Optional filter for metadata
            
        Returns:
            List of matching documents with scores
        """
        # Generate query embedding
        query_embedding = self.embeddings.embed_query(query)
        
        # Search in ChromaDB
        where_filter = None
        if filter_dict:
            where_filter = filter_dict
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        
        if results and results['documents'] and results['documents'][0]:
            documents = results['documents'][0]
            metadatas = results['metadatas'][0] if results['metadatas'] else [{}] * len(documents)
            distances = results['distances'][0] if results['distances'] else [0] * len(documents)
            
            for doc, meta, dist in zip(documents, metadatas, distances):
                # Convert distance to similarity score (ChromaDB uses L2 distance)
                # Lower distance = higher similarity
                similarity = 1 / (1 + dist)
                
                formatted_results.append({
                    'text': doc,
                    'metadata': meta,
                    'similarity_score': round(similarity, 4)
                })
        
        return formatted_results
    
    def delete_document(self, document_id: int) -> int:
        """
        Delete all chunks for a specific document.
        
        Args:
            document_id: ID of the document to delete
            
        Returns:
            Number of chunks deleted
        """
        try:
            # Get all chunks for this document
            results = self.collection.get(
                where={"document_id": str(document_id)}
            )
            
            if results and results['ids']:
                self.collection.delete(ids=results['ids'])
                logger.info(f"Deleted {len(results['ids'])} chunks for document {document_id}")
                return len(results['ids'])
            
            return 0
        except Exception as e:
            logger.error(f"Error deleting document {document_id}: {e}")
            return 0
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector store."""
        count = self.collection.count()
        return {
            'total_chunks': count,
            'collection_name': self.COLLECTION_NAME
        }
