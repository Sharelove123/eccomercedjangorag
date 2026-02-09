"""
API views for the RAG Document Q&A system.
"""

import os
import logging

from django.conf import settings
from rest_framework import status
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework.parsers import MultiPartParser, FormParser, JSONParser

from .models import Document
from .serializers import (
    DocumentSerializer, 
    DocumentUploadSerializer, 
    QuerySerializer,
    QueryResponseSerializer
)
from .services.document_processor import DocumentProcessor
from .services.embedding_service import EmbeddingService
from .services.rag_service import RAGService

logger = logging.getLogger(__name__)


class DocumentListView(APIView):
    """
    GET: List all uploaded documents.
    """
    
    def get(self, request):
        """List all documents with their processing status."""
        documents = Document.objects.all()
        serializer = DocumentSerializer(documents, many=True)
        
        # Add vector store stats
        try:
            embedding_service = EmbeddingService()
            stats = embedding_service.get_collection_stats()
        except Exception:
            stats = {'total_chunks': 0}
        
        return Response({
            'documents': serializer.data,
            'total_documents': documents.count(),
            'total_chunks_in_vector_store': stats.get('total_chunks', 0)
        })


class DocumentUploadView(APIView):
    """
    POST: Upload and process a new document.
    """
    parser_classes = [MultiPartParser, FormParser]
    
    def post(self, request):
        """Upload and process a document."""
        serializer = DocumentUploadSerializer(data=request.data)
        
        if not serializer.is_valid():
            return Response(
                {'error': serializer.errors},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        file = serializer.validated_data['file']
        title = serializer.validated_data.get('title', file.name)
        file_extension = file.name.split('.')[-1].lower()
        
        # Create document record
        document = Document.objects.create(
            title=title,
            file=file,
            file_type=file_extension
        )
        
        try:
            # Process the document
            processor = DocumentProcessor()
            file_path = document.file.path
            
            # Extract and chunk the document
            chunks = processor.process_document(
                file_path=file_path,
                file_type=file_extension,
                document_id=document.id,
                title=title
            )
            
            if not chunks:
                document.delete()
                return Response(
                    {'error': 'No content could be extracted from the document'},
                    status=status.HTTP_400_BAD_REQUEST
                )
            
            # Add chunks to vector store
            embedding_service = EmbeddingService()
            chunk_count = embedding_service.add_documents(chunks)
            
            # Update document status
            document.processed = True
            document.chunk_count = chunk_count
            document.save()
            
            return Response({
                'message': 'Document uploaded and processed successfully',
                'document': DocumentSerializer(document).data,
                'chunks_created': chunk_count
            }, status=status.HTTP_201_CREATED)
            
        except Exception as e:
            logger.error(f"Error processing document: {e}")
            document.delete()
            return Response(
                {'error': f'Failed to process document: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class DocumentDetailView(APIView):
    """
    GET: Get document details.
    DELETE: Delete a document and its vectors.
    """
    
    def get(self, request, pk):
        """Get document details."""
        try:
            document = Document.objects.get(pk=pk)
            return Response(DocumentSerializer(document).data)
        except Document.DoesNotExist:
            return Response(
                {'error': 'Document not found'},
                status=status.HTTP_404_NOT_FOUND
            )
    
    def delete(self, request, pk):
        """Delete a document and its vectors from the store."""
        try:
            document = Document.objects.get(pk=pk)
        except Document.DoesNotExist:
            return Response(
                {'error': 'Document not found'},
                status=status.HTTP_404_NOT_FOUND
            )
        
        try:
            # Delete vectors from ChromaDB
            embedding_service = EmbeddingService()
            deleted_chunks = embedding_service.delete_document(document.id)
            
            # Delete the file
            if document.file and os.path.exists(document.file.path):
                os.remove(document.file.path)
            
            # Delete the document record
            document.delete()
            
            return Response({
                'message': 'Document deleted successfully',
                'chunks_removed': deleted_chunks
            })
            
        except Exception as e:
            logger.error(f"Error deleting document: {e}")
            return Response(
                {'error': f'Failed to delete document: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class QueryView(APIView):
    """
    POST: Query the knowledge base using RAG.
    """
    parser_classes = [JSONParser]
    
    def post(self, request):
        """Answer a question using RAG."""
        serializer = QuerySerializer(data=request.data)
        
        if not serializer.is_valid():
            return Response(
                {'error': serializer.errors},
                status=status.HTTP_400_BAD_REQUEST
            )
        
        question = serializer.validated_data['question']
        top_k = serializer.validated_data.get('top_k', 3)
        
        try:
            # Query using RAG service
            rag_service = RAGService()
            result = rag_service.query(question=question, top_k=top_k)
            
            return Response(result)
            
        except ValueError as e:
            return Response(
                {'error': str(e)},
                status=status.HTTP_400_BAD_REQUEST
            )
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return Response(
                {'error': f'Failed to process query: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )


class HealthCheckView(APIView):
    """
    GET: Health check endpoint with system stats.
    """
    
    def get(self, request):
        """Return system health and stats."""
        try:
            rag_service = RAGService()
            stats = rag_service.get_stats()
            
            return Response({
                'status': 'healthy',
                'documents_count': Document.objects.count(),
                'vector_store': stats,
                'api_configured': bool(settings.GOOGLE_API_KEY)
            })
        except Exception as e:
            return Response({
                'status': 'unhealthy',
                'error': str(e)
            }, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
