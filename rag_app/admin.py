"""
Django admin configuration for RAG app.
"""

from django.contrib import admin
from django.contrib import messages

from .models import Document
from .services.document_processor import DocumentProcessor
from .services.embedding_service import EmbeddingService


@admin.action(description="Process selected documents into vector store")
def process_documents(modeladmin, request, queryset):
    """
    Admin action to process documents that haven't been processed yet.
    Extracts text, creates chunks, and stores embeddings in ChromaDB.
    """
    processor = DocumentProcessor()
    embedding_service = EmbeddingService()
    
    processed_count = 0
    error_count = 0
    
    for document in queryset:
        if document.processed:
            messages.warning(request, f"'{document.title}' is already processed. Skipping.")
            continue
        
        try:
            # Process the document
            chunks = processor.process_document(
                file_path=document.file.path,
                file_type=document.file_type,
                document_id=document.id,
                title=document.title
            )
            
            if chunks:
                # Add to vector store
                chunk_count = embedding_service.add_documents(chunks)
                
                # Update document status
                document.processed = True
                document.chunk_count = chunk_count
                document.save()
                
                processed_count += 1
                messages.success(request, f"✓ '{document.title}' processed: {chunk_count} chunks created")
            else:
                error_count += 1
                messages.error(request, f"✗ '{document.title}': No content could be extracted")
                
        except Exception as e:
            error_count += 1
            messages.error(request, f"✗ '{document.title}': {str(e)}")
    
    if processed_count > 0:
        messages.info(request, f"Successfully processed {processed_count} document(s)")
    if error_count > 0:
        messages.warning(request, f"Failed to process {error_count} document(s)")


@admin.action(description="Reprocess selected documents (delete & recreate vectors)")
def reprocess_documents(modeladmin, request, queryset):
    """
    Admin action to reprocess documents - deletes existing vectors and recreates them.
    """
    processor = DocumentProcessor()
    embedding_service = EmbeddingService()
    
    for document in queryset:
        try:
            # Delete existing vectors
            if document.processed:
                embedding_service.delete_document(document.id)
            
            # Process the document
            chunks = processor.process_document(
                file_path=document.file.path,
                file_type=document.file_type,
                document_id=document.id,
                title=document.title
            )
            
            if chunks:
                chunk_count = embedding_service.add_documents(chunks)
                document.processed = True
                document.chunk_count = chunk_count
                document.save()
                messages.success(request, f"✓ '{document.title}' reprocessed: {chunk_count} chunks")
            else:
                document.processed = False
                document.chunk_count = 0
                document.save()
                messages.error(request, f"✗ '{document.title}': No content extracted")
                
        except Exception as e:
            messages.error(request, f"✗ '{document.title}': {str(e)}")


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    """Admin configuration for Document model."""
    
    list_display = ['title', 'file_type', 'processed', 'chunk_count', 'uploaded_at']
    list_filter = ['file_type', 'processed', 'uploaded_at']
    search_fields = ['title']
    readonly_fields = ['uploaded_at', 'processed', 'chunk_count']
    actions = [process_documents, reprocess_documents]
    
    fieldsets = (
        (None, {
            'fields': ('title', 'file', 'file_type')
        }),
        ('Processing Status', {
            'fields': ('processed', 'chunk_count', 'uploaded_at'),
            'classes': ('collapse',)
        }),
    )
