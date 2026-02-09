"""
Serializers for the RAG application.
"""

from rest_framework import serializers
from .models import Document


class DocumentSerializer(serializers.ModelSerializer):
    """Serializer for Document model."""
    
    class Meta:
        model = Document
        fields = ['id', 'title', 'file', 'file_type', 'uploaded_at', 'processed', 'chunk_count']
        read_only_fields = ['id', 'uploaded_at', 'processed', 'chunk_count', 'file_type']


class DocumentUploadSerializer(serializers.Serializer):
    """Serializer for document upload."""
    
    title = serializers.CharField(max_length=255, required=False)
    file = serializers.FileField()
    
    def validate_file(self, value):
        """Validate the uploaded file type."""
        allowed_extensions = ['pdf', 'txt', 'docx']
        extension = value.name.split('.')[-1].lower()
        
        if extension not in allowed_extensions:
            raise serializers.ValidationError(
                f"Unsupported file type. Allowed types: {', '.join(allowed_extensions)}"
            )
        
        # Check file size (max 10MB)
        max_size = 10 * 1024 * 1024  # 10MB
        if value.size > max_size:
            raise serializers.ValidationError("File size must be less than 10MB")
        
        return value


class QuerySerializer(serializers.Serializer):
    """Serializer for query requests."""
    
    question = serializers.CharField(
        max_length=1000, 
        help_text="The question to ask about the documents"
    )
    top_k = serializers.IntegerField(
        default=3, 
        min_value=1, 
        max_value=10,
        help_text="Number of relevant chunks to retrieve"
    )


class QueryResponseSerializer(serializers.Serializer):
    """Serializer for query responses."""
    
    question = serializers.CharField()
    answer = serializers.CharField()
    sources = serializers.ListField(
        child=serializers.DictField(),
        help_text="List of source documents used to generate the answer"
    )
    confidence = serializers.FloatField(
        help_text="Confidence score of the response"
    )
