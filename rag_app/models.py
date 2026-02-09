"""
Document model for tracking uploaded files.
"""

from django.db import models


class Document(models.Model):
    """
    Model to store uploaded document metadata.
    The actual document content is processed and stored in ChromaDB.
    """
    
    FILE_TYPE_CHOICES = [
        ('pdf', 'PDF'),
        ('txt', 'Text'),
        ('docx', 'Word Document'),
    ]
    
    title = models.CharField(max_length=255, help_text="Document title")
    file = models.FileField(upload_to='documents/', help_text="Uploaded document file")
    file_type = models.CharField(
        max_length=10, 
        choices=FILE_TYPE_CHOICES,
        help_text="Type of document"
    )
    uploaded_at = models.DateTimeField(auto_now_add=True, help_text="Upload timestamp")
    processed = models.BooleanField(default=False, help_text="Whether document has been processed into vectors")
    chunk_count = models.IntegerField(default=0, help_text="Number of chunks created from this document")
    
    class Meta:
        ordering = ['-uploaded_at']
    
    def __str__(self):
        return f"{self.title} ({self.file_type})"
    
    def get_file_extension(self):
        """Get the file extension from the uploaded file."""
        if self.file:
            return self.file.name.split('.')[-1].lower()
        return None
