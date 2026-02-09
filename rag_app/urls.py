"""
URL configuration for the RAG application.
"""

from django.urls import path
from .views import (
    DocumentListView,
    DocumentUploadView,
    DocumentDetailView,
    QueryView,
    HealthCheckView
)

urlpatterns = [
    # Document endpoints
    path('documents/', DocumentListView.as_view(), name='document-list'),
    path('documents/upload/', DocumentUploadView.as_view(), name='document-upload'),
    path('documents/<int:pk>/', DocumentDetailView.as_view(), name='document-detail'),
    
    # Query endpoint
    path('query/', QueryView.as_view(), name='query'),
    
    # Health check
    path('health/', HealthCheckView.as_view(), name='health-check'),
]
