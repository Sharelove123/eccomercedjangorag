"""
RAG (Retrieval Augmented Generation) service for Q&A functionality.
"""

import logging
from typing import Dict, Any, List

from django.conf import settings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class RAGService:
    """
    Service for Retrieval Augmented Generation Q&A.
    Combines semantic search with LLM for accurate, context-aware responses.
    """
    
    # Prompt template for Q&A
    QA_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based on the provided context.
Use the following pieces of context to answer the question. If you don't know the answer based on the context, 
say "I don't have enough information to answer this question based on the available documents."

Be concise but thorough in your response. Always cite the source document when providing information.

Context:
{context}

Question: {question}

Answer:"""
    
    def __init__(self):
        """Initialize the RAG service."""
        self.embedding_service = EmbeddingService()
        self._llm = None
        self._chain = None
    
    @property
    def llm(self) -> ChatGoogleGenerativeAI:
        """Get or initialize the Gemini LLM."""
        if self._llm is None:
            api_key = settings.GOOGLE_API_KEY
            if not api_key:
                raise ValueError("GOOGLE_API_KEY is not configured")
            
            self._llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=api_key,
                temperature=0.3,  # Lower temperature for more factual responses
                max_output_tokens=1024
            )
        return self._llm
    
    @property
    def chain(self):
        """Get or initialize the QA chain using LCEL."""
        if self._chain is None:
            prompt = ChatPromptTemplate.from_template(self.QA_PROMPT_TEMPLATE)
            self._chain = prompt | self.llm | StrOutputParser()
        return self._chain
    
    def format_context(self, search_results: List[Dict[str, Any]]) -> str:
        """
        Format search results into a context string.
        
        Args:
            search_results: List of search results with text and metadata
            
        Returns:
            Formatted context string
        """
        context_parts = []
        
        for i, result in enumerate(search_results, 1):
            text = result['text']
            metadata = result.get('metadata', {})
            source = metadata.get('title', metadata.get('source', 'Unknown'))
            
            context_parts.append(f"[Source {i}: {source}]\n{text}")
        
        return "\n\n---\n\n".join(context_parts)
    
    def query(self, question: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Answer a question using RAG.
        
        Args:
            question: The question to answer
            top_k: Number of relevant chunks to retrieve
            
        Returns:
            Dictionary with answer, sources, and confidence
        """
        logger.info(f"Processing query: {question}")
        
        # Step 1: Retrieve relevant documents
        search_results = self.embedding_service.search(question, top_k=top_k)
        
        if not search_results:
            return {
                'question': question,
                'answer': "I don't have any documents to search. Please upload some documents first.",
                'sources': [],
                'confidence': 0.0
            }
        
        # Step 2: Format context
        context = self.format_context(search_results)
        
        # Step 3: Generate answer using LLM
        try:
            answer = self.chain.invoke({
                'context': context,
                'question': question
            })
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return {
                'question': question,
                'answer': f"Error generating response: {str(e)}",
                'sources': [],
                'confidence': 0.0
            }
        
        # Step 4: Calculate confidence based on similarity scores
        avg_similarity = sum(r['similarity_score'] for r in search_results) / len(search_results)
        
        # Format sources for response
        sources = []
        for result in search_results:
            metadata = result.get('metadata', {})
            sources.append({
                'title': metadata.get('title', 'Unknown'),
                'source_file': metadata.get('source', ''),
                'chunk_index': metadata.get('chunk_index', 0),
                'similarity_score': result['similarity_score'],
                'text_preview': result['text'][:200] + '...' if len(result['text']) > 200 else result['text']
            })
        
        return {
            'question': question,
            'answer': answer,
            'sources': sources,
            'confidence': round(avg_similarity, 4)
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the RAG system."""
        return self.embedding_service.get_collection_stats()
