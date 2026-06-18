"""
rag.py - Simple RAG implementation
"""

import os
import re
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import ollama

DB_PATH = "faiss_db"

class RAGSystem:
    def __init__(self):
        self.model = None
        self.index = None
        self.texts = None
        self.metadata = None
        self.loaded = False
    
    def load(self):
        """Lazy load resources"""
        if self.loaded:
            return
        
        faiss_file = f"{DB_PATH}/index.faiss"
        pkl_file = f"{DB_PATH}/index.pkl"
        
        if not (os.path.exists(faiss_file) and os.path.exists(pkl_file)):
            print("❌ Database not found. Run ingest.py first.")
            return
        
        try:
            self.index = faiss.read_index(faiss_file)
            with open(pkl_file, 'rb') as f:
                data = pickle.load(f)
            self.texts = data["texts"]
            self.metadata = data["metadata"]
            self.model = SentenceTransformer('all-MiniLM-L6-v2')
            self.loaded = True
            print(f"✅ Loaded {len(self.texts)} documents")
        except Exception as e:
            print(f"❌ Error loading: {e}")
    
    def get_context(self, query, top_k=2):
        """Get relevant context for query"""
        self.load()
        if not self.loaded:
            return ""
        
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(query_embedding.astype('float32'), top_k)
        
        # Check if we have a good match
        if len(distances[0]) > 0 and distances[0][0] < 1.5:
            context_parts = []
            for idx in indices[0]:
                if 0 <= idx < len(self.texts):
                    context_parts.append(self.texts[idx])
            return "\n\n".join(context_parts)
        
        return ""
    
    def get_answer(self, query):
        """Get answer using RAG"""
        # Handle greetings quickly
        if query.lower().strip() in ["hi", "hello", "hey", "hi!", "hello!","hai"]:
            return "Hello! 👋 How can I help you today?"
        
        # Get context
        context = self.get_context(query)
        
        # Build prompt
        if context:
            prompt = f"""Using this information, answer the question naturally:

{context}

Question: {query}

Provide a clear, direct answer."""
        else:
            prompt = f"Question: {query}\n\nAnswer:"
        
        try:
            response = ollama.chat(
                model='phi3:mini',
                messages=[
                    {'role': 'system', 'content': 'Give clear, direct answers. Never mention sources or page numbers.'},
                    {'role': 'user', 'content': prompt}
                ],
                options={'temperature': 0.3, 'num_predict': 250}
            )
            
            answer = response['message']['content'].strip()
            # Clean any remaining source references
            answer = re.sub(r'\([Pp]age.*?\)|\[[Pp]age.*?\]', '', answer)
            return re.sub(r'\s+', ' ', answer).strip()
            
        except Exception as e:
            print(f"❌ Ollama error: {e}")
            return "I encountered an error. Please try again."

# Global instance
rag = RAGSystem()

def get_answer_with_ollama(query):
    """Main function for Streamlit app"""
    return rag.get_answer(query)

# Legacy compatibility
def get_answer(query):
    return get_answer_with_ollama(query)


