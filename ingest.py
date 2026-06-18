"""
ingest.py - Simple PDF ingestion for RAG
"""

import os
import re
import pickle
import numpy as np
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

PDF_FILENAME = "Statistics.pdf"
DATA_PATH = f"data/{PDF_FILENAME}"
DB_PATH = "faiss_db"

def clean_text(text):
    """Clean PDF text"""
    if not text:
        return ""
    text = re.sub(r'Page\s+\d+\s+of\s+\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_text_from_pdf(pdf_path):
    """Extract and chunk text from PDF"""
    print(f"📄 Reading {os.path.basename(pdf_path)}...")
    
    text_chunks = []
    metadata = []
    
    with open(pdf_path, 'rb') as file:
        reader = PdfReader(file)
        
        for page_num, page in enumerate(reader.pages, 1):
            text = clean_text(page.extract_text())
            
            if len(text) > 100:
                # Split into sentences
                sentences = [s.strip() for s in text.split('. ') if s.strip()]
                current_chunk = []
                current_length = 0
                
                for sentence in sentences:
                    current_chunk.append(sentence)
                    current_length += len(sentence.split())
                    
                    if current_length >= 150:
                        chunk_text = '. '.join(current_chunk) + '.'
                        text_chunks.append(chunk_text)
                        metadata.append({
                            "page": page_num,
                            "source": PDF_FILENAME,
                            "pdf_id": PDF_FILENAME
                        })
                        current_chunk = []
                        current_length = 0
                
                if current_chunk:
                    chunk_text = '. '.join(current_chunk) + '.'
                    text_chunks.append(chunk_text)
                    metadata.append({
                        "page": page_num,
                        "source": PDF_FILENAME,
                        "pdf_id": PDF_FILENAME
                    })
            
            if page_num % 10 == 0:
                print(f"  Processed {page_num} pages...")
    
    print(f"✅ Extracted {len(text_chunks)} chunks")
    return text_chunks, metadata

def create_embeddings(text_chunks):
    """Create embeddings"""
    print("🔄 Creating embeddings...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(text_chunks, show_progress_bar=True, batch_size=32)
    print(f"✅ Created {len(embeddings)} embeddings")
    return embeddings, model

def save_to_database(texts, metadata, embeddings):
    """Save or append to FAISS database"""
    os.makedirs(DB_PATH, exist_ok=True)
    
    faiss_file = f"{DB_PATH}/index.faiss"
    pkl_file = f"{DB_PATH}/index.pkl"
    
    # Load existing if available
    if os.path.exists(faiss_file) and os.path.exists(pkl_file):
        print("📚 Appending to existing database...")
        index = faiss.read_index(faiss_file)
        with open(pkl_file, 'rb') as f:
            existing_data = pickle.load(f)
        
        existing_texts = existing_data.get("texts", [])
        existing_metadata = existing_data.get("metadata", [])
        
        # Combine and save
        all_texts = existing_texts + texts
        all_metadata = existing_metadata + metadata
        index.add(embeddings.astype('float32'))
        
        print(f"✅ Added {len(texts)} new documents")
        print(f"📊 Total: {len(all_texts)} documents")
    else:
        print("📚 Creating new database...")
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings.astype('float32'))
        all_texts = texts
        all_metadata = metadata
        print(f"✅ Created with {len(texts)} documents")
    
    # Save
    faiss.write_index(index, faiss_file)
    with open(pkl_file, 'wb') as f:
        pickle.dump({
            "texts": all_texts,
            "metadata": all_metadata,
            "dimension": embeddings.shape[1]
        }, f)

def ingest():
    """Main ingestion function"""
    print("=" * 50)
    print(f"📥 INGESTING: {PDF_FILENAME}")
    print("=" * 50)
    
    if not os.path.exists(DATA_PATH):
        print(f"❌ ERROR: PDF not found at {DATA_PATH}")
        return
    
    # Check if database exists and ask for confirmation
    if os.path.exists(f"{DB_PATH}/index.faiss"):
        print("⚠️  Database already exists. This will APPEND new content.")
        response = input("Continue? (y/n): ").lower().strip()
        if response != 'y':
            print("❌ Cancelled.")
            return
    
    # Process PDF
    text_chunks, metadata = extract_text_from_pdf(DATA_PATH)
    if not text_chunks:
        print("❌ No text extracted")
        return
    
    embeddings, _ = create_embeddings(text_chunks)
    save_to_database(text_chunks, metadata, embeddings)
    
    print("=" * 50)
    print("🎉 INGESTION COMPLETE!")
    print("=" * 50)

if __name__ == "__main__":
    ingest()
