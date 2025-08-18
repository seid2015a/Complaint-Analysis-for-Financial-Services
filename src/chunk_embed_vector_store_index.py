# -*- coding: utf-8 -*-
"""
@author: seid a
"""

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle
import os

'''
# Load filtered data
df = pd.read_csv('../data/processed/filtered_complaints.csv')

# Chunking
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = []
metadata = []
for idx, row in df.iterrows():
    splits = text_splitter.split_text(row['Consumer complaint narrative'])
    for split in splits:
        chunks.append(split)
        metadata.append({
            'complaint_id': row['Complaint ID'],
            'product': row['Product']
        })

'''
# Load filtered data
print(f'current working directory: {os.getcwd()}')

df = pd.read_csv('../data/processed/filtered_complaints.csv')

# Step 1: Clean the text column - replace NaN with empty string and enforce string type
df['Consumer complaint narrative'] = df['Consumer complaint narrative'].fillna('').astype(str)

# Step 2: Initialize the text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]  # Explicit separators (optional)
)

# Step 3: Process rows with validation
chunks = []
metadata = []

for idx, row in df.iterrows():
    complaint_text = row['Consumer complaint narrative']
    
    # Skip empty texts (optional)
    if not complaint_text.strip():
        continue
    
    # Split the text into chunks
    splits = text_splitter.split_text(complaint_text)
    
    # Store chunks and metadata
    for split in splits:
        chunks.append(split)
        metadata.append({
            'complaint_id': row['Complaint ID'],
            'product': row['Product']
        })

# Optional: Verify no floats/NaN slipped through
assert all(isinstance(chunk, str) for chunk in chunks), "Found non-string chunks!"

# Embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')
embeddings = model.encode(chunks)

# FAISS index
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)
index.add(np.array(embeddings))

# Save
os.makedirs('../data/vector_store', exist_ok=True)
faiss.write_index(index, '../vector_store/faiss_index.index')
with open('../data/vector_store/metadata.pkl', 'wb') as f:
    pickle.dump(metadata, f)
with open('../data/vector_store/chunks.pkl', 'wb') as f:
    pickle.dump(chunks, f)