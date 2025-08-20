# -*- coding: utf-8 -*-
"""
@author: seid a
"""

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss
import pickle
import smtplib
from email.mime.text import MIMEText
from datetime import datetime, timedelta
import os

# Load vector store and data
index = faiss.read_index('../data/vector_store/faiss_index.index')
with open('../data/vector_store/metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)
with open('../data/vector_store/chunks.pkl', 'rb') as f:
    chunks = pickle.load(f)
df = pd.read_csv('../data/processed/filtered_complaints.csv')

# Sentiment analysis
sentiment_analyzer = pipeline('sentiment-analysis', model='distilbert-base-uncased-finetuned-sst-2-english')

# Load embedding model
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

def get_recent_complaints(days=30):
    # Filter complaints from last 30 days (assumes 'Date received' in data)
    cutoff_date = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    recent_df = df[df['Date received'] >= cutoff_date]
    recent_indices = [i for i, meta in enumerate(metadata) if meta['complaint_id'] in recent_df['Complaint ID'].values]
    recent_chunks = [chunks[i] for i in recent_indices]
    recent_metadata = [metadata[i] for i in recent_indices]
    recent_embeddings = embed_model.encode(recent_chunks)
    return recent_chunks, recent_metadata, recent_embeddings, recent_indices

def cluster_complaints(embeddings, eps=0.5, min_samples=10):
    # Cluster using DBSCAN
    clustering = DBSCAN(eps=eps, min_samples=min_samples, metric='cosine').fit(embeddings)
    return clustering.labels_

def analyze_sentiment(chunks):
    # Get sentiment scores (negative = high severity)
    sentiments = sentiment_analyzer(chunks)
    return [s['score'] if s['label'] == 'NEGATIVE' else 1 - s['score'] for s in sentiments]

def send_alert(subject, body, to_email="stakeholders@creditrust.com"):
    # Email alert (configure SMTP for your server)
    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = 'alerts@creditrust.com'
    msg['To'] = to_email
    
    try:
        with smtplib.SMTP('smtp.gmail.com', 587) as server:
            server.starttls()
            server.login('seid2015abdu@gmail.com', 'mit@0978308465')  # Replace with real credentials
            server.sendmail(msg['From'], msg['To'], msg.as_string())
    except Exception as e:
        print(f"Email alert failed: {e}")

def detect_emerging_issues(days=30, cluster_threshold=50, sentiment_threshold=0.8):
    # Get recent complaints
    chunks, metadata, embeddings, indices = get_recent_complaints(days)
    
    # Cluster complaints
    labels = cluster_complaints(embeddings)
    
    # Analyze sentiment
    sentiment_scores = analyze_sentiment(chunks)
    
    # Analyze clusters
    alerts = []
    for cluster_id in set(labels):
        if cluster_id == -1:  # Ignore noise points
            continue
        cluster_indices = [i for i, label in enumerate(labels) if label == cluster_id]
        if len(cluster_indices) > cluster_threshold:
            # Get cluster details
            cluster_chunks = [chunks[i] for i in cluster_indices]
            cluster_metadata = [metadata[i] for i in cluster_indices]
            cluster_sentiments = [sentiment_scores[i] for i in cluster_indices]
            avg_sentiment = np.mean(cluster_sentiments)
            
            # Trigger alert if significant
            if avg_sentiment > sentiment_threshold:
                products = set(m['product'] for m in cluster_metadata)
                alert_body = (
                    f"Emerging Issue Detected:\n"
                    f"Cluster Size: {len(cluster_indices)}\n"
                    f"Products Affected: {', '.join(products)}\n"
                    f"Average Sentiment Score: {avg_sentiment:.2f}\n"
                    f"Sample Complaints:\n"
                    f"- {cluster_chunks[0][:100]}...\n"
                    f"- {cluster_chunks[1][:100]}...\n"
                )
                send_alert(f"Alert: Emerging Complaint Trend", alert_body)
                alerts.append({
                    'cluster_id': cluster_id,
                    'size': len(cluster_indices),
                    'products': products,
                    'avg_sentiment': avg_sentiment,
                    'sample_complaints': cluster_chunks[:2]
                })
    
    # Save alerts for dashboard
    os.makedirs('../data', exist_ok=True)
    with open('../data/alerts.pkl', 'wb') as f:
        pickle.dump(alerts, f)
    
    return alerts

if __name__ == '__main__':
    alerts = detect_emerging_issues()
    print(f"Generated {len(alerts)} alerts")