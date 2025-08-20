from sentence_transformers import SentenceTransformer
import faiss
import pickle
from transformers import pipeline

# Load vector store
index = faiss.read_index('../data/vector_store/faiss_index.index')
with open('../data/vector_store/metadata.pkl', 'rb') as f:
    metadata = pickle.load(f)
with open('../data/vector_store/chunks.pkl', 'rb') as f:
    chunks = pickle.load(f)

model = SentenceTransformer('all-MiniLM-L6-v2')
generator = pipeline('text-generation', model='gpt2')

def retrieve(query, k=5):
    query_emb = model.encode([query])
    _, indices = index.search(query_emb, k)
    retrieved = [(chunks[i], metadata[i]) for i in indices[0]]
    return retrieved

def generate_answer(query, retrieved):
    context = '\n'.join([chunk for chunk, meta in retrieved])
    prompt = f"""You are a financial analyst assistant for CrediTrust. Your task is to answer questions about customer complaints. Use the following retrieved complaint excerpts to formulate your answer. If the context doesn't contain the answer, state that you don't have enough information.
Context: {context}
Question: {query}
Answer:"""
    response = generator(prompt, max_length=200, num_return_sequences=1)[0]['generated_text']
    return response.split('Answer:')[-1].strip(), retrieved

# Evaluation
questions = [
    "Why are people unhappy with BNPL?",
    "What are common issues with credit cards?",
    "Compare complaints in savings vs transfers.",
    "Are there fraud trends in personal loans?",
    "Why do users complain about money transfers?",
    "Emerging issues in BNPL 2024?",
    "Top complaints for all products.",
    "Is customer service bad in savings?",
    "BNPL vs Personal Loans differences.",
    "Any positive feedback?"
]

for q in questions:
    answer, sources = generate_answer(q, retrieve(q))
    print(f"Q: {q}\nA: {answer}\nSources: {sources[:2]}\n")