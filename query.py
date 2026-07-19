import faiss
import pickle
from config import *
from utils.chunker import chunk_text
from utils.embedding import create_embeddings
from llm import generate_answer
index=faiss.read_index(FAISS_PATH)

with open(CHUNKS_PATH,"rb") as f:
    chunks=pickle.load(f)
    
query=input("Ask:\n")

# query_chunks=chunk_text(query)

query_embedding=create_embeddings([query])


distnaces,indices=index.search(
    query_embedding,TOP_K
)

results=[]

for ind in indices[0]:
    results.append(chunks[ind])
    

    
answer=generate_answer(query,results)



