import pickle
import faiss
from config import CHUNK_OVERLAP,CHUNKS_PATH,CHUNK_SIZE,FAISS_PATH
from utils.chunker import chunk_text
from utils.embedding import create_embeddings
from utils.loader import load_pdf

text=load_pdf()

chunks=chunk_text(text,CHUNK_SIZE,CHUNK_OVERLAP)

embeddings=create_embeddings(chunks)

dimension=embeddings.shape[1]

index=faiss.IndexFlatL2(dimension) #creates an empty vector database.Flat → Store all vectors exactly (no compression). L2 → Use Euclidean distance to measure similarity.

index.add(embeddings)

faiss.write_index(index,FAISS_PATH) #This writes the vector database to disk.

with open(CHUNKS_PATH,"wb") as f: 
    pickle.dump(chunks,f)
    

print("Index created successfully!!!")

