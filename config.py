PDF_PATH="documents/book.pdf"

CHUNK_SIZE=500 #each chunk contains about 500 characters (or tokens/words, depending on your chunking strategy).
CHUNK_OVERLAP=100

EMBEDDING_MODEL="sentence-transformers/all-MiniLM-L6-v2"

LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

FAISS_PATH="index/faiss.index"
CHUNKS_PATH="index/chunks.pkl"

TOP_K=3

MAX_NEW_TOKENS=300
TEMPERATURE=0.7
TOP_P=0.9
