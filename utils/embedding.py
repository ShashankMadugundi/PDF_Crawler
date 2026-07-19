from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

model=SentenceTransformer(
    EMBEDDING_MODEL
)

def create_embeddings(chunks):
    embeddings=model.encode(
        chunks,
        show_progress_bar=True,
    )
    embeddings=embeddings.astype("float32")
    return embeddings
# chunks = [
#     "Transformers use attention.",
#     "CNNs detect edges.",
#     "Gradient descent minimizes loss."
# ]

# embeddings = create_embeddings(chunks)

# print(embeddings.shape)