def chunk_text(text,chunk_size,overlap):
    chunks=[]
    start=0
    while start<len(text):
        end=start+chunk_size
        chunk=text[start:end]
        chunks.append(chunk)
        start+=chunk_size-overlap
    return chunks

# text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# chunks = chunk_text(
#     text,
#     chunk_size=10,
#     overlap=2
# )

# print(chunks)