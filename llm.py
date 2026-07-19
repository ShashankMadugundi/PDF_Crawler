import faiss
import pickle
from config import *
from utils.chunker import chunk_text
from utils.embedding import create_embeddings
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    
tokenizer=AutoTokenizer.from_pretrained(
    LLM_NAME
)

model=AutoModelForSeq2SeqLM.from_pretrained(LLM_NAME,troch_dtype="auto")

def generate_answer(question,context):
    prompt=f"""
    You are a helpful assistant.

    Answer ONLY using the context below.

    If the answer is not present,
    say "I don't know."
    
    Context:{context}
    
    Question:{question}
    """
    
    messages=[
        {
            "role":"user",
            "content":prompt
        }
    ]
    
    text=tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_promt=True
    )
    
    inputs = tokenizer(
        text,
        return_tensors="pt"
    )
    
    outputs=model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P
    )
    
    answer=tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )
    answer = answer[len(text):].strip()

    return answer
    




