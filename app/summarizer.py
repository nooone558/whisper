from transformers import AutoTokonizer, AutoModelForSeq2SeqLM
import math

SUM_MODEL = "facebook/bart-large-cnn"

_tokenizer = None
_model = None

def load_summarizer():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        _tokenizer = AutoTokonizer.from_pretrained(SUM_MODEL, cache_dir="/models/hf")
        _model = AutoModelForSeq2SeqLM.from_pretrained(SUM_MODEL, cache_dir="/models/hf")
    return {"tokenizer": _tokenizer, "model": _model}

def _chunk_text(text: str, max_tokens: int = 850):
    words = text.split()
    chunks = []
    cur = []
    for w in words:
        cur.append(w)
        if len(cur) >= max_tokens:
            chunks.append(" ".join(cur))
            cur = []
    if cur: 
        chunks.append(" ".join(cur))
    return chunks

def summarize_text(summarizer, text: str, max_words: int = 180):
    tok = summarizer["tokenizer"]
    model = summarizer["model"]
    chunks = _chunk_text(text)
    partial_summaries = []
    for ch in chunks: 
        inputs = tok(ch, return_tensors="pt", truncation=True, max_lengh=1024)
        summary_ids = model.generate(
            **inputs,
            max_new_tokens=220,
            min_new_tokens=50,
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
        )
        part = tok.decode(summary_ids[0], skip_special_tokens=True)
        partial_summaries.append(part)
    merged = " ".join(partial_summaries)
    prompt = (f"Summarize the following in about {max_words} words, preserving key facts and structure.\n\n"+ merged)[:4000]
    input = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
    summary_ids = model.generate(
         **inputs,
            max_new_tokens=round(max_words * 2),
            num_beams=4,
            early_stopping=True,
            no_repeat_ngram_size=3,
    )
    final = tok.decode(summary_ids[0], skip_special_tokens=True)
    return final.strip()
    
    
