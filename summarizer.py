"""
summarizer.py — Model inference wrapper
Loads fine-tuned T5 and exposes summarize_text() + summarize_pdf()
"""

import os
import re
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import pdfplumber

MODEL_DIR  = "./model"
FALLBACK   = "t5-small"          # use base model if fine-tuned not found
MAX_INPUT  = 512
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"


def _load_model():
    source = MODEL_DIR if os.path.exists(MODEL_DIR) else FALLBACK
    if source == FALLBACK:
        print(f"[summarizer] Fine-tuned model not found at '{MODEL_DIR}'. "
              f"Using base {FALLBACK}. Run train.py to fine-tune.")
    else:
        print(f"[summarizer] Loading fine-tuned model from '{MODEL_DIR}' on {DEVICE}")

    tokenizer = T5Tokenizer.from_pretrained(source)
    model     = T5ForConditionalGeneration.from_pretrained(source)
    model.to(DEVICE)
    model.eval()
    return tokenizer, model


# Load once at import time
tokenizer, model = _load_model()


# ── Style configs ─────────────────────────────────────────────────────────────
STYLE_CONFIG = {
    "concise": {
        "min_length": 40,
        "max_length": 100,
        "num_beams":  4,
        "length_penalty": 1.0,
    },
    "detailed": {
        "min_length": 100,
        "max_length": 250,
        "num_beams":  6,
        "length_penalty": 2.0,
    },
    "bullet": {
        "min_length": 80,
        "max_length": 200,
        "num_beams":  4,
        "length_penalty": 1.5,
    },
    "executive": {
        "min_length": 60,
        "max_length": 150,
        "num_beams":  4,
        "length_penalty": 1.2,
    },
}


def _chunk_text(text: str, max_tokens: int = MAX_INPUT) -> list[str]:
    """Split long text into chunks that fit within token limit."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    chunks, current, current_len = [], [], 0

    for sent in sentences:
        tokens = len(tokenizer.encode(sent, add_special_tokens=False))
        if current_len + tokens > max_tokens and current:
            chunks.append(" ".join(current))
            current, current_len = [], 0
        current.append(sent)
        current_len += tokens

    if current:
        chunks.append(" ".join(current))

    return chunks


def summarize_text(text: str, style: str = "concise") -> dict:
    """
    Summarize plain text using the fine-tuned T5 model.
    Returns dict with keys: summary, word_count, chunks_processed
    """
    cfg = STYLE_CONFIG.get(style, STYLE_CONFIG["concise"])
    text = re.sub(r'\s+', ' ', text).strip()

    if len(text) < 50:
        return {"error": "Text too short to summarize.", "summary": ""}

    chunks = _chunk_text(text)
    partial_summaries = []

    for chunk in chunks:
        input_text = "summarize: " + chunk
        inputs = tokenizer(
            input_text,
            return_tensors="pt",
            max_length=MAX_INPUT,
            truncation=True,
            padding=False,
        ).to(DEVICE)

        with torch.no_grad():
            output_ids = model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                min_length=cfg["min_length"],
                max_length=cfg["max_length"],
                num_beams=cfg["num_beams"],
                length_penalty=cfg["length_penalty"],
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        partial_summaries.append(summary)

    # If multiple chunks, do a second-pass summarization on the merged partial summaries
    if len(partial_summaries) > 1:
        merged = " ".join(partial_summaries)
        final_input = "summarize: " + merged
        inputs = tokenizer(
            final_input,
            return_tensors="pt",
            max_length=MAX_INPUT,
            truncation=True,
        ).to(DEVICE)

        with torch.no_grad():
            output_ids = model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                min_length=cfg["min_length"],
                max_length=cfg["max_length"],
                num_beams=cfg["num_beams"],
                length_penalty=cfg["length_penalty"],
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        final_summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    else:
        final_summary = partial_summaries[0]

    # Post-process: format bullet points if requested
    if style == "bullet":
        sentences = re.split(r'(?<=[.!?])\s+', final_summary.strip())
        final_summary = "\n".join(f"• {s.strip()}" for s in sentences if s.strip())

    return {
        "summary":          final_summary,
        "word_count":       len(text.split()),
        "summary_words":    len(final_summary.split()),
        "chunks_processed": len(chunks),
        "style":            style,
    }


def summarize_pdf(file_path: str, style: str = "concise") -> dict:
    """
    Extract text from a PDF file and summarize it.
    Returns dict with summary info + page count.
    """
    if not os.path.exists(file_path):
        return {"error": f"File not found: {file_path}"}

    try:
        full_text = ""
        page_count = 0

        with pdfplumber.open(file_path) as pdf:
            page_count = len(pdf.pages)
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    full_text += text + " "

        full_text = full_text.strip()

        if not full_text:
            return {"error": "Could not extract text from PDF. The file may be scanned/image-based."}

        result = summarize_text(full_text, style=style)
        result["page_count"] = page_count
        return result

    except Exception as e:
        return {"error": f"Failed to process PDF: {str(e)}"}
