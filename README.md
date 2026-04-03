# PDF Summarizer — Local T5 LLM + Flask

A fully offline PDF summarizer using a fine-tuned T5 model. No API keys, no internet required after setup.

---

## Project Structure

```
pdf_summarizer/
├── train.py          # Fine-tune T5 on CNN/DailyMail dataset
├── summarizer.py     # Model inference wrapper
├── app.py            # Flask web app
├── requirements.txt  # Python dependencies
├── model/            # Created after training (saved model weights)
└── uploads/          # Temp folder for PDF uploads (auto-created)
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

> Requires Python 3.10+. On Apple Silicon (M1/M2), PyTorch uses MPS automatically.

---

### 2. Fine-tune the model (one-time)

```bash
python train.py
```

This will:
- Download `t5-small` base model (~240 MB)
- Download CNN/DailyMail dataset (~1 GB)
- Fine-tune for 3 epochs on 5,000 samples
- Save the trained model to `./model/`

**Time estimates:**
| Hardware | Time |
|---|---|
| CPU only | ~45–90 minutes |
| GPU (RTX 3080) | ~5–10 minutes |
| Apple M1/M2 | ~20–30 minutes |

> You can skip training and go straight to step 3 — the app will use the base `t5-small` model as a fallback. Quality will be slightly lower but it still works.

---

### 3. Run the Flask app

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

---

## Usage

1. Upload a PDF (drag & drop or click to browse)
2. Choose summary style:
   - **Concise** — 3–5 sentence overview
   - **Detailed** — thorough multi-paragraph summary
   - **Bullet points** — structured bullet list
   - **Executive brief** — purpose + key takeaways + action
3. Click **Summarize PDF** and wait a few seconds
4. Copy or read the summary

---

## Improving Quality

Edit `train.py` to increase training data:

```python
TRAIN_SUBSET = 20000    # more data = better quality
EPOCHS       = 5        # more epochs = better convergence
```

Or switch to a larger model:

```python
MODEL_NAME = "t5-base"   # ~580 MB, significantly better
MODEL_NAME = "t5-large"  # ~1.5 GB, best quality (needs 8GB+ RAM)
```

---

## API Endpoint

The Flask app also exposes a JSON API:

```
POST /summarize
Content-Type: multipart/form-data

Fields:
  file   — PDF file
  style  — concise | detailed | bullet | executive

Response:
{
  "summary": "...",
  "word_count": 1200,
  "summary_words": 85,
  "page_count": 8,
  "chunks_processed": 3,
  "style": "concise"
}
```

Health check: `GET /health`

---

## Notes

- The model runs entirely locally — no data is sent anywhere
- Large PDFs are automatically chunked and summarized in passes
- Scanned/image-based PDFs are not supported (no OCR)
