"""
app.py — Flask web app for the PDF Summarizer
Usage: python app.py
Then open: http://localhost:5000
"""

import os
import uuid
import json
from flask import Flask, request, jsonify, render_template_string
from werkzeug.utils import secure_filename
from summarizer import summarize_pdf, summarize_text

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB upload limit
UPLOAD_FOLDER = "./uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXT = {"pdf"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ── HTML Template ─────────────────────────────────────────────────────────────
HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PDF Summarizer — Local LLM</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg: #0f0f11;
    --surface: #18181c;
    --surface2: #222228;
    --border: #2e2e38;
    --accent: #7c6af7;
    --accent-dim: #3d3570;
    --text: #e8e8f0;
    --muted: #888896;
    --success: #34d399;
    --danger: #f87171;
    --radius: 12px;
    --font: 'Inter', system-ui, sans-serif;
  }

  body {
    background: var(--bg);
    color: var(--text);
    font-family: var(--font);
    min-height: 100vh;
    padding: 2rem 1rem;
  }

  .wrap { max-width: 760px; margin: 0 auto; }

  /* ── Header ── */
  .header { display: flex; align-items: center; gap: 14px; margin-bottom: 2.5rem; }
  .logo {
    width: 46px; height: 46px;
    background: var(--accent-dim);
    border-radius: 12px;
    display: flex; align-items: center; justify-content: center;
  }
  .logo svg { width: 22px; height: 22px; }
  .header h1 { font-size: 22px; font-weight: 600; }
  .header p { font-size: 13px; color: var(--muted); margin-top: 3px; }
  .badge {
    margin-left: auto;
    background: var(--accent-dim);
    color: var(--accent);
    font-size: 11px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 99px;
    letter-spacing: 0.04em;
    white-space: nowrap;
  }

  /* ── Drop zone ── */
  .drop-zone {
    border: 1.5px dashed var(--border);
    border-radius: var(--radius);
    padding: 2.5rem 2rem;
    text-align: center;
    cursor: pointer;
    transition: border-color 0.2s, background 0.2s;
    background: var(--surface);
    margin-bottom: 1rem;
  }
  .drop-zone:hover, .drop-zone.drag-over {
    border-color: var(--accent);
    background: #1a1830;
  }
  .drop-icon {
    width: 52px; height: 52px;
    background: var(--surface2);
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    margin: 0 auto 1rem;
  }
  .drop-text { font-size: 15px; font-weight: 500; margin-bottom: 5px; }
  .drop-sub  { font-size: 13px; color: var(--muted); }

  /* ── File pill ── */
  .file-pill {
    display: none;
    background: var(--surface2);
    border: 0.5px solid var(--border);
    border-radius: 10px;
    padding: 10px 14px;
    margin-bottom: 1rem;
    align-items: center;
    gap: 12px;
  }
  .file-pill.show { display: flex; }
  .pdf-badge {
    background: #3d1818;
    color: var(--danger);
    font-size: 11px; font-weight: 700;
    padding: 4px 8px;
    border-radius: 6px;
    font-family: monospace;
    flex-shrink: 0;
  }
  .file-name { font-size: 14px; font-weight: 500; flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .file-size { font-size: 12px; color: var(--muted); flex-shrink: 0; }
  .rm-btn { background: none; border: none; color: var(--muted); cursor: pointer; font-size: 18px; padding: 2px 6px; border-radius: 4px; }
  .rm-btn:hover { color: var(--danger); }

  /* ── Style tabs ── */
  .label { font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.07em; color: var(--muted); margin-bottom: 8px; }
  .style-tabs { display: flex; gap: 6px; margin-bottom: 1.25rem; flex-wrap: wrap; }
  .tab-btn {
    padding: 7px 16px;
    border-radius: 99px;
    border: 0.5px solid var(--border);
    background: var(--surface);
    color: var(--muted);
    font-size: 13px;
    cursor: pointer;
    transition: all 0.15s;
    font-family: inherit;
  }
  .tab-btn:hover { background: var(--surface2); color: var(--text); }
  .tab-btn.active {
    background: var(--accent-dim);
    color: var(--accent);
    border-color: var(--accent-dim);
    font-weight: 500;
  }

  /* ── Submit button ── */
  .submit-btn {
    width: 100%;
    padding: 14px;
    background: var(--accent);
    color: #fff;
    border: none;
    border-radius: var(--radius);
    font-size: 15px; font-weight: 600;
    cursor: pointer;
    font-family: inherit;
    transition: opacity 0.15s;
    display: flex; align-items: center; justify-content: center; gap: 8px;
  }
  .submit-btn:disabled { opacity: 0.35; cursor: not-allowed; }
  .submit-btn:hover:not(:disabled) { opacity: 0.88; }

  /* ── Loading ── */
  .loading {
    display: none;
    margin-top: 1.5rem;
    background: var(--surface);
    border-radius: var(--radius);
    padding: 20px;
    text-align: center;
  }
  .loading.show { display: block; }
  .spinner {
    width: 28px; height: 28px;
    border: 2.5px solid var(--border);
    border-top-color: var(--accent);
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    margin: 0 auto 10px;
  }
  @keyframes spin { to { transform: rotate(360deg); } }
  .loading-msg { font-size: 13px; color: var(--muted); animation: fade 1.5s ease-in-out infinite; }
  @keyframes fade { 0%,100%{opacity:1} 50%{opacity:0.4} }

  /* ── Error ── */
  .error-box {
    display: none;
    margin-top: 1.25rem;
    background: #2a1515;
    border: 0.5px solid #5a2020;
    border-radius: 10px;
    padding: 14px 16px;
    font-size: 13px;
    color: var(--danger);
  }
  .error-box.show { display: block; }

  /* ── Result ── */
  .result-card {
    display: none;
    margin-top: 1.5rem;
    background: var(--surface);
    border: 0.5px solid var(--border);
    border-radius: var(--radius);
    overflow: hidden;
  }
  .result-card.show { display: block; }
  .result-header {
    padding: 13px 18px;
    border-bottom: 0.5px solid var(--border);
    display: flex; align-items: center; justify-content: space-between;
    background: var(--surface2);
  }
  .result-title { font-size: 14px; font-weight: 500; display: flex; align-items: center; gap: 8px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--success); }
  .meta-row { display: flex; gap: 14px; }
  .meta { font-size: 11px; color: var(--muted); }
  .copy-btn {
    font-size: 12px; color: var(--muted);
    background: var(--surface);
    border: 0.5px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    cursor: pointer; font-family: inherit;
    transition: background 0.15s;
  }
  .copy-btn:hover { background: var(--border); color: var(--text); }
  .result-body {
    padding: 20px 18px;
    font-size: 15px; line-height: 1.8;
    color: var(--text);
    white-space: pre-wrap;
  }

  #fileInput { display: none; }
</style>
</head>
<body>
<div class="wrap">

  <!-- Header -->
  <div class="header">
    <div class="logo">
      <svg viewBox="0 0 24 24" fill="none" stroke="#a89cf7" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
        <polyline points="14 2 14 8 20 8"/>
        <line x1="16" y1="13" x2="8" y2="13"/>
        <line x1="16" y1="17" x2="8" y2="17"/>
      </svg>
    </div>
    <div>
      <h1>PDF Summarizer</h1>
      <p>Powered by fine-tuned T5 — runs fully offline</p>
    </div>
    <span class="badge">LOCAL LLM</span>
  </div>

  <!-- Drop zone -->
  <div class="drop-zone" id="dropZone">
    <div class="drop-icon">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#888896" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="16 16 12 12 8 16"/>
        <line x1="12" y1="12" x2="12" y2="21"/>
        <path d="M20.39 18.39A5 5 0 0 0 18 9h-1.26A8 8 0 1 0 3 16.3"/>
      </svg>
    </div>
    <p class="drop-text">Drop your PDF here</p>
    <p class="drop-sub">or click to browse &mdash; max 16 MB</p>
  </div>

  <input type="file" id="fileInput" accept=".pdf,application/pdf">

  <!-- File pill -->
  <div class="file-pill" id="filePill">
    <span class="pdf-badge">PDF</span>
    <span class="file-name" id="fileName"></span>
    <span class="file-size" id="fileSize"></span>
    <button class="rm-btn" id="rmBtn">&#x2715;</button>
  </div>

  <!-- Style tabs -->
  <p class="label" style="margin-top:1.25rem;">Summary style</p>
  <div class="style-tabs">
    <button class="tab-btn active" data-style="concise">Concise</button>
    <button class="tab-btn" data-style="detailed">Detailed</button>
    <button class="tab-btn" data-style="bullet">Bullet points</button>
    <button class="tab-btn" data-style="executive">Executive brief</button>
  </div>

  <!-- Summarize -->
  <button class="submit-btn" id="submitBtn" disabled>
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
      <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>
    </svg>
    Summarize PDF
  </button>

  <!-- Loading -->
  <div class="loading" id="loading">
    <div class="spinner"></div>
    <p class="loading-msg" id="loadMsg">Loading model...</p>
  </div>

  <!-- Error -->
  <div class="error-box" id="errorBox"></div>

  <!-- Result -->
  <div class="result-card" id="resultCard">
    <div class="result-header">
      <span class="result-title"><span class="dot"></span> Summary ready</span>
      <div style="display:flex;align-items:center;gap:10px;">
        <div class="meta-row" id="metaRow"></div>
        <button class="copy-btn" id="copyBtn">Copy</button>
      </div>
    </div>
    <div class="result-body" id="resultBody"></div>
  </div>

</div>

<script>
const dropZone  = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const filePill  = document.getElementById('filePill');
const fileName  = document.getElementById('fileName');
const fileSize  = document.getElementById('fileSize');
const rmBtn     = document.getElementById('rmBtn');
const submitBtn = document.getElementById('submitBtn');
const loading   = document.getElementById('loading');
const loadMsg   = document.getElementById('loadMsg');
const errorBox  = document.getElementById('errorBox');
const resultCard= document.getElementById('resultCard');
const resultBody= document.getElementById('resultBody');
const copyBtn   = document.getElementById('copyBtn');
const metaRow   = document.getElementById('metaRow');

let selectedFile = null;
let selectedStyle = 'concise';

const loadMsgs = [
  'Loading model weights...',
  'Extracting PDF text...',
  'Running T5 inference...',
  'Generating summary...',
  'Almost done...'
];

// Style tabs
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedStyle = btn.dataset.style;
  });
});

// Drop zone
dropZone.addEventListener('click', () => fileInput.click());
dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', e => { e.preventDefault(); dropZone.classList.remove('drag-over'); const f = e.dataTransfer.files[0]; if (f) setFile(f); });
fileInput.addEventListener('change', () => { if (fileInput.files[0]) setFile(fileInput.files[0]); });
rmBtn.addEventListener('click', clearFile);

function setFile(f) {
  if (!f.name.endsWith('.pdf') && f.type !== 'application/pdf') { showErr('Please upload a PDF file.'); return; }
  if (f.size > 16 * 1024 * 1024) { showErr('File too large. Max 16 MB.'); return; }
  selectedFile = f;
  fileName.textContent = f.name;
  fileSize.textContent = (f.size / 1024).toFixed(0) + ' KB';
  filePill.classList.add('show');
  submitBtn.disabled = false;
  hideErr();
  resultCard.classList.remove('show');
}

function clearFile() {
  selectedFile = null;
  filePill.classList.remove('show');
  submitBtn.disabled = true;
  fileInput.value = '';
  resultCard.classList.remove('show');
  hideErr();
}

// Submit
submitBtn.addEventListener('click', async () => {
  if (!selectedFile) return;

  submitBtn.disabled = true;
  loading.classList.add('show');
  resultCard.classList.remove('show');
  hideErr();

  let mi = 0;
  loadMsg.textContent = loadMsgs[0];
  const iv = setInterval(() => { mi = (mi + 1) % loadMsgs.length; loadMsg.textContent = loadMsgs[mi]; }, 2500);

  try {
    const fd = new FormData();
    fd.append('file', selectedFile);
    fd.append('style', selectedStyle);

    const res = await fetch('/summarize', { method: 'POST', body: fd });
    const data = await res.json();

    if (data.error) throw new Error(data.error);

    resultBody.textContent = data.summary;
    metaRow.innerHTML = `
      <span class="meta">${data.page_count ?? '?'} pages</span>
      <span class="meta">${data.word_count?.toLocaleString() ?? '?'} words in</span>
      <span class="meta">${data.summary_words ?? '?'} words out</span>
    `;
    resultCard.classList.add('show');

  } catch (e) {
    showErr('Error: ' + e.message);
  } finally {
    clearInterval(iv);
    loading.classList.remove('show');
    submitBtn.disabled = false;
  }
});

copyBtn.addEventListener('click', () => {
  navigator.clipboard.writeText(resultBody.textContent).then(() => {
    copyBtn.textContent = 'Copied!';
    setTimeout(() => copyBtn.textContent = 'Copy', 1800);
  });
});

function showErr(msg) { errorBox.textContent = msg; errorBox.classList.add('show'); }
function hideErr()    { errorBox.classList.remove('show'); }
</script>
</body>
</html>"""


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/summarize", methods=["POST"])
def summarize_route():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded."}), 400

    file  = request.files["file"]
    style = request.form.get("style", "concise")

    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Only PDF files are supported."}), 400

    # Save temporarily
    safe_name = secure_filename(file.filename)
    tmp_path  = os.path.join(UPLOAD_FOLDER, f"{uuid.uuid4().hex}_{safe_name}")

    try:
        file.save(tmp_path)
        result = summarize_pdf(tmp_path, style=style)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.route("/health")
def health():
    return jsonify({"status": "ok", "device": "cuda" if __import__("torch").cuda.is_available() else "cpu"})


if __name__ == "__main__":
    print("\n PDF Summarizer — Flask App")
    print(" Open: http://localhost:5000\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
