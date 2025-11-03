import logging
import traceback
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import language_tool_python
import spacy
from docx import Document
import pdfplumber
import tempfile
import pandas as pd
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
import os
from threading import Lock
import magic
import mimetypes
from PyPDF2 import PdfReader, PdfWriter


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.FileHandler('compliance_agent.log'), logging.StreamHandler()]
)

# FastAPI app
app = FastAPI(title="English Compliance Agent", description="AI-powered writing compliance checker.")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Allowed file configurations
ALLOWED_EXTENSIONS = {'.docx', '.pdf'}
ALLOWED_MIME_TYPES = {
    'application/pdf',
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
}
MAX_FILE_SIZE_MB = 10

# Singleton pattern for LanguageTool
_tool_instance = None
_tool_lock = Lock()

def get_tool():
    global _tool_instance
    with _tool_lock:
        if _tool_instance is None:
            logging.info(f"Initializing LanguageTool from cache: {os.environ.get('LTP_DATA_DIR')}")
            _tool_instance = language_tool_python.LanguageTool('en-US')
        else:
            logging.info("Reusing cached LanguageTool instance.")
    return _tool_instance

# Singleton for spaCy model
_spacy_instance = None
_spacy_lock = Lock()

def get_spacy_model():
    global _spacy_instance
    with _spacy_lock:
        if _spacy_instance is None:
            logging.info("Loading singleton spaCy model...")
            _spacy_instance = spacy.load("en_core_web_sm")
        else:
            logging.info("Reusing cached spaCy model.")
    return _spacy_instance

def validate_file(file: UploadFile):
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file type. Only .pdf and .docx allowed.")

    mime_type = magic.from_buffer(file.file.read(2048), mime=True)
    file.file.seek(0)
    if mime_type not in ALLOWED_MIME_TYPES:
        raise ValueError(f"Invalid MIME type: {mime_type}")

    file.file.seek(0, os.SEEK_END)
    size_mb = file.file.tell() / (1024 * 1024)
    file.file.seek(0)
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(f"File too large ({size_mb:.2f} MB). Max allowed is {MAX_FILE_SIZE_MB} MB.")

    safe_name = os.path.basename(file.filename).replace('..', '_')
    file.filename = safe_name
    logging.info(f"Validated file upload: {file.filename} ({mime_type}, {size_mb:.2f} MB)")
    return True

class EnglishComplianceAgent:
    def __init__(self):
        self.tool = get_tool()
        self.nlp = get_spacy_model()

    def parse_document(self, file: UploadFile):
        suffix = os.path.splitext(file.filename)[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file.file.read())
            tmp_path = tmp.name

        logging.info(f"Parsing file: {file.filename} ({suffix})")

        if suffix == ".docx":
            doc = Document(tmp_path)
            return " ".join([p.text for p in doc.paragraphs])
        elif suffix == ".pdf":
            text = ""
            with pdfplumber.open(tmp_path) as pdf:
                for page in pdf.pages:
                    text += page.extract_text() + "\n"
            return text
        else:
            raise ValueError("Unsupported file format. Only .docx and .pdf supported.")

    def check_grammar(self, text):
        matches = self.tool.check(text)
        logging.info(f"Grammar check found {len(matches)} issues.")
        return [
            {"message": m.message, "error": m.context, "suggestions": m.replacements}
            for m in matches
        ]

    def check_structure(self, text):
        doc = self.nlp(text)
        long_sentences = [sent.text for sent in doc.sents if len(sent) > 25]
        logging.info(f"Detected {len(long_sentences)} long sentences.")
        return long_sentences

    def evaluate_clarity(self, text):
        doc = self.nlp(text)
        passives = [sent.text for sent in doc.sents if any(tok.dep_ == "auxpass" for tok in sent)]
        logging.info(f"Detected {len(passives)} passive voice sentences.")
        return passives

    def generate_report(self, grammar_issues, structure_issues, clarity_issues):
        compliance = "PASS" if not grammar_issues and not clarity_issues and not structure_issues else "FAIL"
        logging.info(f"Compliance result: {compliance}")
        return {
            "Grammar Issues": grammar_issues,
            "Sentence Structure Issues": structure_issues,
            "Clarity Issues": clarity_issues,
            "Compliance": compliance
        }

def save_report_pdf(report, output_path="report.pdf"):
    c = canvas.Canvas(output_path, pagesize=letter)
    width, height = letter
    y = height - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, "English Compliance Report")
    y -= 40
    c.setFont("Helvetica", 12)
    for key, value in report.items():
        if isinstance(value, list):
            c.drawString(50, y, f"{key}:")
            y -= 20
            for item in value[:5]:
                c.drawString(70, y, f"- {str(item)[:100]}")
                y -= 15
                if y < 100:
                    c.showPage()
                    y = height - 50
        else:
            c.drawString(50, y, f"{key}: {value}")
            y -= 25
    c.save()
    logging.info(f"PDF report saved to {output_path}")
    return output_path

def save_report_csv(report, output_path="report.csv"):
    rows = []
    for category, items in report.items():
        if isinstance(items, list):
            for item in items:
                rows.append({"Category": category, "Detail": str(item)})
        else:
            rows.append({"Category": category, "Detail": items})
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logging.info(f"CSV report saved to {output_path}")
    return output_path

@app.post("/analyze")
def analyze_document(file: UploadFile = File(...)):
    try:
        validate_file(file)
        logging.info(f"Received analyze request for file: {file.filename}")
        agent = EnglishComplianceAgent()
        text = agent.parse_document(file)
        grammar_issues = agent.check_grammar(text)
        structure_issues = agent.check_structure(text)
        clarity_issues = agent.evaluate_clarity(text)
        report = agent.generate_report(grammar_issues, structure_issues, clarity_issues)
        return JSONResponse(content=report)
    except Exception as e:
        logging.error(f"Error during analysis: {str(e)}\n{traceback.format_exc()}")
        return JSONResponse(status_code=400, content={"error": str(e)})

@app.post("/export/pdf")
def export_pdf(file: UploadFile = File(...)):
    try:
        validate_file(file)
        logging.info(f"Exporting report to PDF for file: {file.filename}")
        agent = EnglishComplianceAgent()
        text = agent.parse_document(file)
        report = agent.generate_report(
            agent.check_grammar(text), agent.check_structure(text), agent.evaluate_clarity(text)
        )
        pdf_path = save_report_pdf(report)
        return FileResponse(pdf_path, media_type="application/pdf", filename="compliance_report.pdf")
    except Exception as e:
        logging.error(f"PDF export error: {str(e)}\n{traceback.format_exc()}")
        return JSONResponse(status_code=400, content={"error": str(e)})

@app.post("/export/csv")
def export_csv(file: UploadFile = File(...)):
    try:
        validate_file(file)
        logging.info(f"Exporting report to CSV for file: {file.filename}")
        agent = EnglishComplianceAgent()
        text = agent.parse_document(file)
        report = agent.generate_report(
            agent.check_grammar(text), agent.check_structure(text), agent.evaluate_clarity(text)
        )
        csv_path = save_report_csv(report)
        return FileResponse(csv_path, media_type="text/csv", filename="compliance_report.csv")
    except Exception as e:
        logging.error(f"CSV export error: {str(e)}\n{traceback.format_exc()}")
        return JSONResponse(status_code=400, content={"error": str(e)})
    
def correct_text(text: str) -> str:
    """
    Use LanguageTool to automatically correct grammar/spelling and optionally
    adjust according to the given guidelines.
    """
    # Initialize LanguageTool (can use 'en-US', 'en-GB', etc.)
    tool = get_tool()

    # Run grammar and style checks
    matches = tool.check(text)

    # Apply automatic corrections
    corrected_text = language_tool_python.utils.correct(text, matches) 

    return corrected_text

@app.post("/modify-document/")
async def modify_document(file: UploadFile, guidelines: str = Form(...)):
    filename = file.filename
    ext = filename.split('.')[-1].lower()
    tmp_dir = tempfile.mkdtemp()
    modified_path = os.path.join(tmp_dir, f"modified_{filename}")

    # --- Text files ---
    if ext in ["txt", "csv", "md"]:
        content = await file.read()
        text = content.decode("utf-8", errors="ignore")
        corrected_text = correct_text(text)
        modified_text = f"--- Modified According to Guidelines ---\n{guidelines}\n\n{corrected_text}"
        with open(modified_path, "w", encoding="utf-8") as f:
            f.write(modified_text)

    # --- DOCX files ---
    elif ext == "docx":
        content = await file.read()
        temp_doc_path = os.path.join(tmp_dir, f"original_{filename}")
        with open(temp_doc_path, "wb") as f:
            f.write(content)

        doc = Document(temp_doc_path)
        for para in doc.paragraphs:
            para.text = correct_text(para.text)

        # Prepend guidelines in first paragraph
        doc.add_paragraph(f"--- Modified According to Guidelines ---\n{guidelines}")
        doc.save(modified_path)

    # --- PDF files ---
    elif ext == "pdf":
        content = await file.read()
        temp_pdf_path = os.path.join(tmp_dir, f"original_{filename}")
        with open(temp_pdf_path, "wb") as f:
            f.write(content)

        # Extract text from PDF
        reader = PdfReader(temp_pdf_path)
        all_text = ""
        for page in reader.pages:
            page_text = page.extract_text() or ""
            corrected_page_text = correct_text(page_text)
            all_text += corrected_page_text + "\n\n"

        # Generate a new PDF with reportlab
        pdf_out_path = modified_path
        c = canvas.Canvas(pdf_out_path, pagesize=letter)
        width, height = letter
        y = height - 40

        # Write guidelines at top
        c.setFont("Helvetica-Bold", 12)
        for line in f"--- Modified According to Guidelines ---\n{guidelines}".splitlines():
            c.drawString(40, y, line)
            y -= 15

        c.setFont("Helvetica", 11)
        for line in all_text.splitlines():
            if y < 40:  # new page
                c.showPage()
                y = height - 40
                c.setFont("Helvetica", 11)
            c.drawString(40, y, line)
            y -= 14

        c.save()

    else:
        # Other files: return as-is
        content = await file.read()
        with open(modified_path, "wb") as f:
            f.write(content)

    mime_type, _ = mimetypes.guess_type(modified_path)
    if mime_type is None:
        mime_type = "application/octet-stream"

    return FileResponse(
        modified_path,
        media_type=mime_type,
        filename=f"modified_{filename}"
    )

    
@app.get("/")
def serve_frontend():
    html_content = """
<!DOCTYPE html>
<html lang='en'>
<head>
    <meta charset='UTF-8'>
    <meta name='viewport' content='width=device-width, initial-scale=1.0'>
    <title>English Compliance Agent</title>
    <style>
        body { font-family: Arial; margin: 40px; }
        h2 { color: #2c3e50; }
        .upload-box { border: 2px dashed #3498db; padding: 20px; border-radius: 10px; text-align: center; }
        button { background-color: #3498db; color: white; padding: 10px 20px; border: none; border-radius: 5px; cursor: pointer; }
        button:hover { background-color: #2980b9; }
        .result { margin-top: 20px; }
        textarea { width: 80%; height: 80px; margin-top: 10px; border-radius: 5px; border: 1px solid #ccc; padding: 5px; }
    </style>
</head>
<body>
    <h2>📋 English Compliance Agent</h2>
    <div class='upload-box'>
        <p>Upload a .docx or .pdf file to analyze</p>
        <input type='file' id='fileInput' accept='.docx,.pdf'>
        <br><br>
        <button onclick='analyzeFile()'>Analyze Document</button>
        <br><br>
        <label for='guidelines'><b>Guidelines for Modification:</b></label><br>
        <textarea id='guidelines' placeholder='e.g., Use formal tone, correct grammar, remove redundancy...'></textarea>
    </div>
    <div id='result' class='result'></div>

    <script>
    async function analyzeFile() {
        const fileInput = document.getElementById('fileInput');
        const file = fileInput.files[0];
        if (!file) { alert('Please upload a file'); return; }

        const formData = new FormData();
        formData.append('file', file);

        document.getElementById('result').innerHTML = 'Analyzing...';
        const response = await fetch('/analyze', { method: 'POST', body: formData });
        const data = await response.json();

        // Show analysis results
        let html = `<h3>Compliance Result: ${data.Compliance}</h3>`;
        html += `<pre>${JSON.stringify(data, null, 2)}</pre>`;

        // Buttons for PDF/CSV export
        html += `<button onclick="exportReport('pdf')">Download PDF</button>`;
        html += `<button onclick="exportReport('csv')">Download CSV</button>`;

        // ✅ New: Button to download corrected/modified document
        html += `<br><br><button onclick="downloadCorrected()">Download Corrected Document</button>`;

        document.getElementById('result').innerHTML = html;
    }

    async function downloadCorrected() {
        const fileInput = document.getElementById('fileInput');
        const file = fileInput.files[0];
        const guidelines = document.getElementById('guidelines').value;
        if (!file) { alert('Please upload a file'); return; }
        if (!guidelines.trim()) { alert('Please enter modification guidelines'); return; }

        const formData = new FormData();
        formData.append('file', file);
        formData.append('guidelines', guidelines);

        const response = await fetch('/modify-document/', { method: 'POST', body: formData });
        const blob = await response.blob();

        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = `modified_${file.name}`;
        link.click();
    }

    async function exportReport(type) {
        const fileInput = document.getElementById('fileInput');
        const file = fileInput.files[0];
        const formData = new FormData();
        formData.append('file', file);
        const endpoint = type === 'pdf' ? '/export/pdf' : '/export/csv';
        const res = await fetch(endpoint, { method: 'POST', body: formData });
        const blob = await res.blob();
        const link = document.createElement('a');
        link.href = URL.createObjectURL(blob);
        link.download = `compliance_report.${type}`;
        link.click();
    }
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)
