import os
import re
import base64
from io import BytesIO
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
import docx
from PIL import Image
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
DOCS_FOLDER = "./my_docs"

TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"

client = Groq(api_key=GROQ_API_KEY)
knowledge_chunks: list[dict] = []


def image_to_data_url(image_path: Path) -> str:
    img = Image.open(image_path).convert("RGB")
    img.thumbnail((1024, 1024))
    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=80)
    b64_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


def extract_text_from_file(file_path: Path) -> str:
    ext = file_path.suffix.lower()
    text = ""
    try:
        if ext == ".pdf":
            reader = PdfReader(str(file_path))
            for page in reader.pages:
                text += (page.extract_text() or "") + "\n"
        elif ext == ".docx":
            doc = docx.Document(str(file_path))
            for para in doc.paragraphs:
                if para.text.strip():
                    text += para.text + "\n"
            for table in doc.tables:
                for row in table.rows:
                    text += " | ".join(cell.text.strip() for cell in row.cells) + "\n"
        elif ext in [".png", ".jpg", ".jpeg", ".webp"] and GROQ_API_KEY:
            data_url = image_to_data_url(file_path)
            ocr_res = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract key visible text, certificate titles, dates, names, and details concisely. Plain text only."},
                        {"type": "image_url", "image_url": {"url": data_url}}
                    ]
                }],
                max_tokens=600,
                temperature=0.1,
            )
            text = (ocr_res.choices[0].message.content or "").strip()
        elif ext in [".txt", ".md"]:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"[Error reading {file_path.name}]: {e}")
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> list[str]:
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += max(1, chunk_size - overlap)
    return chunks


def load_documents():
    global knowledge_chunks
    Path(DOCS_FOLDER).mkdir(parents=True, exist_ok=True)
    supported_exts = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".webp", ".txt", ".md"}
    files = [
        f for f in Path(DOCS_FOLDER).rglob("*")
        if f.is_file() and not f.name.startswith("~$") and f.suffix.lower() in supported_exts
    ]

    loaded = []
    for f in files:
        content = extract_text_from_file(f)
        for idx, ch in enumerate(chunk_text(content)):
            loaded.append({"source": f.name, "chunk": ch, "idx": idx})
    knowledge_chunks = loaded
    print(f"[Loaded {len(knowledge_chunks)} chunks from {len(files)} files]")


def select_relevant_chunks(question: str, top_k: int = 8) -> list[dict]:
    if not knowledge_chunks:
        return []
    terms = [t.lower() for t in re.findall(r"[\w\u1000-\u109F]+", question) if len(t) > 1]
    if not terms:
        return knowledge_chunks[:top_k]

    scored = []
    for item in knowledge_chunks:
        low = item["chunk"].lower()
        score = sum(low.count(t) for t in terms)
        scored.append((score, item))

    scored.sort(key=lambda x: x[0], reverse=True)
    best = [item for score, item in scored[:top_k] if score > 0]
    return best if best else knowledge_chunks[:top_k]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_documents()
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    question: str


@app.get("/")
def health_check():
    return {"status": "Portfolio RAG API is running", "chunks": len(knowledge_chunks)}


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    q = req.question.strip()
    if not q or not knowledge_chunks:
        return {"answer": "ရှာမတွေ့ပါ"}

    selected = select_relevant_chunks(q, top_k=8)
    context_block = "\n\n---\n\n".join(
        f"[Source: {item['source']}]\n{item['chunk']}"
        for item in selected
    )

    prompt = f"""You are Saw Kyaw Moe Min's personal portfolio assistant.
Answer the visitor's question ONLY using the provided CONTEXT below.
The user may ask in Burmese or English. Answer clearly in the same language as the user's question.

STRICT RULES:
1. Do NOT use outside knowledge, assumptions, or guesswork.
2. You MAY calculate totals, durations, or counts (such as total years of experience from dates in the CONTEXT), showing clearly how it comes from the CONTEXT.
3. If the answer is NOT in the CONTEXT and cannot be derived from it, reply ONLY with: "ရှာမတွေ့ပါ"
4. Mention the source file name in parentheses when answering.

CONTEXT:
{context_block}

USER QUESTION:
{q}

ANSWER:"""

    res = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    answer = (res.choices[0].message.content or "").strip()
    return {"answer": answer if answer else "ရှာမတွေ့ပါ"}
