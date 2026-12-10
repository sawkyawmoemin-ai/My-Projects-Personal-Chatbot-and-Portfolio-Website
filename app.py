import os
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
import chromadb
from chromadb.utils import embedding_functions
from groq import Groq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
DOCS_FOLDER = "./my_docs"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "personal_portfolio"

TEXT_MODEL = "openai/gpt-oss-120b"
VISION_MODEL = "qwen/qwen3.8-27b"

client = Groq(api_key=GROQ_API_KEY)
collection = None


def image_to_data_url(image_path: Path) -> str:
    img = Image.open(image_path).convert("RGB")
    buffered = BytesIO()
    img.save(buffered, format="JPEG", quality=85)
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
        elif ext in [".png", ".jpg", ".jpeg", ".webp"]:
            data_url = image_to_data_url(file_path)
            ocr_res = client.chat.completions.create(
                model=VISION_MODEL,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Extract key visible text, certificate titles, dates, names, and details concisely from this image. Plain text only, no extra explanation."},
                        {"type": "image_url", "image_url": {"url": data_url}}
                    ]
                }],
                max_tokens=800,
                temperature=0.1,
            )
            text = (ocr_res.choices[0].message.content or "").strip()
        elif ext in [".txt", ".md"]:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"[Error reading {file_path.name}]: {e}")
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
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


def build_vector_db():
    Path(DOCS_FOLDER).mkdir(parents=True, exist_ok=True)
    Path(CHROMA_PATH).mkdir(parents=True, exist_ok=True)

    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="paraphrase-multilingual-MiniLM-L12-v2"
    )

    existing = [c.name for c in chroma_client.list_collections()]
    if COLLECTION_NAME in existing:
        chroma_client.delete_collection(name=COLLECTION_NAME)

    col = chroma_client.create_collection(name=COLLECTION_NAME, embedding_function=embedding_fn)

    supported_exts = {".pdf", ".docx", ".png", ".jpg", ".jpeg", ".webp", ".txt", ".md"}
    files = [
        f for f in Path(DOCS_FOLDER).rglob("*")
        if f.is_file() and not f.name.startswith("~$") and f.suffix.lower() in supported_exts
    ]

    ids, documents, metadatas = [], [], []
    counter = 0
    for f in files:
        chunks = chunk_text(extract_text_from_file(f))
        for idx, chunk in enumerate(chunks):
            counter += 1
            ids.append(f"doc_{counter}")
            documents.append(chunk)
            metadatas.append({"source": f.name, "chunk_index": idx})

    if documents:
        col.add(ids=ids, documents=documents, metadatas=metadatas)
    return col


@asynccontextmanager
async def lifespan(app: FastAPI):
    global collection
    collection = build_vector_db()
    yield


app = FastAPI(lifespan=lifespan)

# Google Sites iframe မှ ခေါ်ယူနိုင်ရန် CORS ဖွင့်ပေးခြင်း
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
    return {"status": "Portfolio RAG API is running"}


@app.post("/chat")
def chat_endpoint(req: ChatRequest):
    q = req.question.strip()
    if not q or collection is None:
        return {"answer": "ရှာမတွေ့ပါ"}

    results = collection.query(query_texts=[q], n_results=10)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    if not docs:
        return {"answer": "ရှာမတွေ့ပါ"}

    context_block = "\n\n---\n\n".join(
        f"[Source: {m.get('source', 'unknown')}]\n{d}"
        for d, m in zip(docs, metas)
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