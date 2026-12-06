import io
import os
import re
import time

import chromadb
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel
from pypdf import PdfReader

BASE = os.path.dirname(os.path.abspath(__file__))
API_KEY = os.environ["GEMINI_API_KEY"]
MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-latest")
EMBED_MODEL = "gemini-embedding-001"

client = genai.Client(api_key=API_KEY)
chroma = chromadb.Client()
collection = None


def chunk_text(text, size=800, overlap=150):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + size])
        start += size - overlap
    return chunks


def load_pdf(file_bytes):
    global collection
    reader = PdfReader(io.BytesIO(file_bytes))
    pgs = []
    for i, page in enumerate(reader.pages, start=1):
        t = page.extract_text() or ""
        if t.strip():
            pgs.append({"page": i, "text": t})
    if not pgs:
        raise ValueError("No readable text found. This PDF may be scanned images.")

    chs = []
    for p in pgs:
        for c in chunk_text(p["text"]):
            if len(c.strip()) > 50:
                chs.append({"page": p["page"], "text": c})

    embs = []
    for i in range(0, len(chs), 50):
        batch = [c["text"] for c in chs[i:i + 50]]
        r = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
        )
        embs.extend([e.values for e in r.embeddings])
        time.sleep(1)

    try:
        chroma.delete_collection("pdf_chat")
    except Exception:
        pass
    collection = chroma.create_collection(name="pdf_chat", metadata={"hnsw:space": "cosine"})
    collection.add(
        ids=[f"c{i}" for i in range(len(chs))],
        documents=[c["text" ] for c in chs],
        embeddings=embs,
        metadatas=[{"page": c["page"]} for c in chs],
    )
    return len(reader.pages), len(chs)


def ask_pdf(question, n_results=5):
    q = client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )
    res = collection.query(query_embeddings=[q.embeddings[0].values], n_results=n_results)
    docs, metas = res["documents"][0], res["metadatas"][0]
    context = "\n\n".join(f"[Page {m["page"]}] {d}" for d, m in zip(docs, metas))

    prompt = f"""You answer questions about a PDF document.
Use ONLY the excerpts below.
Mention the page number(s) your answer comes from, like (page 3).
If the answer is not in the excerpts, say exactly: "I could not find this in the document."

EXCERPTS:
{context}

QUESTION: {question}

ANSWER:"""

    answer = ""
    for attempt in range(3):
        try:
            answer = client.models.generate_content(model=MODEL, contents=prompt).text.strip()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)

    searched = sorted(set(m["page"] for m in metas))
    if "could not find" in answer.lower():
        return answer, []
    groups = re.findall(r"\(pages?[^)]*\)", answer, flags=re.I)
    cited = sorted({int(n) for n in re.findall(r"\d+", " ".join(groups))})
    cited = [p for p in cited if p in searched]
    return answer, (cited or searched)


app = FastAPI(title="Chat with your PDF")


class Question(BaseModel):
    question: str


@app.get("/", response_class=HTMLResponse)
def home():
    with open(os.path.join(BASE, "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/upload")
def upload(file: UploadFile = File(...)):
    try:
        data = file.file.read()
        if len(data) > 15 * 1024 * 1024:
            return JSONResponse({"error": "File is too big. Max 15 MB."}, status_code=400)
        pages_n, chunks_n = load_pdf(data)
        return {"name": file.filename, "pages": pages_n, "chunks": chunks_n}
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        print("Upload error:", e)
        return JSONResponse({"error": "Could not process this PDF. Try another one."}, status_code=500)


@app.post("/ask")
def ask(body: Question):
    if collection is None:
        return {"answer": "Please upload a PDF first.", "pages": []}
    try:
        answer, pages_used = ask_pdf(body.question)
        return {"answer": answer, "pages": pages_used}
    except Exception as e:
        print("Error:", e)
        return {"answer": "Sorry, the AI is busy right now. Please try again in a moment.", "pages": []}
