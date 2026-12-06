# Chat with your PDF (RAG)

Upload any text-based PDF and ask questions about it. Answers come only from the document and include page numbers.

![Chat with PDF](IMG246.jpg)


## How it works
1. The PDF text is read page by page with `pypdf`
2. Text is split into overlapping chunks (800 characters, 150 overlap), and each chunk remembers its page number
3. Chunks are embedded with Gemini (`gemini-embedding-001`) and stored in ChromaDB
4. A question is embedded, the closest chunks are retrieved, and Gemini answers using only those chunks
5. The UI shows the pages the answer came from

## Tech
Python, FastAPI, ChromaDB, Gemini API, pypdf, HTML/CSS/JS (glass UI)

## Run
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
uvicorn app:app --reload

Open http://127.0.0.1:8000 and upload a PDF.

## Limits
Works with text-based PDFs (not scanned images). Max file size 15 MB. One PDF at a time.
