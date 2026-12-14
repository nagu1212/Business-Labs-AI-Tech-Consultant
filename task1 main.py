from __future__ import annotations
import os, hashlib, asyncio
from typing import Any
from urllib.parse import urlparse
import httpx
import chromadb
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
app = FastAPI(title="Knowledge Brain API", version="1.0.0")
client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY")) if os.getenv("ANTHROPIC_API_KEY") else None
db = chromadb.PersistentClient(path="./chroma_data")
collection = db.get_or_create_collection("help_center_articles")
SITEMAP = "https://support.brilliantdirectories.com/support/sitemap.xml"

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=10)

class TeachRequest(BaseModel):
    question: str
    answer: str
    source: str = "human_expert"

def require_claude():
    if client is None:
        raise HTTPException(503, "Set ANTHROPIC_API_KEY in .env")

def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

async def fetch_sitemap() -> list[str]:
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as http:
        response = await http.get(SITEMAP)
        response.raise_for_status()
    soup = BeautifulSoup(response.text, "xml")
    return [loc.get_text(strip=True) for loc in soup.find_all("loc") if loc.get_text(strip=True)]

async def scrape_page(url: str) -> tuple[str, str]:
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as http:
        response = await http.get(url, headers={"User-Agent": "AITechConsultantResearchBot/1.0"})
        response.raise_for_status()
    soup = BeautifulSoup(response.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else url
    text = soup.get_text(" ", strip=True)
    return title, text[:18000]

def chunks(text: str, size: int = 1200, overlap: int = 150) -> list[str]:
    return [text[i:i+size] for i in range(0, len(text), size-overlap) if text[i:i+size].strip()]

async def ingest_url(url: str):
    try:
        title, body = await scrape_page(url)
        pieces = chunks(body)
        ids = [content_hash(url + str(i) + piece) for i, piece in enumerate(pieces)]
        # Remove prior chunks for this URL, then insert current version.
        old = collection.get(where={"url": url})
        if old["ids"]:
            collection.delete(ids=old["ids"])
        if pieces:
            collection.add(
                ids=ids,
                documents=pieces,
                metadatas=[{"url": url, "title": title, "chunk": i} for i in range(len(pieces))]
            )
        return {"url": url, "chunks": len(pieces), "status": "updated"}
    except Exception as exc:
        return {"url": url, "status": "error", "error": str(exc)}

async def full_ingest(limit: int | None = None):
    urls = await fetch_sitemap()
    if limit:
        urls = urls[:limit]
    # Polite, bounded concurrency and delay to avoid stressing the source site.
    semaphore = asyncio.Semaphore(3)
    async def bounded(url):
        async with semaphore:
            result = await ingest_url(url)
            await asyncio.sleep(0.5)
            return result
    return await asyncio.gather(*(bounded(url) for url in urls))

@app.get("/health")
def health():
    return {"status": "ok", "indexed_chunks": collection.count()}

@app.post("/admin/ingest")
async def ingest(limit: int = 10):
    if limit < 1 or limit > 500:
        raise HTTPException(400, "limit must be between 1 and 500")
    results = await full_ingest(limit)
    return {"processed": len(results), "results": results}

@app.post("/admin/refresh")
async def refresh():
    urls = await fetch_sitemap()
    current = set(urls)
    stored = collection.get()
    old_urls = {m["url"] for m in (stored.get("metadatas") or []) if m and "url" in m}
    removed = old_urls - current
    for url in removed:
        old = collection.get(where={"url": url})
        if old["ids"]:
            collection.delete(ids=old["ids"])
    results = await full_ingest()
    return {"sitemap_urls": len(current), "removed_urls": len(removed), "updated_results": results}

@app.post("/ask")
def ask(req: AskRequest):
    require_claude()
    if collection.count() == 0:
        raise HTTPException(409, "Knowledge base is empty. Run POST /admin/ingest first.")
    matches = collection.query(query_texts=[req.question], n_results=req.top_k)
    docs = matches.get("documents", [[]])[0]
    metas = matches.get("metadatas", [[]])[0]
    if not docs:
        return {"answer": "I do not know based on the indexed help-center content.", "sources": [], "needs_human": True}
    context = "\n\n".join(f"Source: {m.get('title')} ({m.get('url')})\n{d}" for d, m in zip(docs, metas))
    msg = client.messages.create(
        model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-5"),
        max_tokens=900,
        system=("Answer only from the supplied help-center context. If it does not contain the answer, "
                "say you do not know and set needs_human true. Never invent policies, prices or guarantees."),
        messages=[{"role": "user", "content": f"Question: {req.question}\n\nContext:\n{context}\n\nReturn a concise answer."}]
    )
    answer = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
    sources = list({m.get("url"): {"title": m.get("title"), "url": m.get("url")} for m in metas}.values())
    uncertain = any(x in answer.lower() for x in ["i do not know", "not stated", "does not provide"])
    return {"answer": answer, "sources": sources, "needs_human": uncertain}

@app.post("/teach")
def teach(req: TeachRequest):
    # Human-approved knowledge is stored as a retrievable document with provenance.
    doc = f"Question: {req.question}\nVerified human answer: {req.answer}"
    ident = content_hash(req.source + doc)
    collection.upsert(ids=[ident], documents=[doc],
                      metadatas=[{"url": req.source, "title": "Human expert answer", "chunk": 0}])
    return {"status": "learned", "id": ident}