import hashlib
from pathlib import Path
import uuid
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from collections import defaultdict
from src.config import settings
from src.schema import ChunkMetadata
from store import ensure_collection, get_vector_store

# unique ID for each document based on its content/attributes
def _document_id(path: Path) -> str:
    raw = f"{path.name}:{path.stat().st_size}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

# 2. ID for each text chunk
def _chunk_id(doc_id: str, page: int, index: int) -> str:
    return f"{doc_id}:{page}:{index}"

# 3. Function to load PDF and normalize Metadata
def _load_pdf(path: Path):
    loader = PyPDFLoader(str(path))
    pages = loader.load()
    doc_id = _document_id(path)
    
    for doc in pages:
        # start from 1
        page_number = int(doc.metadata.get("page", 0)) + 1
        
        # override metadata to standardize data structure
        doc.metadata = {
            "document_id": doc_id,
            "filename": path.name,
            "source": str(path.resolve()),
            "page": page_number,
        }
    return pages

def _splitter(chunk_size=None, chunk_overlap=None):
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator=False,
    )

# Function for chunks batch processing
def build_chunks(pdf_paths, chunk_size=None, chunk_overlap=None, chunker=None):
    page_docs = []
    
    for path in pdf_paths:
        page_docs.extend(_load_pdf(path))
    
    splitter = chunker or _splitter(chunk_size, chunk_overlap)
    chunks = splitter.split_documents(page_docs)
    
    per_doc_counter = defaultdict(int)
    
    for chunk in chunks:
        doc_id = chunk.metadata["document_id"]
        idx = per_doc_counter[doc_id]
        per_doc_counter[doc_id] += 1
        
        meta = ChunkMetadata(
            document_id=doc_id,
            filename=chunk.metadata["filename"],
            source=chunk.metadata["source"],
            page=chunk.metadata["page"],
            chunk_id=_chunk_id(doc_id, chunk.metadata["page"], idx),
            section=chunk.metadata.get("section"),
        )
        chunk.metadata = meta.model_dump()
    
    return chunks

def index_chunks(chunks, collection_name=None):
    """Vectorize chunks and store in Qdrant."""
    if not chunks:
        return 0
    ids = [str(uuid.uuid5(uuid.NAMESPACE_DNS, c.metadata["chunk_id"])) for c in chunks]
    get_vector_store(collection_name=collection_name).add_documents(chunks, ids=ids)
    return len(chunks)

# Ingest all PDFs in data directory
def ingest(recreate=False, collection_name=None, chunker=None, chunk_size=None, chunk_overlap=None):
    pdfs = discover_pdfs()
    ensure_collection(recreate=recreate, collection_name=collection_name)
    chunks = build_chunks(pdfs, chunker=chunker, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return index_chunks(chunks, collection_name=collection_name)


# Upload PDF file and ingest from UI/API
def save_and_ingest_pdf(file_bytes, filename):
    save_name = Path(filename).name
    dest = settings.data_dir / save_name
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(file_bytes)
    
    ensure_collection(recreate=False)
    chunks = build_chunks([dest])
    return {"filename": save_name, "ingested_chunks": index_chunks(chunks)}

# Utility function to find all PDFs in the data directory
def discover_pdfs():
    if not settings.data_dir.exists():
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        return []
    return list(settings.data_dir.glob("*.pdf"))