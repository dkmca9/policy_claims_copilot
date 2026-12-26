from pathlib import Path
from typing import BinaryIO
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from policy_copilot.config import CHUNK_SIZE, CHUNK_OVERLAP

def ingest_pdf(pdf_path: str | Path, policy_id: str, policy_name: str):
    """Load a PDF, preserve page metadata, and split it into searchable chunks."""
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()

    for page in pages:
        # PyPDFLoader page metadata is zero-based.
        page.metadata["page_number"] = int(page.metadata.get("page", 0)) + 1
        page.metadata["policy_id"] = policy_id
        page.metadata["policy_name"] = policy_name
        page.metadata["source_file"] = Path(pdf_path).name

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(pages)

    # Avoid indexing empty or near-empty chunks.
    return [doc for doc in chunks if len(doc.page_content.strip()) > 30]
