import io
from dataclasses import dataclass

from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.embeddings import VoyageEmbeddings


@dataclass
class PageText:
    page: int
    text: str


@dataclass
class TextChunk:
    text: str
    page: int
    chunk_index: int


def extract_pages(pdf_bytes: bytes) -> list[PageText]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(PageText(page=index, text=text))
    return pages


def chunk_pages(pages: list[PageText], chunk_size: int = 500, overlap: int = 50) -> list[TextChunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks: list[TextChunk] = []
    chunk_index = 0
    for page in pages:
        for piece in splitter.split_text(page.text):
            if piece.strip():
                chunks.append(TextChunk(text=piece, page=page.page, chunk_index=chunk_index))
                chunk_index += 1
    return chunks


def embed_chunks(chunks: list[TextChunk], embeddings: VoyageEmbeddings | None = None) -> list[list[float]]:
    embedder = embeddings or VoyageEmbeddings()
    return embedder.embed_documents([chunk.text for chunk in chunks])
