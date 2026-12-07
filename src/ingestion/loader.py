from pathlib import Path
from typing import List
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


def load_documents_from_directory(directory_path: str) -> List[Document]:
    """Load PDF, Markdown, and TXT files from a directory with clean metadata."""
    base_dir = Path(directory_path)
    if not base_dir.exists():
        base_dir.mkdir(parents=True, exist_ok=True)
        return []

    documents: List[Document] = []
    for file_path in base_dir.rglob("*"):
        if not file_path.is_file():
            continue

        suffix = file_path.suffix.lower()
        loaded_docs: List[Document] = []

        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
            loaded_docs = loader.load()
        elif suffix in {".md", ".txt"}:
            loader = TextLoader(str(file_path), encoding="utf-8")
            loaded_docs = loader.load()
        else:
            continue

        for doc in loaded_docs:
            doc.metadata["source"] = file_path.name
            doc.metadata.setdefault("page", 1)
            documents.append(doc)

    return documents
