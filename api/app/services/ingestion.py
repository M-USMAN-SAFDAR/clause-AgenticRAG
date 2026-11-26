import re
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client.models import (
    CreateAlias,
    CreateAliasOperation,
    DeleteAlias,
    DeleteAliasOperation,
    Distance,
    Modifier,
    SparseVectorParams,
    VectorParams,
)

from app.core.config import get_embeddings, get_qdrant_client, get_settings
from app.rag.vectorstore import build_vector_store, public_index_alias


SECTION_HEADING = re.compile(r"^\s*(\d+)\.\s+(\S.*)$")
SECTION_BREAK = re.compile(r"(?m)(?=^[ \t]*\d+\.[ \t]+\S)")
STAFF_ONLY_HEADING = re.compile(r"\binternal\s*:|\bstaff[\s-]+only\b", re.IGNORECASE)


def load(path: Path) -> list[Document]:
    pages = []
    section_number = 0
    staff_only = False
    for page in PyPDFLoader(path).lazy_load():
        public_lines = []
        for line in page.page_content.splitlines():
            heading = SECTION_HEADING.match(line)
            if heading:
                number = int(heading[1])
                if number > section_number:
                    section_number = number
                    staff_only = bool(STAFF_ONLY_HEADING.search(heading[2]))
            if not staff_only:
                public_lines.append(line)
        public_text = "\n".join(public_lines).strip()
        if public_text:
            pages.append(Document(page_content=public_text, metadata=page.metadata))
    return pages


def ingest(path: str | None = None) -> int:
    settings = get_settings()

    # 1. Load
    file = Path(path or settings.data_path)
    sections = [
        Document(page_content=text, metadata=page.metadata)
        for page in load(file)
        for text in SECTION_BREAK.split(page.page_content)
        if text.strip()
    ]

    # 2. Chunk
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = text_splitter.split_documents(sections)
    if not chunks:
        raise ValueError(f"No public text found in {file}")

    # 3. Check the embedding dimensions before building a replacement index.
    embed = get_embeddings(settings)

    actual_dim = len(embed.embed_query("dimension check"))
    if actual_dim != settings.embed_dim:
        raise ValueError(
            f"RAG_EMBED_DIM is {settings.embed_dim}, "
            f"but {settings.embed_model} returns {actual_dim} dimensions"
        )

    # 4. Publish the new collection only after all public chunks are indexed.
    alias = public_index_alias(settings)
    collection_name = f"{alias}-{uuid4().hex}"
    with closing(get_qdrant_client(settings)) as client:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={"dense": VectorParams(size=settings.embed_dim, distance=Distance.COSINE)},
            sparse_vectors_config={"sparse": SparseVectorParams(modifier=Modifier.IDF)},
        )
        try:
            vector_store = build_vector_store(client, collection_name, embed)
            vector_store.add_documents(chunks)
        except Exception:
            client.delete_collection(collection_name)
            raise

        previous = next(
            (
                entry.collection_name
                for entry in client.get_aliases().aliases
                if entry.alias_name == alias
            ),
            None,
        )
        operations = [
            CreateAliasOperation(
                create_alias=CreateAlias(collection_name=collection_name, alias_name=alias)
            )
        ]
        if previous:
            operations.insert(0, DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias)))
        if not client.update_collection_aliases(operations):
            raise RuntimeError(f"Could not publish public handbook index {alias}")
        if previous and previous.startswith(f"{alias}-"):
            client.delete_collection(previous)

    return len(chunks)


if __name__ == "__main__":
    print(ingest(), "chunks indexed")

# cd api
# uv run python -m app.services.ingestion
