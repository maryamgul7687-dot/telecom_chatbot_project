"""
Ingests data/telecom_guide.pdf (actually CSV data) into the 'guides'
Chroma collection.

Run:
python ingest_pdf.py
"""

import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"

from pathlib import Path
import pandas as pd
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

CHROMA_DIR = "chroma_store"
COLLECTION = "guides"

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "data" / "telecom_guide.pdf"   # file extension .pdf hai, content CSV hai

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 600
CHUNK_OVERLAP = 100


def main():
    print("Loading guide data...")

    if not CSV_PATH.exists():
        raise FileNotFoundError(f"File not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)

    docs = []

    for _, row in df.iterrows():
        text = (
            f"Question: {row['question']}\n"
            f"Answer: {row['answer']}\n"
            f"Category: {row['category']}"
        )

        docs.append(
            Document(
                page_content=text,
                metadata={
                    "source": "guide",
                    "id": int(row["id"]),
                    "category": row["category"],
                },
            )
        )

    print(f"  {len(docs)} guide entries loaded.")

    print(f"Chunking (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " "],
    )

    chunks = splitter.split_documents(docs)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i

    print(f"  {len(chunks)} chunks produced.")

    print("Initialising embedding model...")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL
    )

    print(f"Embedding and storing in Chroma collection '{COLLECTION}'...")

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION,
        persist_directory=CHROMA_DIR,
    )

    print(f"Done. {vectorstore._collection.count()} vectors stored.")


if __name__ == "__main__":
    main()