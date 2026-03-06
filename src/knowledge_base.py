"""
knowledge_base.py
Loads and chunks markdown documents from the knowledge_base/ directory.
"""

import os
import re
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Document:
    """Represents a chunk of text from the knowledge base."""
    doc_id: str
    source: str
    title: str
    content: str
    chunk_index: int


def load_markdown_files(kb_dir: str = "knowledge_base") -> list[Document]:
    """Load all markdown files from the knowledge base directory."""
    kb_path = Path(kb_dir)
    if not kb_path.exists():
        raise FileNotFoundError(f"Knowledge base directory '{kb_dir}' not found.")

    documents = []
    md_files = sorted(kb_path.glob("*.md"))

    if not md_files:
        raise ValueError(f"No markdown files found in '{kb_dir}'.")

    for file_path in md_files:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        # Extract title from first H1 heading
        title_match = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
        title = title_match.group(1).strip() if title_match else file_path.stem

        # Chunk the document by H2 sections
        chunks = chunk_by_sections(content, file_path.name, title)
        documents.extend(chunks)

    print(f"✅ Loaded {len(md_files)} documents → {len(documents)} chunks")
    return documents


def chunk_by_sections(content: str, source: str, title: str) -> list[Document]:
    """
    Split a markdown document into chunks by H2 (##) sections.
    If no H2 sections found, treat the whole doc as one chunk.
    """
    # Split on H2 headers
    sections = re.split(r"\n(?=##\s)", content)
    chunks = []

    for idx, section in enumerate(sections):
        section = section.strip()
        if not section:
            continue

        # Extract section header for labeling
        header_match = re.search(r"^#{1,2}\s+(.+)$", section, re.MULTILINE)
        section_title = header_match.group(1).strip() if header_match else title

        doc = Document(
            doc_id=f"{source}::chunk_{idx}",
            source=source,
            title=f"{title} — {section_title}" if section_title != title else title,
            content=section,
            chunk_index=idx,
        )
        chunks.append(doc)

    return chunks if chunks else [
        Document(
            doc_id=f"{source}::chunk_0",
            source=source,
            title=title,
            content=content,
            chunk_index=0,
        )
    ]
