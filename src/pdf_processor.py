
from pathlib import Path
import re
import pymupdf as fitz


def clean_text(text: str) -> str:
    """Normalize whitespace without removing meaningful words."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(pdf_path: Path) -> list[dict]:
    """Extract non-empty text from a PDF, preserving page metadata."""
    pages = []

    with fitz.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = clean_text(page.get_text("text"))

            if text:
                pages.append({
                    "source_file": pdf_path.name,
                    "page_number": page_number,
                    "text": text,
                })

    return pages


def extract_directory(directory: Path) -> list[dict]:
    """Extract text from every PDF directly inside a directory."""
    all_pages = []

    for pdf_path in sorted(directory.glob("*.pdf")):
        print(f"Processing: {pdf_path.name}")
        pages = extract_pdf(pdf_path)
        all_pages.extend(pages)
        print(f"  Pages with extracted text: {len(pages)}")

    return all_pages


def infer_hazard_type(text: str, source_file: str = "") -> str:
    """Infer whether a guideline chunk covers earthquakes, floods, or general SOPs."""
    haystack = f"{source_file} {text}".lower()
    has_eq = any(k in haystack for k in ("earthquake", "seismic", "tremor", "richter", "collapse"))
    has_fl = any(k in haystack for k in ("flood", "monsoon", "inundation", "river", "drainage"))
    if has_eq and not has_fl:
        return "earthquake"
    if has_fl and not has_eq:
        return "flood"
    return "general"


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[dict]:
    """Split extracted PDF pages into overlapping chunks for pgvector RAG indexing."""
    if chunk_size <= chunk_overlap:
        raise ValueError("chunk_size must be greater than chunk_overlap")

    chunks: list[dict] = []
    step = chunk_size - chunk_overlap

    for page in pages:
        text = page["text"]
        source_file = page["source_file"]
        page_number = page["page_number"]

        start = 0
        chunk_idx = 0
        while start < len(text):
            end = min(len(text), start + chunk_size)
            # Prefer snapping to nearest whitespace boundary when not at end of page.
            if end < len(text):
                space_pos = text.rfind(" ", start + step // 2, end)
                if space_pos > start:
                    end = space_pos

            snippet = text[start:end].strip()
            if snippet:
                chunks.append(
                    {
                        "source_file": source_file,
                        "page_number": page_number,
                        "chunk_index": chunk_idx,
                        "hazard_type": infer_hazard_type(snippet, source_file),
                        "content": snippet,
                    }
                )
                chunk_idx += 1

            if end >= len(text):
                break
            start = max(start + 1, end - chunk_overlap)

    return chunks


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    documents_dir = project_root / "documents"

    pages = extract_directory(documents_dir)

    print(f"\nTotal pages extracted: {len(pages)}")

    if pages:
        print("\nFirst extracted page:")
        print(f"Source: {pages[0]['source_file']}")
        print(f"Page: {pages[0]['page_number']}")
        print(pages[0]["text"][:500])
    else:
        print(
            "No text extracted. Check that documents/ contains "
            "text-based PDF files."
        )
