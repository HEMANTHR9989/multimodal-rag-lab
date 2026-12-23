"""Extract page text, tables and visual evidence from PDFs."""
from pathlib import Path
import hashlib
import re

import pdfplumber


def chunks(text: str, size: int = 180, overlap: int = 30) -> list[str]:
    if size <= overlap or overlap < 0:
        raise ValueError("Require size > overlap >= 0")
    words = text.split()
    result = []
    for start in range(0, len(words), size - overlap):
        result.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return result


def table_markdown(rows: list[list]) -> str:
    if not rows:
        return ""
    width = max(map(len, rows))
    if not width:
        return ""
    def clean(value):
        return re.sub(r"\s+", " ", str(value or "")).strip().replace("|", "\\|")
    lines = ["| " + " | ".join(clean(v) for v in row + [None] * (width - len(row))) + " |"
             for row in rows]
    lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(lines)


def extract_pdf(path: Path, assets: Path, captioner=None) -> list[dict]:
    """Render pages to preserve charts, vector diagrams and embedded images too."""
    path = Path(path).resolve()
    assets.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    records = []
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, 1):
            base = {"source": str(path), "page": number}
            text = page.extract_text() or ""
            for chunk in chunks(text):
                records.append({**base, "kind": "text", "text": chunk})
            for table in page.extract_tables():
                markdown = table_markdown(table)
                if markdown:
                    records.append({**base, "kind": "table", "text": markdown})
            image_path = (assets / f"{digest}-p{number}.png").resolve()
            page.to_image(resolution=120).original.save(image_path)
            caption = captioner(image_path) if captioner else ""
            context = " ".join(text.split())[:1200]
            records.append({**base, "kind": "image", "image": str(image_path),
                            "text": f"Page visual. {caption}\nPage context: {context}"})
    return records
