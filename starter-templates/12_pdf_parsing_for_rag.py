"""
Starter 12 - Parsing complex PDFs for RAG: text, tables, images, optional OCR.

Inspired by the data-parsing classes in Sunny Savita's Full-Stack GenAI Bootcamp
(Classes 30 and 32: LangChain loaders, PyMuPDF/pdfplumber, Docling, LlamaParse).
Independent implementation.

For each page it records:
  - text blocks with page number and bounding box
  - tables converted to Markdown, detected with PyMuPDF's table finder
  - embedded images (count and bounding boxes)
  - OCR text for pages with no extractable text, if Tesseract is installed (--ocr)

Every record keeps metadata (source, page, content_type) so later chunking and
citations can point back to the page. Output is JSON Lines plus a Markdown summary.
Docling is supported as an optional extra parser (--docling) when installed.

Usage (from the repo root):
    uv run --extra parsing python starter-templates/12_pdf_parsing_for_rag.py --self-test
    uv run --extra parsing python starter-templates/12_pdf_parsing_for_rag.py report.pdf --out parsed/
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pymupdf


def table_to_markdown(rows: list[list[str | None]]) -> str:
    clean = [[(c or "").replace("\n", " ").strip() for c in row] for row in rows if row]
    if not clean:
        return ""
    width = max(len(r) for r in clean)
    clean = [r + [""] * (width - len(r)) for r in clean]
    head, body = clean[0], clean[1:]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return "\n".join(lines)


def ocr_available() -> bool:
    return shutil.which("tesseract") is not None


def parse_pdf(path: Path, ocr: bool = False) -> list[dict]:
    records: list[dict] = []
    with pymupdf.open(path) as doc:
        for page_index, page in enumerate(doc):
            page_no = page_index + 1
            base = {"source": path.name, "page": page_no}

            tables = []
            try:
                tables = page.find_tables().tables
            except Exception:  # table finder can fail on unusual pages
                tables = []
            table_boxes = [pymupdf.Rect(t.bbox) for t in tables]
            for t in tables:
                md = table_to_markdown(t.extract())
                if md:
                    records.append({**base, "content_type": "table", "bbox": [round(v, 1) for v in t.bbox], "text": md})

            text_parts = []
            for block in page.get_text("blocks"):
                x0, y0, x1, y1, text = block[:5]
                rect = pymupdf.Rect(x0, y0, x1, y1)
                # Skip text that belongs to a detected table; it is stored as a table record.
                if any(rect.intersects(tb) and rect.get_area() > 0 and (rect & tb).get_area() / rect.get_area() > 0.5
                       for tb in table_boxes):
                    continue
                if text.strip():
                    text_parts.append(text.strip())
            text = "\n".join(text_parts)
            method = "text"
            if not text and ocr and ocr_available():
                tp = page.get_textpage_ocr(flags=0, full=True)
                text = page.get_text(textpage=tp).strip()
                method = "ocr"
            if text:
                records.append({**base, "content_type": "text", "method": method, "text": text})
            elif not tables:
                records.append({**base, "content_type": "empty", "method": "none",
                                "text": "", "note": "no extractable text; try --ocr"})

            for img in page.get_images(full=True):
                xref = img[0]
                for rect in page.get_image_rects(xref):
                    records.append({**base, "content_type": "image", "xref": xref,
                                    "bbox": [round(v, 1) for v in rect], "text": ""})
    return records


def parse_with_docling(path: Path) -> str:
    from docling.document_converter import DocumentConverter
    return DocumentConverter().convert(str(path)).document.export_to_markdown()


def write_outputs(records: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with (out / "records.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = []
    for r in records:
        md.append(f"<!-- source={r['source']} page={r['page']} type={r['content_type']} -->")
        if r["text"]:
            md.append(r["text"])
    (out / "rag_ready.md").write_text("\n\n".join(md) + "\n", encoding="utf-8")


def make_sample_pdf(path: Path, scanned: Path) -> None:
    """Create a small original PDF with text, a table and an image, plus an image-only copy."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Leave Policy", fontsize=16)
    page.insert_text((72, 100), "Employees receive 20 paid leaves per year after probation.", fontsize=11)
    rows = [["Item", "Limit"], ["Travel claim", "30 days"], ["Home office", "500 dollars"]]
    x0, y0, cw, rh = 72, 140, 120, 22
    for i, row in enumerate(rows):
        for j, cell in enumerate(row):
            rect = pymupdf.Rect(x0 + j * cw, y0 + i * rh, x0 + (j + 1) * cw, y0 + (i + 1) * rh)
            page.draw_rect(rect, color=(0, 0, 0), width=0.7)
            page.insert_text((rect.x0 + 4, rect.y0 + 15), cell, fontsize=10)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 40), False)
    pix.clear_with(180)
    page.insert_image(pymupdf.Rect(72, 240, 192, 320), pixmap=pix)
    doc.save(path)

    # Image-only page: render the first page to an image and put that image on a new page.
    rendered = page.get_pixmap(dpi=150)
    scan = pymupdf.open()
    sp = scan.new_page(width=page.rect.width, height=page.rect.height)
    sp.insert_image(sp.rect, pixmap=rendered)
    scan.save(scanned)
    doc.close()
    scan.close()


def self_test() -> int:
    failures = 0

    def check(name, ok, detail=""):
        nonlocal failures
        failures += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    with tempfile.TemporaryDirectory() as tmp:
        pdf = Path(tmp) / "policy.pdf"
        scanned = Path(tmp) / "policy_scanned.pdf"
        make_sample_pdf(pdf, scanned)
        records = parse_pdf(pdf)
        types = [r["content_type"] for r in records]
        text = " ".join(r["text"] for r in records if r["content_type"] == "text")
        tables = [r for r in records if r["content_type"] == "table"]
        check("page text is extracted", "20 paid leaves" in text)
        check("table is extracted as Markdown", bool(tables) and "Travel claim" in tables[0]["text"]
              and "| --- |" in tables[0]["text"], tables[0]["text"].replace("\n", " / ") if tables else "none")
        check("table text is not duplicated in text records", "Travel claim" not in text)
        check("embedded image is recorded", "image" in types)
        check("records keep source and page metadata",
              all(r["source"] == "policy.pdf" and r["page"] == 1 for r in records))

        scan_records = parse_pdf(scanned)
        check("image-only page is flagged when OCR is off",
              any(r["content_type"] == "empty" for r in scan_records))
        if ocr_available():
            ocr_records = parse_pdf(scanned, ocr=True)
            ocr_text = " ".join(r["text"] for r in ocr_records if r.get("method") == "ocr")
            check("OCR recovers text from the image-only page", "paid leaves" in ocr_text.lower(), ocr_text[:80])
        else:
            print("[SKIP] OCR check - tesseract is not installed")

        out = Path(tmp) / "parsed"
        write_outputs(records, out)
        lines = (out / "records.jsonl").read_text(encoding="utf-8").splitlines()
        check("JSONL output has one line per record", len(lines) == len(records))
        check("Markdown output keeps page and type markers", "page=1" in (out / "rag_ready.md").read_text())
    print("ALL OFFLINE TESTS PASSED" if not failures else f"{failures} CHECK(S) FAILED")
    return 1 if failures else 0


def main() -> int:
    p = argparse.ArgumentParser(description="Parse PDFs into RAG-ready records")
    p.add_argument("pdf", nargs="?", type=Path)
    p.add_argument("--out", type=Path, default=Path("parsed_pdf"))
    p.add_argument("--ocr", action="store_true", help="OCR pages without extractable text (needs Tesseract)")
    p.add_argument("--docling", action="store_true", help="also write Docling Markdown (install docling separately)")
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if not args.pdf:
        p.error("pdf is required unless --self-test is used")
    records = parse_pdf(args.pdf, ocr=args.ocr)
    write_outputs(records, args.out)
    if args.docling:
        (args.out / "docling.md").write_text(parse_with_docling(args.pdf), encoding="utf-8")
    counts = {}
    for r in records:
        counts[r["content_type"]] = counts.get(r["content_type"], 0) + 1
    print(f"Wrote {len(records)} records to {args.out}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
