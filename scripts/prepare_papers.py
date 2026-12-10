"""Extract the full PDF text and preserve the table rows in the selected editions."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import urlretrieve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation import ROOT, read_jsonl, validate

# Layout rows are 1-based, with an exclusive end; character slices isolate columns.
TABLES = {
    "P023": [
        (6, 1, 17, 25, 0, 62, "5.1 Overall Performance Impact"),
        (6, 2, 43, 46, 65, None, "5.2 Robustness across Interruption Types"),
        (7, 3, 31, 38, 0, 65, "5.3 The Effects of Action Coordinate"),
        (10, 4, 4, 14, 0, None, "Appendix C: Comparison with Existing Benchmarks"),
    ],
    "P050": [
        (3, 1, 38, 51, 62, None, "3.1 Experimental Setup"),
        (5, 2, 1, 11, 0, 62, "3.3 Consistency of LLM-as-a-Judge Evaluation Across LLM Judges"),
        (5, 3, 4, 13, 62, None, "4 LLM-as-a-Judge Evaluation Aligns with Human Annotations"),
        (11, 4, 1, 9, 0, 61, "D Human Annotation Details"),
        (11, 5, 18, 23, 0, 61, "E Additional Results on Older LLMs"),
    ],
}
CAPTION = re.compile(r"^(Figure|Table)\s+(\d+):")
HEADING = re.compile(r"^(?:Abstract|References|Limitations|Acknowledgments|Ethical Considerations"
                     r"|Appendix [A-Z]: .+|(?:[1-6](?:\.\d+)?|[A-E]) [A-Z][^.!?]{2,100})$")


def normalize(text):
    text = re.sub(r"(?<=\w)-\n(?=[a-z])", "", text)
    return " ".join(text.split())


def paragraphs(page_text):
    # Poppler often places section numbers and headings on adjacent lines.
    page_text = re.sub(r"(?m)^(\d(?:\.\d+)*|[A-E])\n+([A-Z][^\n]{2,90})$", r"\1 \2", page_text)
    groups = re.split(r"\n\s*\n", page_text.strip())
    for group in groups:
        lines = []
        for line in group.splitlines():
            if HEADING.fullmatch(line.strip()) or CAPTION.match(line.strip()):
                if lines:
                    yield normalize("\n".join(lines))
                    lines = []
                if HEADING.fullmatch(line.strip()):
                    yield line.strip()
                    continue
            lines.append(line)
        if lines:
            yield normalize("\n".join(lines))


def split_block(text, limit=1200):
    while len(text) > limit:
        end = text.rfind(". ", limit // 2, limit)
        end = end + 1 if end >= 0 else text.rfind(" ", 0, limit)
        end = end if end > 0 else limit
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


def extract(source, pdf):
    plain = subprocess.check_output(["pdftotext", str(pdf), "-"], text=True).split("\f")
    layout = subprocess.check_output(["pdftotext", "-layout", str(pdf), "-"], text=True).split("\f")
    tables = {}
    for page, number, start, end, left, right, section in TABLES[source["paper_id"]]:
        lines = layout[page - 1].splitlines()[start - 1:end - 1]
        rows = [line[left:right].strip() for line in lines]
        rows = [re.sub(r" {2,}", " | ", row) for row in rows if row]
        if (source["paper_id"], number) == ("P023", 3):
            # In the PDF the model cell is vertically centered across the two rows.
            rows = [rows[0], *(f"{rows[i + 1]} | {rows[j]}"
                               for i in (1, 4) for j in (i, i + 2))]
        label = f"Table {number}"
        tables[page, label] = {"kind": "table", "label": label, "section": section,
                               "text": label + "\n" + "\n".join(rows)}
    blocks = []
    section = "Front matter"
    for page, text in enumerate(plain, 1):
        for chunk in paragraphs(text):
            if not chunk:
                continue
            caption = CAPTION.match(chunk)
            label = None
            if caption:
                kind, label = "caption", f"{caption[1]} {caption[2]}"
            elif HEADING.fullmatch(chunk):
                kind, section = "heading", chunk
            else:
                kind = "text"
            for part in split_block(chunk):
                block = {"page": page, "kind": kind, "section": section, "text": part}
                if label:
                    block["label"] = label
                blocks.append(block)
            if (page, label) in tables:
                table = tables.pop((page, label))
                table["text"] += "\n" + chunk
                blocks.append({"page": page, **table})
        for key in [key for key in tables if key[0] == page]:
            blocks.append({"page": page, **tables.pop(key)})
    for index, block in enumerate(blocks, 1):
        block["bid"] = f"b{index:03d}"
    return {"paper_id": source["paper_id"], "title": source["title"], "blocks": blocks,
            "source": {"url": source["source"], **{key: source[key] for key in ("doi", "authors", "year")}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing source PDFs")
    args = parser.parse_args()
    for source in read_jsonl(ROOT / "data/submission/paper_sources.jsonl"):
        ident = source["paper_id"]
        pdf = ROOT / "data/pdfs" / f"{ident}.pdf"
        if not pdf.exists() and args.download:
            pdf.parent.mkdir(parents=True, exist_ok=True)
            temporary = pdf.with_suffix(".part")
            urlretrieve(source["pdf_url"], temporary)
            temporary.replace(pdf)
        if not pdf.exists():
            parser.error(f"Missing PDF: {pdf}. Use --download.")
        if source.get("pdf_sha256") and hashlib.sha256(pdf.read_bytes()).hexdigest() != source["pdf_sha256"]:
            parser.error(f"PDF checksum differs from the pinned source: {pdf}")
        paper = extract(source, pdf)
        validate("paper", paper)
        target = ROOT / "data/papers" / f"{ident}.json"
        target.write_text(json.dumps(paper, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{ident}: {len(paper['blocks'])} blocks, {sum(b['kind'] == 'table' for b in paper['blocks'])} tables")


if __name__ == "__main__":
    main()
