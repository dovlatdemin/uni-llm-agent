import argparse
import sys
from collections import Counter
from pathlib import Path

from jsonschema import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.validate import validate_rows
from src.validation import index_rows, read_jsonl


def main():
    parser = argparse.ArgumentParser(description="Check required submission files and instance coverage.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/submission"))
    args = parser.parse_args()
    directory = args.data_dir
    try:
        inputs = validate_rows("input", directory / "inputs.jsonl")
        papers = Counter(row["paper_id"] for row in inputs.values())
        sources = index_rows(read_jsonl(directory / "paper_sources.jsonl"), "paper_id")
        errors = [f"{paper}: only {count} claims" for paper, count in papers.items() if count < 6]
        if len(papers) < 2:
            errors.append("At least two papers are required for a two-person team.")
        for paper in papers:
            if paper not in sources:
                errors.append(f"{paper}: missing source metadata")
        files = {
            "manual": "annotation", "llm_raw": "prediction", "llm_corrected": "annotation",
            "agent_raw": "prediction", "agent_corrected": "annotation", "reviews": "review",
            "final_annotations": "annotation",
        }
        annotations = {}
        for name, kind in files.items():
            path = directory / f"{name}.jsonl"
            rows = validate_rows(kind, path, inputs)
            annotations[name] = rows
            missing = set(inputs) - rows.keys()
            if missing:
                errors.append(f"{path}: missing {len(missing)}/{len(inputs)} instances")
            if kind == "annotation":
                expected = "final" if name == "final_annotations" else name
                for ident, row in rows.items():
                    if row["method"] != expected:
                        errors.append(f"{path}: {ident}: expected method {expected}")
                    if expected == "final" and row["review_status"] not in {"agreed", "resolved"}:
                        errors.append(f"{path}: {ident}: final status must be agreed or resolved")
        for ident, review in annotations["reviews"].items():
            manual = annotations["manual"].get(ident)
            if (not review["source_checked"] or review["reviewer_id"] == review["author_id"]
                    or (manual and review["author_id"] != manual["annotator_id"])):
                errors.append(f"reviews.jsonl: {ident}: missing independent source check")
    except (OSError, ValueError, ValidationError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    for error in errors:
        print(error, file=sys.stderr)
    print(f"{len(inputs)} claims across {len(papers)} papers")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
