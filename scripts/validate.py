import argparse
import json
import sys
from pathlib import Path

from jsonschema import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import paper_for
from src.validation import check_evidence, index_rows, read_jsonl, validate


EVIDENCE_FIELDS = {
    "prediction": "predicted_eids", "annotation": "supporting_eids", "review": "suggested_eids",
}


def validate_rows(kind, path, inputs=None):
    rows = index_rows(read_jsonl(path))
    for ident, row in rows.items():
        validate(kind, row)
        if kind == "input":
            paper_for(row)
        elif inputs is not None:
            if ident not in inputs:
                raise ValueError(f"{path}: unknown instance_id {ident}")
            paper = paper_for(inputs[ident])
            check_evidence(row.get(EVIDENCE_FIELDS[kind], []), {b["bid"] for b in paper["blocks"]})
    return rows


def main():
    parser = argparse.ArgumentParser(description="Validate JSON/JSONL and evidence references.")
    parser.add_argument("--kind", choices=("paper", "input", *EVIDENCE_FIELDS), required=True)
    parser.add_argument("--path", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, default=Path("data/submission/inputs.jsonl"))
    args = parser.parse_args()
    try:
        if args.kind == "paper":
            paper = json.loads(args.path.read_text(encoding="utf-8"))
            validate("paper", paper)
            index_rows(paper["blocks"], "bid")
            count = len(paper["blocks"])
        else:
            inputs = index_rows(read_jsonl(args.inputs)) if args.kind in EVIDENCE_FIELDS else None
            count = len(validate_rows(args.kind, args.path, inputs))
    except (OSError, ValueError, ValidationError, KeyError) as error:
        parser.exit(1, f"{args.path}: {error}\n")
    print(f"{args.path}: {count} valid records")


if __name__ == "__main__":
    main()
