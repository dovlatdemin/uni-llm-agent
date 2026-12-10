import json
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = {
    "input": "claim_input", "paper": "paper", "prediction": "prediction",
    "annotation": "student_annotation", "review": "review",
}


@lru_cache
def schema(kind):
    return json.loads((ROOT / "schemas" / f"{SCHEMAS[kind]}.schema.json").read_text())


def validate(kind, row):
    Draft202012Validator(schema(kind)).validate(row)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as file:
        for number, line in enumerate(file, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as error:
                    raise ValueError(f"{path}:{number}: {error}") from error


def index_rows(rows, field="instance_id"):
    index = {}
    for row in rows:
        key = row[field]
        if key in index:
            raise ValueError(f"Duplicate {field}: {key}")
        index[key] = row
    return index


def check_evidence(ids, allowed):
    unknown = set(ids) - allowed
    if unknown:
        raise ValueError(f"Evidence IDs outside the allowed context: {sorted(unknown)}")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            for row in rows:
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
