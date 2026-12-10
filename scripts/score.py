import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.validation import index_rows, read_jsonl, schema, validate


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def score(gold, predictions):
    confusion = Counter()
    overlaps = predicted_count = gold_count = exact_sets = 0
    for ident, target in gold.items():
        prediction = predictions[ident]
        confusion[target["verdict"], prediction["verdict"]] += 1
        expected = set(target["supporting_eids"])
        actual = set(prediction["predicted_eids"])
        overlaps += len(expected & actual)
        predicted_count += len(actual)
        gold_count += len(expected)
        exact_sets += expected == actual
    labels = schema("prediction")["properties"]["verdict"]["enum"]
    return {
        "verdict_accuracy": ratio(sum(confusion[label, label] for label in labels), len(gold)),
        "confusion_true_by_predicted": {
            true: {predicted: confusion[true, predicted] for predicted in labels} for true in labels
        },
        "evidence_micro_precision": ratio(overlaps, predicted_count),
        "evidence_micro_recall": ratio(overlaps, gold_count),
        "evidence_micro_f1": ratio(2 * overlaps, predicted_count + gold_count),
        "evidence_exact_match": ratio(exact_sets, len(gold)),
    }


def robustness(gold, original, variants, manifest):
    result = {}
    for transformation in sorted({row["transformation"] for row in manifest.values()}):
        pairs = [(row["source_instance_id"], ident) for ident, row in manifest.items()
                 if row["transformation"] == transformation]
        source_rows = {source: original[source] for source, _ in pairs}
        variant_rows = {source: variants[ident] for source, ident in pairs}
        if len(pairs) != len(source_rows):
            raise ValueError(f"Duplicate variants for {transformation}")
        target = {source: gold[source] for source in source_rows}
        result[transformation] = {
            "original": score(target, source_rows), "variant": score(target, variant_rows),
            "verdict_stability": ratio(sum(original[s]["verdict"] == variants[v]["verdict"]
                                           for s, v in pairs), len(pairs)),
            "evidence_stability": ratio(sum(set(original[s]["predicted_eids"]) ==
                                            set(variants[v]["predicted_eids"])
                                            for s, v in pairs), len(pairs)),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description="Score exact block IDs and claim verdicts.")
    parser.add_argument("--gold", required=True, type=Path)
    parser.add_argument("--gold-kind", choices=("annotation", "prediction"), default="annotation",
                        help="Use supporting_eids from annotations or predicted_eids from a model reference")
    parser.add_argument("--pred", required=True, type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--variants", type=Path)
    args = parser.parse_args()
    if bool(args.manifest) != bool(args.variants):
        parser.error("--manifest and --variants must be passed together")
    gold = index_rows(read_jsonl(args.gold))
    pred = index_rows(read_jsonl(args.pred))
    if not gold or gold.keys() != pred.keys():
        parser.error(f"Gold/prediction IDs must match and be nonempty; missing={sorted(gold.keys() - pred.keys())}, extra={sorted(pred.keys() - gold.keys())}")
    for row in gold.values():
        validate(args.gold_kind, row)
    if args.gold_kind == "prediction":
        gold = {ident: {**row, "supporting_eids": row["predicted_eids"]} for ident, row in gold.items()}
    for row in pred.values():
        validate("prediction", row)
    result = score(gold, pred)
    if args.manifest:
        manifest = index_rows(read_jsonl(args.manifest), "variant_instance_id")
        variants = index_rows(read_jsonl(args.variants))
        if not manifest or manifest.keys() != variants.keys():
            parser.error("Variant IDs must match a nonempty manifest")
        if any(not row["semantic_equivalence_checked"] for row in manifest.values()):
            parser.error("Variant equivalence checks are pending")
        for row in variants.values():
            validate("prediction", row)
        result["robustness"] = robustness(gold, pred, variants, manifest)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
