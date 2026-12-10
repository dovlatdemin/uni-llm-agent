"""Generate draft variants; equivalence is reviewed by the team before scoring."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.paper_loader import paper_for
from src.validation import ROOT, index_rows, read_jsonl, write_jsonl

PARAPHRASES = {
    "P023_c01": "For each of the five models evaluated on D-GARA-152, introducing interruptions reduces the task success rate.",
    "P023_c02": "Gemini2.5-flash, when given screenshots and XML, succeeds on 80.26% of tasks without interruption and 68.42% with interruption.",
    "P023_c03": "For both AgentCPM-GUI-8B and Qwen2.5-VL-7B, dual-button interruptions yield higher robust success rates than single-button interruptions.",
    "P023_c04": "Table 1 places UI-TARS-1.5-72B and AgentCPM-GUI-8B at the bottom of the model ranking by robust success rate under interruptions.",
    "P050_c01": "For the same four open-source models on ARC-Challenge, switching the evaluator from the heuristic to an LLM judge increases mean across-template Spearman rank correlation from roughly 0.30 to 0.92.",
    "P050_c02": "Across twelve SimpleQA templates, the average Spearman correlation of the rankings obtained with an LLM judge is 0.8121.",
    "P050_c03": "The ARC-Challenge rankings across templates have an average Spearman correlation greater than 0.95 whether GPT or Gemini judges the answers.",
    "P050_c04": "When human judgments are pooled over the six benchmarks, correctness is the same under each of the twelve templates for 73% of the sampled questions.",
}


def main():
    directory = ROOT / "data/robustness"
    manifest_path = directory / "manifest.jsonl"
    existing = index_rows(read_jsonl(manifest_path), "variant_instance_id")
    if any(row["semantic_equivalence_checked"] for row in existing.values()):
        raise SystemExit("The manifest contains reviewed variants. Keep those reviewed files for scoring.")
    inputs = index_rows(read_jsonl(ROOT / "data/submission/inputs.jsonl"))
    variants, manifest = [], []
    formatted = {}
    for ident, text in PARAPHRASES.items():
        row = inputs[ident]
        paper_id = row["paper_id"]
        if paper_id not in formatted:
            paper = paper_for(row)
            target = directory / "papers" / f"{paper_id}_formatted.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            blocks = [{**block, "text": re.sub(r"[ \t]+", "  ", block["text"])}
                      for block in paper["blocks"]]
            target.write_text(json.dumps({**paper, "blocks": blocks}, ensure_ascii=False, indent=2)
                              + "\n", encoding="utf-8")
            formatted[paper_id] = str(target.relative_to(ROOT))
        for transformation, update in (
            ("claim_paraphrase", {"claim": {**row["claim"], "text": text}}),
            ("article_format", {"article_path": formatted[paper_id]}),
        ):
            variant_id = f"{ident}__{transformation}"
            variants.append({**row, **update, "instance_id": variant_id})
            manifest.append({"source_instance_id": ident, "variant_instance_id": variant_id,
                             "transformation": transformation, "semantic_equivalence_checked": False,
                             "checked_by": None})
    write_jsonl(directory / "inputs.jsonl", variants)
    write_jsonl(manifest_path, manifest)
    print(f"{len(variants)} draft variants over {len(PARAPHRASES)} claims")


if __name__ == "__main__":
    main()
