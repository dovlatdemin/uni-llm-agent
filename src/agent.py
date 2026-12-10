from src import baseline
from src.model import CRITIQUE
from src.validation import check_evidence


def predict(model, instance, blocks):
    draft, trace = baseline.predict(model, instance, blocks)
    final, call = model.predict(CRITIQUE, instance, blocks, draft)
    check_evidence(final["predicted_eids"], set(draft["predicted_eids"]))
    trace["self_check"] = {
        "prediction": final,
        "removed_eids": sorted(set(draft["predicted_eids"]) - set(final["predicted_eids"])),
        "verdict_changed": draft["verdict"] != final["verdict"],
        "reason": final["rationale_short"],
    }
    trace["model_calls"].append(call)
    return final, trace
