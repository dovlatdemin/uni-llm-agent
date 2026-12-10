from src.model import VERIFY
from src.validation import check_evidence


def predict(model, instance, blocks):
    prediction, trace = model.predict(VERIFY, instance, blocks)
    check_evidence(prediction["predicted_eids"], {block["bid"] for block in blocks})
    return prediction, {"verification": prediction, "model_calls": [trace]}
