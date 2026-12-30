"""Explain the additive logistic model relative to the training population."""
import httpx
from .predict import read_model, score

LABELS = {
    "tenure": "Time as a customer", "MonthlyCharges": "Monthly charges",
    "TotalCharges": "Total charges", "Contract": "Contract",
    "InternetService": "Internet service", "PaymentMethod": "Payment method",
    "PaperlessBilling": "Paperless billing", "TechSupport": "Technical support",
    "OnlineSecurity": "Online security",
}


def explain(row):
    model = read_model()
    result = score(row, model)
    # Numeric terms already have zero training mean after standardization.
    means = {k: sum(weight * model["frequencies"][k][level]
                    for level, weight in weights.items())
             for k, weights in model["categories"].items()}
    values = {k: effect - means.get(k, 0.0) for k, effect in result["contributions"].items()}
    ordered = dict(sorted(values.items(), key=lambda pair: -abs(pair[1])))
    return dict(result, base_log_odds=model["intercept"] + sum(means.values()),
                shap_log_odds=ordered, actions=actions(row, ordered, result["review"]))


def actions(row, effects, review):
    if not review:
        return ["Below the review threshold. Continue routine service."]
    prompts = {
        "tenure": "Ask whether setup went smoothly and offer help with any unresolved issues.",
        "MonthlyCharges": "Review the bill together and check whether the plan fits current usage.",
        "Contract": "Ask how much flexibility matters before comparing available contract terms.",
        "InternetService": "Ask about connection quality and check for unresolved faults.",
        "PaymentMethod": "Check for payment difficulties and explain available payment options.",
        "PaperlessBilling": "Confirm the customer can access and understand recent bills.",
        "TechSupport": "Ask about technical problems and explain available support channels.",
        "OnlineSecurity": "Ask about account security concerns and explain existing protections.",
    }
    if row["tenure"] > 6:
        prompts["tenure"] = "Ask how the service has met expectations so far."
    if row["InternetService"] == "No":
        for key in ("InternetService", "TechSupport", "OnlineSecurity"):
            del prompts[key]
    tips = [prompts[k] for k, v in effects.items() if v > 0 and k in prompts]
    return tips[:3] or ["Ask what could improve the customer's experience."]


def draft(actions):
    """Only send predefined prompts to a local Ollama instance."""
    payload = dict(model="qwen3:4b", stream=False, think=False,
                   options={"temperature": 0, "num_predict": 100},
                   prompt="Write one friendly customer service opening question under 30 words. "
                          "No offers, promises, statistics or explanations. Use this guidance: "
                          + actions[0])
    response = httpx.post("http://127.0.0.1:11434/api/generate", json=payload,
                          timeout=httpx.Timeout(60, connect=3), trust_env=False)
    response.raise_for_status()
    data = response.json()
    message = data.get("response") if isinstance(data, dict) else None
    if not isinstance(message, str) or not message.strip() or data.get("done_reason") == "length":
        raise ValueError("Incomplete draft")
    return message.strip()
