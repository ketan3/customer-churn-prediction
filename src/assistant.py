"""Evidence-first writing and deterministic questions about the active batch."""
import os
import re
from decimal import Decimal
import httpx

from .retention import LABELS

MODES = ("Risk explanation", "Retention strategy", "Email draft", "Call script",
         "Executive summary", "Ask the batch")
LOCAL = "Local Qwen"
CLOUD = "Cloud"
OFFLINE = "Offline"


def account_notes(row, out):
    lines = []
    for key, impact in list(out["shap_log_odds"].items())[:3]:
        if abs(impact) < 1e-10:
            continue
        direction = "raises" if impact > 0 else "lowers"
        lines.append(f"{LABELS[key]} ({row[key]}) {direction} the model score.")
    status = "Flagged for review" if out["review"] else "Below the review threshold"
    risk = (f"{status} at {out['probability']:.1%} estimated risk. "
            f"The review threshold is {out['threshold']:.0%}.\n" + "\n".join(lines)
            + "\nThese are associations, not evidence of cause.")
    plan = "\n".join(f"{i}. {a}" for i, a in enumerate(out["actions"], 1))
    topic = "your experience with the service"
    if out["review"]:
        topics = {"Contract": "how well your current plan fits your needs",
                  "MonthlyCharges": "whether your latest bill was clear",
                  "InternetService": "how reliable your connection has been",
                  "TechSupport": "any unresolved support requests",
                  "OnlineSecurity": "your questions about account security",
                  "PaymentMethod": "whether payments have been going smoothly",
                  "PaperlessBilling": "how easy it is to access your bills"}
        if row["tenure"] <= 6:
            topics["tenure"] = "how setup went"
        for key, value in out["shap_log_odds"].items():
            if key in topics and value > 0:
                topic = topics[key]
                break
    email = (f"Subject: How is your service going?\n\nHello,\n\nWe'd like to hear about {topic}. "
             "Is there anything we could help you with? Reply whenever convenient.\n\nCustomer care")
    call = (f"Opening · Hi, this is customer care. Is now a good time to talk about {topic}?\n\n"
            "Listen · What has worked well, and what could we improve?\n\n"
            "Close · Let me confirm what I heard and agree on the next step with you.")
    return dict(zip(MODES[:4], [risk, plan, email, call]))


def summary(batch):
    flags = batch[batch.Review]
    return (f"{len(batch):,} accounts scored. {len(flags):,} flagged for review "
            f"({len(flags)/len(batch):.1%}). Mean estimated risk is {batch.Probability.mean():.1%}. "
            f"Flagged accounts represent {flags['Monthly charges'].sum():,.2f} in monthly bills. "
            "Billed amounts are not expected losses.")


def answer(batch, question, budget, cost):
    q = question.lower()
    flags = batch[batch.Review].sort_values("Probability", ascending=False, kind="stable")
    if re.search(r"budget|prioriti[sz]|afford|contact first|call first|reach out|top \d+", q):
        amount = re.search(r"(?:budget(?: of| is)?\s*[:=]?\s*|[₹$]|inr\s*)([\d,]+(?:\.\d+)?)", q)
        if amount and (len(amount[1]) > 18 or not amount[1][0].isdigit()
                       or re.match(r"[a-z]", q[amount.end():])):
            return "Use a full numeric budget, for example 50000, or set it in the budget field."
        if amount:
            budget = Decimal(amount[1].replace(",", ""))
        limit = re.search(r"top (\d+)", q)
        affordable = int(Decimal(str(budget)) / Decimal(str(cost))) if cost else len(flags)
        chosen = flags.head(min(int(limit[1]) if limit else len(flags), affordable))
        numbers = ", ".join(map(str, chosen.Record.head(10))) or "none"
        return (f"With {budget:,.2f} available at {cost:,.2f} per contact, prioritize {len(chosen):,} "
                f"of {len(flags):,} flagged accounts by descending risk. Cost {len(chosen)*cost:,.2f}. "
                f"First record numbers (up to 10): {numbers}.")
    if "contract" in q or "segment" in q:
        grouped = batch.groupby("Contract").Probability.agg(["mean", "size"]).sort_values(
            "mean", ascending=False)
        return "Mean estimated risk by contract\n" + "\n".join(
            f"{name}: {r['mean']:.1%} ({int(r['size'])} accounts)" for name, r in grouped.iterrows())
    if any(w in q for w in ("highest risk", "riskiest", "most likely")):
        top = batch.sort_values("Probability", ascending=False, kind="stable").iloc[0]
        return f"Record {int(top.Record)} has the highest estimated risk at {top.Probability:.1%}."
    if any(w in q for w in ("summary", "overview", "flag", "high risk", "average risk",
                             "mean risk", "monthly", "how many", "revenue at risk")):
        return summary(batch)
    return None


def cloud_ready():
    return (os.getenv("RETENTION_CHAT_URL", "").startswith("https://")
            and bool(os.getenv("RETENTION_CHAT_MODEL")) and bool(os.getenv("RETENTION_CHAT_KEY")))


def generate(mode, evidence, provider):
    instructions = {
        MODES[0]: "Explain the estimated risk in plain English. Preserve directions and uncertainty.",
        MODES[1]: "Turn these steps into a short prioritized plan with one follow-up question.",
        MODES[2]: "Write a courteous customer email with subject line. Never mention scoring or churn.",
        MODES[3]: "Write an agent call script with an opening, discovery question and close. No risk scores.",
        MODES[4]: "Summarize the batch for a manager. Distinguish billed amounts from losses.",
        MODES[5]: "Explain this calculated result to a manager in two sentences.",
    }
    prompt = (instructions[mode] + " Use only the supplied facts. No new figures, offers, promises, "
              "causal claims or personal details. Under 100 words. Plain text only.\n" + evidence)
    timeout = httpx.Timeout(180, connect=4)
    if provider == LOCAL:
        response = httpx.post("http://127.0.0.1:11434/api/generate", trust_env=False,
                              timeout=timeout, json=dict(model="qwen3:4b", stream=False,
                              think=False, prompt=prompt, options=dict(temperature=0, num_predict=320)))
    elif provider == CLOUD and cloud_ready():
        response = httpx.post(os.environ["RETENTION_CHAT_URL"], timeout=timeout, trust_env=False,
                              headers={"Authorization": "Bearer " + os.environ["RETENTION_CHAT_KEY"]},
                              json=dict(model=os.environ["RETENTION_CHAT_MODEL"],
                                        messages=[dict(role="user", content=prompt)]))
    else:
        raise ValueError("Provider unavailable")
    response.raise_for_status()
    data = response.json()
    try:
        if provider == LOCAL:
            text, reason = data["response"], data.get("done_reason")
        else:
            choice = data["choices"][0]
            text, reason = choice["message"]["content"], choice.get("finish_reason")
    except (IndexError, KeyError, TypeError) as exc:
        raise ValueError("Unexpected provider response") from exc
    if not isinstance(text, str) or not text.strip() or reason == "length" or "<think>" in text:
        raise ValueError("Incomplete draft")
    return text.strip()
