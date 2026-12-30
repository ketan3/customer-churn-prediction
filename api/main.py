from typing import Literal
from fastapi import FastAPI, Body
from pydantic import BaseModel, ConfigDict, Field, model_validator
from src.retention import explain
from src.predict import read_model, score

app = FastAPI(title="Telco churn scoring", version="1.0")
Addon = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    tenure: int = Field(ge=0, le=72)
    MonthlyCharges: float = Field(ge=0, le=120)
    TotalCharges: float = Field(ge=0, le=9000)
    Contract: Literal["Month-to-month", "One year", "Two year"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    PaymentMethod: Literal["Bank transfer (automatic)", "Credit card (automatic)", "Electronic check", "Mailed check"]
    PaperlessBilling: Literal["Yes", "No"]
    TechSupport: Addon
    OnlineSecurity: Addon

    @model_validator(mode="after")
    def check_services(self):
        for service in (self.TechSupport, self.OnlineSecurity):
            if (self.InternetService == "No") != (service == "No internet service"):
                raise ValueError("Internet service and add-ons disagree")
        return self


@app.get("/health")
def health():
    return {"ready": bool(read_model())}


@app.post("/predict")
def predict(customer: Customer):
    return score(customer.model_dump())



@app.post("/predict/batch")
def predict_batch(customers: list[Customer] = Body(min_length=1, max_length=10_000)):
    """Return scores in input order. Record numbers start at one."""
    return [dict(record=i, **predict(customer)) for i, customer in enumerate(customers, 1)]


@app.post("/explain")
def explain_customer(customer: Customer):
    return explain(customer.model_dump())



class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    customer: Customer
    contract: Literal["Month-to-month", "One year", "Two year"]
    monthly_charges: float = Field(ge=0, le=120)


@app.post("/simulate")
def simulate(scenario: Scenario):
    """Rescore a proposed plan, keeping historical charges and all other fields fixed."""
    row = scenario.customer.model_dump()
    proposed = dict(row, Contract=scenario.contract, MonthlyCharges=scenario.monthly_charges)
    before, after = score(row), score(proposed)
    return dict(current=before["probability"], proposed=after["probability"],
                change_pp=100 * (after["probability"] - before["probability"]),
                current_review=before["review"], proposed_review=after["review"],
                threshold=before["threshold"],
                monthly_change=scenario.monthly_charges - row["MonthlyCharges"])
