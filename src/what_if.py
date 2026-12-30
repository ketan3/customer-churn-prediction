import pandas as pd
import streamlit as st

from api.main import Scenario, simulate
from . import history


def render(customer):
    st.subheader("Compare a proposed plan")
    st.caption("Edit the starting account in Customer review. Tenure, total charges to date and services stay fixed.")
    a, b = st.columns(2)
    contract = a.selectbox("Proposed contract", ["Two year", "One year", "Month-to-month"],
                           key="proposal_contract")
    change = b.number_input("Monthly bill change", min_value=-float(customer.MonthlyCharges),
                            max_value=120.0 - customer.MonthlyCharges, value=0.0, step=1.0,
                            key=f"price_{customer.MonthlyCharges}")
    proposal = Scenario(customer=customer, contract=contract,
                        monthly_charges=min(120., max(0., customer.MonthlyCharges + change)))
    result = simulate(proposal)
    a, b, c = st.columns(3)
    a.metric("Current risk", f"{result['current']:.1%}")
    b.metric("Proposed risk", f"{result['proposed']:.1%}")
    c.metric("Difference", f"{result['change_pp']:+.2f} pp")
    st.dataframe(pd.DataFrame({
        "Plan": ["Current", "Proposed"],
        "Contract": [customer.Contract, contract],
        "Monthly bill": [customer.MonthlyCharges, proposal.monthly_charges],
        "Flagged for review": [result["current_review"], result["proposed_review"]],
    }), hide_index=True)
    st.caption(f"Review threshold {result['threshold']:.0%}. A difference in percentage points "
               "describes the model's estimate. It does not predict how many customers an offer will retain.")
    st.subheader("Saved comparisons")
    persistent = history.configured()
    if persistent:
        st.caption("PostgreSQL enabled. All users of this instance share saved summaries. Use sample data only.")
    else:
        st.caption("Session only. A new session starts empty. Save keeps the latest 50 comparisons.")
    key = "db_history" if persistent else "session_history"
    rows = st.session_state.get(key, [])
    save = st.button("Save comparison", key="save_comparison")
    refresh = persistent and st.button("Load recent comparisons")
    if save or refresh:
        entry = history.snapshot(proposal, result) if save else None
        try:
            rows = history.database(entry) if persistent else [entry, *rows][:50]
            st.session_state[key] = rows
            if save:
                st.success("Comparison saved.")
        except history.HistoryError:
            st.warning("Database unavailable. Save or refresh could not be confirmed. Showing the last loaded history.")
    if rows:
        table = pd.DataFrame(rows)
        st.dataframe(table, hide_index=True)
        st.download_button("Export comparisons", table.to_csv(index=False), "comparisons.csv", "text/csv")
