import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Transaction Monitor", layout="wide")

APP_DIR = Path(__file__).resolve().parent

INPUT_RULES = {
    "amount": "a finite, nonnegative amount",
    "customer_typical_amount": "a finite amount greater than zero",
    "transactions_last_hour": "a nonnegative whole number",
    "minutes_since_previous": "a finite, nonnegative number",
    "account_age_days": "a nonnegative whole number",
}


@st.cache_resource
def load_model():
    return joblib.load(APP_DIR / "model.joblib")


bundle = load_model()
model = bundle["model"]
history_scores = bundle["history_scores"]
features = bundle["features"]


def score_transaction(amount, typical, last_hour, gap, age):
    """Build the same five features used to train the existing model."""
    row = pd.DataFrame(
        [
            {
                "log_amount": np.log1p(amount),
                "amount_ratio": amount / typical,
                "transactions_last_hour": last_hour,
                "log_gap": np.log1p(gap),
                "log_age": np.log1p(age),
            }
        ]
    )[features]
    return float(-model.score_samples(row)[0])


def make_demo_stream(stream, scenario):
    """Use the supplied data or create a repeatable failure scenario."""
    if scenario == "Supplied transactions":
        return stream

    demo = stream.head(30).copy()

    if scenario == "Invalid transaction":
        demo.loc[demo.index[0], "customer_typical_amount"] = 0
        return demo

    surge = pd.DataFrame(
        {
            "transaction_id": [f"DEMO-{i:02d}" for i in range(1, 21)],
            "amount": 2000.0,
            "customer_typical_amount": 40.0,
            "transactions_last_hour": 9,
            "minutes_since_previous": 120.0,
            "account_age_days": 700,
            "needs_review": 1,
        }
    )
    return pd.concat(
        [demo, surge.reindex(columns=demo.columns)],
        ignore_index=True,
    )


def validate_stream(stream):
    """Return a validated copy and an explanation if any input is invalid."""
    required_columns = {"transaction_id", *INPUT_RULES}
    missing = required_columns.difference(stream.columns)

    if missing:
        return None, f"Missing required columns: {', '.join(sorted(missing))}."

    if stream.empty:
        return None, "The transaction file contains no rows."

    stream = stream.copy()
    invalid_ids = stream["transaction_id"].fillna("").str.strip().eq("")

    if invalid_ids.any():
        row_number = int(invalid_ids.to_numpy().nonzero()[0][0]) + 1
        return None, f"Data row {row_number} is missing a transaction ID."

    for field, expected in INPUT_RULES.items():
        values = pd.to_numeric(stream[field], errors="coerce")
        invalid = ~np.isfinite(values) | (values < 0)

        if field == "customer_typical_amount":
            invalid |= values == 0

        if field in ("transactions_last_hour", "account_age_days"):
            invalid |= values != np.floor(values)

        if field == "transactions_last_hour":
            invalid |= values > np.finfo(np.float32).max

        if invalid.any():
            transaction_id = stream.loc[invalid, "transaction_id"].iloc[0]
            message = (
                f"Transaction {transaction_id} has an invalid "
                f"`{field}`. Expected {expected}."
            )
            return None, message

        stream[field] = values

    with np.errstate(over="ignore"):
        amount_ratio = stream["amount"] / stream["customer_typical_amount"]

    invalid_ratio = ~np.isfinite(amount_ratio) | (
        amount_ratio > np.finfo(np.float32).max
    )

    if invalid_ratio.any():
        transaction_id = stream.loc[invalid_ratio, "transaction_id"].iloc[0]
        return None, (
            f"Transaction {transaction_id} has an amount ratio outside "
            "the model's numeric range. Check the amount and typical amount."
        )

    return stream, None


def load_stream(scenario):
    """Read the CSV and check all inputs before scoring starts."""
    try:
        stream = pd.read_csv(
            APP_DIR / "new_transactions.csv",
            dtype={"transaction_id": str},
        )
    except (OSError, ValueError):
        return None, "The app could not read `new_transactions.csv`."

    stream, problem = validate_stream(stream)
    if problem or scenario == "Supplied transactions":
        return stream, problem

    return validate_stream(make_demo_stream(stream, scenario))


st.title("Transaction Monitor")
st.write(
    "Isolation Forest scores how unusual each transaction is. "
    "Transactions with scores above the cutoff are sent to review."
)

review_target = st.sidebar.slider(
    "Historical review target (%)",
    min_value=1,
    max_value=10,
    value=4,
)
cutoff = np.percentile(history_scores, 100 - review_target)

st.sidebar.write(f"Score cutoff: **{cutoff:.3f}**")
st.sidebar.caption(
    f"The cutoff marks the top {review_target}% of historical scores. "
    "The share flagged in a new batch can vary."
)

manual_tab, stream_tab = st.tabs(["Check one transaction", "Live stream"])

with manual_tab:
    left, right = st.columns(2)
    amount = left.number_input("Amount ($)", min_value=1.0, value=60.0)
    typical = left.number_input(
        "Customer's typical amount ($)", min_value=1.0, value=50.0
    )
    last_hour = left.number_input(
        "Transactions in the last hour", min_value=0, value=1
    )
    gap = right.number_input(
        "Minutes since previous transaction", min_value=0.0, value=120.0
    )
    age = right.number_input("Account age (days)", min_value=0, value=700)

    if st.button("Score this transaction"):
        score = score_transaction(amount, typical, last_hour, gap, age)
        details = f"(score {score:.3f}, cutoff {cutoff:.3f})"

        if score > cutoff:
            st.error(f"REVIEW {details}")
        else:
            st.success(f"OK {details}")

        historical_percentile = (history_scores < score).mean() * 100
        st.write(
            f"This is more unusual than {historical_percentile:.0f}% "
            "of past transactions."
        )

with stream_tab:
    st.write("Replay a batch of transactions one at a time.")

    scenario = st.selectbox(
        "Stream data",
        ["Supplied transactions", "Invalid transaction", "Review queue surge"],
    )
    speed = st.select_slider(
        "Speed", options=["Slow", "Medium", "Fast"], value="Medium"
    )
    pause = {"Slow": 0.5, "Medium": 0.15, "Fast": 0.02}[speed]

    if st.button("Start the stream"):
        stream, problem = load_stream(scenario)

        # Protection 1: Block invalid input before producing any scores.
        if problem:
            next_step = (
                "Correct the source row or restore a readable "
                "`new_transactions.csv`, then restart the stream."
            )
            if scenario != "Supplied transactions":
                next_step += " To exit the demo, select Supplied transactions."

            st.error(
                f"Stream blocked. {problem} No transactions were scored. "
                f"{next_step}"
            )
            st.stop()

        latest = st.empty()
        counts = st.empty()
        st.subheader("Sent to review")
        queue = st.empty()
        flagged = []
        hits = 0

        has_answer_key = (
            "needs_review" in stream.columns
            and stream["needs_review"].isin([0, 1]).all()
        )

        for received, transaction in enumerate(
            stream.itertuples(index=False), start=1
        ):
            score = score_transaction(
                transaction.amount,
                transaction.customer_typical_amount,
                transaction.transactions_last_hour,
                transaction.minutes_since_previous,
                transaction.account_age_days,
            )
            message = (
                f"{transaction.transaction_id}: "
                f"\${transaction.amount:,.2f} · score {score:.3f}"
            )

            if score > cutoff:
                if has_answer_key:
                    hits += int(transaction.needs_review)

                flagged.append(
                    {
                        "Transaction ID": transaction.transaction_id,
                        "Amount": transaction.amount,
                        "Typical amount": transaction.customer_typical_amount,
                        "Transactions in last hour": transaction.transactions_last_hour,
                        "Score": score,
                    }
                )
                latest.error(f"{message} · REVIEW")

                review_table = pd.DataFrame(flagged).sort_values(
                    "Score", ascending=False, kind="stable"
                )
                queue.dataframe(
                    review_table,
                    hide_index=True,
                    column_config={
                        "Score": st.column_config.NumberColumn(format="%.3f")
                    },
                )
            else:
                latest.info(f"{message} · OK")

            counts.write(
                f"Received **{received}** of {len(stream)}. "
                f"Sent to review: **{len(flagged)}**."
            )
            time.sleep(pause)

        # Protection 2: Warn when the observed review rate exceeds the target.
        observed_rate = len(flagged) / len(stream) * 100
        summary = (
            f"Scored {len(stream)} transactions. "
            f"{len(flagged)} sent to review ({observed_rate:.1f}%)."
        )

        if observed_rate > review_target:
            st.warning(
                f"{summary} The observed review rate exceeded the "
                f"{review_target}% historical target. Keep all flagged cases "
                "in the queue, review the highest scores first, and notify "
                "the review lead to check staffing and investigate the increase."
            )
        else:
            st.success(summary)

        if has_answer_key:
            total_needing_review = int(stream["needs_review"].sum())
            st.write(
                f"The answer key marks {hits} of the {len(flagged)} flagged "
                f"transactions as needing review. Across the full stream, "
                f"{total_needing_review} transactions needed review."
            )
