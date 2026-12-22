from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import pipeline


MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
DATA_PATH = Path(__file__).parent / "imdb_200_reviews.csv"

st.set_page_config(
    page_title="IMDb Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the DistilBERT model...")
def load_classifier():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "sentiment-analysis",
        model=MODEL_NAME,
        device=device,
    )


def load_reviews() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    reviews = pd.read_csv(DATA_PATH)
    required_columns = {"text", "label"}
    missing_columns = required_columns.difference(reviews.columns)
    if missing_columns:
        raise ValueError(
            "Dataset must contain 'text' and 'label' columns; missing: "
            + ", ".join(sorted(missing_columns))
        )

    reviews = reviews.loc[:, ["text", "label"]].dropna()
    reviews["text"] = reviews["text"].astype(str)
    reviews["label"] = pd.to_numeric(reviews["label"], errors="raise").astype(int)
    if not reviews["label"].isin([0, 1]).all():
        raise ValueError("Dataset labels must be 0 (negative) or 1 (positive).")
    return reviews.reset_index(drop=True)


def calculate_metrics(actual: list[int], predicted: list[int]):
    true_positive = sum(a == 1 and p == 1 for a, p in zip(actual, predicted))
    true_negative = sum(a == 0 and p == 0 for a, p in zip(actual, predicted))
    false_positive = sum(a == 0 and p == 1 for a, p in zip(actual, predicted))
    false_negative = sum(a == 1 and p == 0 for a, p in zip(actual, predicted))

    accuracy = (true_positive + true_negative) / len(actual) if actual else 0.0
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    confusion = pd.DataFrame(
        [[true_negative, false_positive], [false_negative, true_positive]],
        index=["Actual negative", "Actual positive"],
        columns=["Predicted negative", "Predicted positive"],
    )
    return accuracy, precision, recall, f1, confusion


st.title("🎬 IMDb Sentiment Analyzer")
st.caption(
    "Explore review sentiment with the DistilBERT SST-2 model and evaluate it "
    "against the included IMDb sample."
)

with st.sidebar:
    st.subheader("Model")
    st.write("**DistilBERT (SST-2)**")
    st.caption("Model: `distilbert-base-uncased-finetuned-sst-2-english`")
    st.caption("The model is downloaded from Hugging Face the first time it is used.")
    st.divider()
    st.write("**Dataset**")
    st.write("`imdb_200_reviews.csv`")

single_tab, evaluation_tab = st.tabs(["Analyze a review", "Evaluate IMDb sample"])

with single_tab:
    st.subheader("Try a review")
    review_text = st.text_area(
        "Enter a movie review",
        placeholder="The story was moving, the acting was excellent...",
        height=180,
    )
    if st.button("Analyze sentiment", type="primary", key="analyze_review"):
        if not review_text.strip():
            st.warning("Enter a review before analyzing.")
        else:
            classifier = load_classifier()
            result = classifier(review_text, truncation=True, max_length=512)[0]
            positive = result["label"] == "POSITIVE"
            score = float(result["score"])
            st.metric("Sentiment", "Positive" if positive else "Negative")
            st.progress(score, text=f"Model confidence: {score:.1%}")

with evaluation_tab:
    st.subheader("Evaluate on the included IMDb sample")
    try:
        reviews = load_reviews()
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        st.error(f"Could not load the IMDb dataset: {error}")
    else:
        positive_count = int((reviews["label"] == 1).sum())
        negative_count = len(reviews) - positive_count
        col1, col2, col3 = st.columns(3)
        col1.metric("Reviews", len(reviews))
        col2.metric("Positive labels", positive_count)
        col3.metric("Negative labels", negative_count)

        if st.button("Run evaluation", type="primary", key="evaluate_dataset"):
            classifier = load_classifier()
            with st.spinner(f"Analyzing {len(reviews)} reviews..."):
                results = classifier(
                    reviews["text"].tolist(),
                    truncation=True,
                    max_length=512,
                    batch_size=16,
                )
            predicted = [
                1 if result["label"] == "POSITIVE" else 0 for result in results
            ]
            actual = reviews["label"].tolist()
            accuracy, precision, recall, f1, confusion = calculate_metrics(
                actual, predicted
            )

            metric_cols = st.columns(4)
            metric_cols[0].metric("Accuracy", f"{accuracy:.1%}")
            metric_cols[1].metric("Precision", f"{precision:.1%}")
            metric_cols[2].metric("Recall", f"{recall:.1%}")
            metric_cols[3].metric("F1 score", f"{f1:.1%}")

            st.subheader("Confusion matrix")
            st.dataframe(confusion, use_container_width=True)

            output = reviews.copy()
            output["predicted_label"] = predicted
            output["prediction"] = output["predicted_label"].map(
                {0: "Negative", 1: "Positive"}
            )
            output["correct"] = output["label"] == output["predicted_label"]
            output["actual_sentiment"] = output["label"].map(
                {0: "Negative", 1: "Positive"}
            )
            st.subheader("Review-level results")
            st.dataframe(
                output[
                    ["text", "actual_sentiment", "prediction", "correct"]
                ],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                "Download evaluation results",
                data=output.to_csv(index=False).encode("utf-8"),
                file_name="imdb_sentiment_results.csv",
                mime="text/csv",
            )
