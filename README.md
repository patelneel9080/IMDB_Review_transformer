# IMDb Review Sentiment Analysis

An educational project exploring transformer models through IMDb movie
reviews. It includes a Jupyter notebook with model experiments and a Streamlit
application for interactive sentiment predictions and evaluation.

## Features

- Classify a movie review as positive or negative.
- Evaluate the pretrained classifier on the included 200-review sample.
- Review accuracy, precision, recall, F1 score, and a confusion matrix.
- Inspect predictions alongside the actual labels and download the results as
  a CSV file.
- Explore transformer concepts and additional model examples in the notebook.

## Model and data

The application uses Hugging Face's
[`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)
sequence-classification model. It is pretrained and fine-tuned for binary
sentiment classification; this project does not train or fine-tune the model.

`imdb_200_reviews.csv` contains 200 IMDb test-split reviews sampled from
[`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb). The
dataset has two columns:

| Column | Description |
| --- | --- |
| `text` | Movie review text |
| `label` | Sentiment label: `0` negative, `1` positive |

## Quick start

Use Python 3.9 or newer. From the project directory, create and activate a
virtual environment, install the dependencies, and start the app:

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app is then available at `http://localhost:8501`.

### First run and hardware

On first use, Transformers downloads the model from Hugging Face; an internet
connection is required. The app uses CUDA when a compatible GPU is available
and otherwise runs inference on the CPU. CPU inference works without additional
configuration but may take longer.

## Project structure

| File | Purpose |
| --- | --- |
| `streamlit_app.py` | Interactive review analysis and dataset evaluation |
| `imdb_200_reviews.csv` | Labeled IMDb review sample used by the app |
| `opening_transformer.ipynb` | Notebook experiments with transformer models and sentiment evaluation |
| `requirements.txt` | Python dependencies for the Streamlit app |

The notebook also uses `datasets`, `matplotlib`, `seaborn`, and
`scikit-learn`, which are not required to run the Streamlit app.

## Notes

This application is intended for learning and demonstration. Model predictions
can be incorrect, and the SST-2 model may not capture every nuance, sarcasm, or
context in movie reviews.
