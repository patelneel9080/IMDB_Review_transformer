# IMDb Review Sentiment Analysis

[![Open the live Streamlit app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://imdbreviewtransformer.streamlit.app/)

An educational project exploring transformer models for movie-review
sentiment analysis. Use the hosted app to classify an individual review or
evaluate a pretrained model on the included IMDb sample. The Jupyter notebook
provides additional experiments with transformer architectures and inference.

**Live application:** <https://imdbreviewtransformer.streamlit.app/>

## What this project does

The Streamlit interface has two workflows:

1. **Analyze a review** — enter review text to receive a positive or negative
   prediction and the model's confidence for its predicted class.
2. **Evaluate the sample** — run predictions for the included reviews, compare
   them with their labels, inspect summary metrics and the confusion matrix,
   then download review-level results as a CSV.

The application performs inference with an existing model. It does not train
or fine-tune a model.

## Model

The app uses Hugging Face's
[`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english),
a DistilBERT sequence-classification model fine-tuned for binary sentiment
analysis.

The model is downloaded from Hugging Face on first use. An internet connection
is required for that initial download. Inference uses CUDA when a compatible
GPU is available; otherwise, it runs on CPU.

## Dataset

`imdb_200_reviews.csv` contains 200 reviews selected from the test split of the
[`stanfordnlp/imdb` dataset](https://huggingface.co/datasets/stanfordnlp/imdb).
The notebook creates this sample by shuffling the test split with seed `42`
and selecting 200 records.

| Column | Description |
| --- | --- |
| `text` | IMDb movie review text |
| `label` | Sentiment class: `0` = negative, `1` = positive |

The evaluation tab drops rows with missing values and requires labels to be
binary. The reported results measure the pretrained model's performance on
this small sample; they should not be treated as a definitive benchmark.

## Run locally

Python 3.10 or newer is recommended. Run the following commands from the
project directory.

### Windows (PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

### macOS and Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

Once Streamlit starts, open <http://localhost:8501> in your browser.

### GPU support

The app automatically selects CUDA when `torch.cuda.is_available()` is true
and falls back to CPU otherwise. The default PyTorch installation may not
include support for every GPU setup. For GPU inference, install the PyTorch
build appropriate for your CUDA version using the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/).

## Using the app

### Analyze a review

1. Open the **Analyze a review** tab.
2. Enter or paste a movie review.
3. Select **Analyze sentiment**.
4. Read the predicted sentiment and confidence.

Empty input is not sent to the model. Long reviews are truncated to the
model's 512-token input limit.

### Evaluate the sample

1. Open the **Evaluate IMDb sample** tab and check the sample's label counts.
2. Select **Run evaluation** to classify the reviews in batches.
3. Review the aggregate metrics, confusion matrix, and per-review predictions.
4. Select **Download evaluation results** to save
   `imdb_sentiment_results.csv`.

The app reports:

- **Accuracy** — share of all reviews classified correctly.
- **Precision** — share of predicted-positive reviews that are positive.
- **Recall** — share of actual-positive reviews classified as positive.
- **F1 score** — harmonic mean of precision and recall.
- **Confusion matrix** — counts of actual versus predicted positive and
  negative labels.

## Notebook

`opening_transformer.ipynb` contains the project's hands-on exploration of
transformers. It includes sentiment inference with DistilBERT, tokenization and
model configuration, attention-related examples, masked-language modeling,
GPT-2 text generation, T5 translation, and evaluation against the IMDb sample.

The notebook uses additional packages beyond the Streamlit app dependencies:
`datasets`, `matplotlib`, `seaborn`, and `scikit-learn`. Install these in the
active environment before running notebook cells that require them.

## Repository contents

| File | Description |
| --- | --- |
| `streamlit_app.py` | Streamlit user interface and sentiment evaluation logic |
| `imdb_200_reviews.csv` | 200 labeled IMDb reviews used by the app |
| `opening_transformer.ipynb` | Notebook experiments and analysis |
| `requirements.txt` | Dependencies required to run the Streamlit app |
| `README.md` | Project overview and usage guide |

## Troubleshooting

- **Model download fails:** confirm the machine can reach Hugging Face and try
  again. The model files are cached after a successful download.
- **Inference is slow:** CPU inference can take longer, especially for the
  complete sample. Use a supported CUDA-enabled PyTorch build if available.
- **Dataset error:** make sure `imdb_200_reviews.csv` is in the same directory
  as `streamlit_app.py` and contains the `text` and `label` columns.
- **Port 8501 is already in use:** start Streamlit on another port, for example
  `streamlit run streamlit_app.py --server.port 8502`.

## Limitations

Sentiment predictions can be wrong. The model may not reliably interpret
sarcasm, mixed opinions, or context-specific language, and its general-purpose
sentiment labels may not match every reviewer's interpretation. This project
is intended for education and demonstration, not high-stakes decisions.
