# RNN and LSTM for SMS Spam Classification

A PyTorch project comparing a vanilla Recurrent Neural Network (RNN) and a Long Short Term Memory (LSTM) network on binary SMS spam classification.

Messages are classified as `ham` (legitimate, label 0) or `spam` (unwanted, label 1).

## Project workflow

The notebook covers:

1. Loading and inspecting the SMS Spam Collection dataset.
2. Cleaning messages, removing empty entries and duplicates, and encoding labels.
3. Tokenizing text and building a vocabulary from the training split.
4. Converting messages to token sequences and preparing padded batches.
5. Implementing RNN and LSTM classifiers with PyTorch.
6. Training both models.
7. Evaluating and comparing accuracy, precision, recall, and F1 score.

## Repository contents

- `RNN_LSTM_Text_Classification.ipynb`: Main notebook with preprocessing, model implementation, training, and evaluation.
- `requirements.txt`: Python dependencies.
- `.gitignore`: Excludes local datasets, environments, and generated files.

## Dataset

This project uses the **SMS Spam Collection** dataset.

- [Kaggle dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
- [Original UCI dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

Download `spam.csv` and place it in the same directory as the notebook. The notebook reads it with Pandas using `encoding="latin-1"`.

The dataset is not included in this repository.

## Setup and execution

Python 3.10 or newer is recommended.

Clone the repository:

```bash
git clone https://github.com/mbnshd2000/rnn-lstm-text-classification.git
cd rnn-lstm-text-classification
```

Create and activate a virtual environment.

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Download `spam.csv` from Kaggle or UCI and place it beside the notebook. Then launch Jupyter:

```bash
jupyter notebook
```

Open `RNN_LSTM_Text_Classification.ipynb` and run the cells in order.

## Evaluation

The notebook calculates accuracy, precision, recall, and F1 score for model evaluation. Run it in your environment to obtain the results. This README does not claim benchmark scores.

## Implementation notes

- The vocabulary is built using training data only to reduce data leakage.
- Duplicate message texts are removed before splitting the data.
- PyTorch can run on CPU. A compatible GPU is optional.
- Results may vary with the data split and training configuration.

## License

No license has been specified. Standard copyright restrictions apply, and reuse is not automatically permitted.
