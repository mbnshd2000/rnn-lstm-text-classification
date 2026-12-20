# RNN and LSTM for SMS Spam Classification

A PyTorch learning project and hands on exercise comparing a vanilla Recurrent Neural Network (RNN) with a Long Short Term Memory (LSTM) network for binary SMS spam classification.

Messages are classified as `ham` (legitimate, label 0) or `spam` (unwanted, label 1).

## Start here

This repository contains two complementary resources:

| Resource | Purpose |
| --- | --- |
| [EXERCISE.md](EXERCISE.md) | Question sheet with point allocations, instructions, and TODO code skeletons. Use this to complete the assignment. |
| [RNN_LSTM_Text_Classification.ipynb](RNN_LSTM_Text_Classification.ipynb) | Completed solution notebook with the preprocessing, RNN and LSTM implementations, training, and evaluation. Use it to review or compare your implementation. |

The exercise is organized into four sections: data loading and cleaning, text tokenization and vocabulary construction, RNN and LSTM model implementation, and training and evaluation. It contains eight graded questions worth 80 points in total.

## Project workflow

The exercise and solution cover:

1. Loading and inspecting the SMS Spam Collection dataset.
2. Cleaning messages, removing empty entries and duplicates, and encoding labels.
3. Tokenizing text and building a vocabulary from the training split.
4. Converting messages to token sequences and preparing padded batches.
5. Implementing RNN and LSTM classifiers with PyTorch.
6. Training both models.
7. Evaluating and comparing accuracy, precision, recall, and F1 score.

## Repository contents

- `EXERCISE.md`: Assignment questions, point allocations, and TODO code skeletons.
- `RNN_LSTM_Text_Classification.ipynb`: Completed Jupyter notebook solution.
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

Open the completed solution notebook to run the full workflow. The exercise document can be used independently as the assignment brief and TODO reference.

## Evaluation

The notebook calculates accuracy, precision, recall, and F1 score. Run it in your environment to obtain the results. This README does not claim benchmark scores.

## Implementation notes

- The vocabulary is built using training data only to reduce data leakage.
- Duplicate message texts are removed before splitting the data.
- PyTorch can run on CPU. A compatible GPU is optional.
- Results may vary with the data split and training configuration.

## License

The MIT License in [LICENSE](LICENSE) applies only to the original solution implementation in `RNN_LSTM_Text_Classification.ipynb` and any original supporting code written for that solution.

The assignment material in `EXERCISE.md` is included for educational reference. Its original author and licensing terms have not been identified, so it is not covered by the MIT License. The SMS Spam Collection dataset is also not included and remains subject to its own terms.
