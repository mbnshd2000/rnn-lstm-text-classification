# RNN and LSTM: SMS Spam Classification Exercise

This is the question and TODO version of the project. Complete the tasks in order. The completed implementation is available separately in [RNN_LSTM_Text_Classification.ipynb](RNN_LSTM_Text_Classification.ipynb).

## Dataset

Use the SMS Spam Collection dataset:
* [Kaggle dataset](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)
* [UCI dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

Download `spam.csv` and place it beside your notebook. Read it with Pandas using `encoding="latin-1"`.

## 1. Load and inspect the text

### Question 1A (10 points)

Load `spam.csv` into a DataFrame called `raw`. Print a few rows and the column names. The label is in `v1` and the message is in `v2`.

```python
# TODO: download or locate spam.csv, then read it with Pandas.
raw = None
```

### Question 1B (5 points)

Keep `v1` and `v2`, rename them to `label` and `text`, remove missing messages, messages that are empty after stripping spaces, and repeated message texts. Map `ham` to 0 and `spam` to 1. Store the result in `df`.

```python
# TODO: clean the messages and convert the labels.
df = None
```

The provided split uses approximately 70% training, 15% validation, and 15% test data, preserving class proportions. Use validation results to make choices and leave the test set for the end.

## 2. Turn messages into sequences

### Question 2A (5 points)

Complete `tokenize`: lowercase the text and use `re.findall` to keep sequences of English letters, digits, or apostrophes. The suggested pattern is `[a-z0-9']+`.

```python
def tokenize(text):
    # TODO: return a list of lowercase tokens.
    tokens = None
    return tokens
```

### Question 2B (10 points)

Build `vocab` from training messages only, using `Counter`. Keep up to 4,998 of the most common tokens and assign IDs starting at 2. ID 0 is padding and ID 1 is unknown.

```python
vocab = {"<PAD>": 0, "<UNK>": 1}
# TODO: count training tokens and add the most common ones to vocab.
```

The provided encoding and batching helpers keep at most 80 tokens per message, replace unknown tokens with ID 1, and pad batches on the right.

## 3. Build the two models

Both models use an embedding size of 64, a hidden size of 64, one recurrent layer, and a final `Linear(64, 1)` layer. Use `padding_idx=0` for the embedding and `batch_first=True` for the recurrent layer. The output is a raw spam score, trained with `BCEWithLogitsLoss`.

### Question 3A (15 points)

Complete `RNNClassifier` with `nn.Embedding`, `nn.RNN`, and `nn.Linear`. In `forward`, embed the tokens, pass them through the RNN, select the output at the last real token, and classify it.

```python
class RNNClassifier(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # TODO: create the embedding, RNN, and output layer.
        self.embedding = None
        self.rnn = None
        self.output = None

    def forward(self, tokens, lengths):
        # TODO: embed the tokens and get the RNN outputs.
        outputs = None
        last = outputs[torch.arange(tokens.size(0)), lengths - 1]
        # TODO: apply the output layer and remove its final singleton dimension.
        scores = None
        return scores
```

### Question 3B (15 points)

Complete `LSTMClassifier` using the same embedding and output layers, replacing the RNN with `nn.LSTM`. Select the output at the last real token for classification.

```python
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        # TODO: create the embedding, LSTM, and output layer.
        self.embedding = None
        self.lstm = None
        self.output = None

    def forward(self, tokens, lengths):
        # TODO: embed the tokens and get the LSTM outputs.
        outputs = None
        last = outputs[torch.arange(tokens.size(0)), lengths - 1]
        # TODO: apply the output layer and remove its final singleton dimension.
        scores = None
        return scores
```

## 4. Train and evaluate

### Question 4A (10 points)

Complete the training loop. For each batch, clear gradients, calculate scores and loss, backpropagate, and update the parameters. Add the batch's total loss to `total_loss`. Return average loss per message, weighting each batch by its size.

```python
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0
    for tokens, lengths, labels in loader:
        # TODO: clear gradients, calculate scores and loss, backpropagate, and update.
        # TODO: add this batch's total loss to total_loss.
        pass
    return total_loss / len(loader.dataset)
```

### Question 4B (10 points)

Complete the evaluation loop. Count a score of at least 0 as spam, equivalent to a sigmoid probability of at least 0.5. Count true positives (`tp`), false positives (`fp`), and false negatives (`fn`) for spam. Accumulate loss, correct predictions, and total messages. Calculate precision, recall, and F1 using the provided formulas.

```python
def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    tp, fp, fn = 0, 0, 0
    with torch.no_grad():
        for tokens, lengths, labels in loader:
            # TODO: calculate scores, loss, and predicted labels.
            # TODO: accumulate loss, correct predictions, and total messages.
            # TODO: count tp, fp, and fn for spam (label 1).
            pass

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return {"loss": total_loss / total, "accuracy": correct / total,
            "precision": precision, "recall": recall, "f1": f1}
```

## Provided experiment and comparison

The notebook's remaining cells run both models for six epochs with the same data, vocabulary, optimizer, learning rate, and epoch count. They track validation spam F1, retain the best validation weights, plot validation F1 and loss curves, and evaluate the selected model once on the held out test set. A final example cell predicts spam probabilities for custom messages.

## Total

**80 points** across Questions 1A, 1B, 2A, 2B, 3A, 3B, 4A, and 4B.
