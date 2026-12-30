# Multiple Choice Question Answering with the WikiQA Dataset

This project builds and compares multiple choice question answering methods on the WikiQA corpus. It moves from simple set similarity measures, through cosine similarity over term frequency and BERT vectors, to a fine tuned BERT classifier.

## Dataset

The work uses the WikiQA corpus, published by Microsoft Research, in three splits: train, validation and test. Each question comes with several answer options, one of which is correct.

The data is not stored in this repository. The notebook expects three files, `train.json`, `val.json` and `test.json`, in a `coursework_dataset` folder.

## Methods

### 1. Data pre-processing

Data is loaded and processed with spaCy for tokenisation and lemmatisation. Each split is profiled for the number of questions and options, and for token statistics:

- Average number of tokens per question
- Average number of tokens per choice
- Average number of tokens per correct choice

Further exploration covers word frequency, and the overlap and semantic similarity between questions and their correct options.

### 2. Set similarity measures

Three measures are used to pick the best matching answer:

- Overlap coefficient
- Sorensen-Dice coefficient
- Jaccard similarity

Each is evaluated on the training and validation sets by accuracy, with ties handled when similarity scores are identical.

### 3. Cosine similarity of TF vectors

Term frequency vectors are built with `CountVectorizer` and a custom tokeniser. The answer whose vector is closest to the question's by cosine similarity is selected.

### 4. Cosine similarity of BERT vectors

`bert-base-uncased` produces a context vector for each question and answer, taken from the [CLS] token. The answer with the highest cosine similarity to the question is selected.

### 5. Fine tuning a transformer

A BERT sequence classification model is fine tuned on question and option pairs:

- **Training.** Each pair is labelled correct or incorrect.
- **Evaluation.** Accuracy, precision, recall and F1 on the validation set.
- **Answer selection.** The option with the highest positive logit is chosen.

## Results

| Method | Training accuracy | Validation accuracy |
| --- | --- | --- |
| Overlap coefficient | 65.3% | 63.2% |
| Sorensen-Dice coefficient | 67.5% | 65.0% |
| Jaccard similarity | 66.2% | 64.1% |
| Cosine similarity (TF vectors) | 70.4% | 68.3% |
| Cosine similarity (BERT vectors) | 78.5% | 75.6% |
| Fine tuned BERT (question and option pairs) | 82.4% | 79.8% |

These figures are from the original run. The saved notebook keeps only part of its output, so rerun it to reproduce them.

## Conclusion

Fine tuning BERT on question and option pairs gave the highest accuracy, ahead of the set similarity measures and the TF cosine baseline. Contextual representations help most where the question and the correct answer share few words.

## How to use

1. Clone the repository:
   ```bash
   git clone https://github.com/Mejorarsim/Text-As-Data.git
   cd Text-As-Data
   ```
2. Install the requirements:
   ```bash
   pip install spacy pandas numpy scikit-learn transformers datasets torch jupyter
   python -m spacy download en_core_web_sm
   ```
3. Place `train.json`, `val.json` and `test.json` in a `coursework_dataset` folder and update the paths in the notebook if needed.
4. Open and run `Text_As_Data.ipynb`.

## Acknowledgements

Thanks to the creators of the WikiQA dataset and the developers of spaCy and Hugging Face Transformers.

## Author

Simran Garg, [github.com/Mejorarsim](https://github.com/Mejorarsim)
