# Email Spam Classifier

A machine learning web application that classifies email and SMS text as **spam** or **ham (not spam)**. It uses natural language processing (NLP), TF-IDF feature extraction, and a trained Linear Support Vector Machine (SVM). A Flask web interface lets users enter a message, select a built-in sample, and view the predicted category.

## Features

- Classifies email and SMS messages with a pre-trained machine learning model.
- Provides a web interface with sample messages and color-coded prediction results.
- Combines email and SMS datasets for training.
- Compares ten classification algorithms and tunes selected models using grid search.
- Includes the trained model, TF-IDF vectorizer, and label encoder for local inference.

## Tech stack

| Component | Technology |
| --- | --- |
| Language | Python 3.11 (notebook environment) |
| Machine learning | scikit-learn, XGBoost (model comparison) |
| NLP | NLTK, regular expressions, TF-IDF |
| Data analysis | pandas, NumPy, Matplotlib, Seaborn |
| Backend | Flask |
| Frontend | HTML, CSS, JavaScript |
| Model persistence | joblib |

## Data and model training

The training notebook combines two CSV datasets.

| Dataset | Original rows | Text and label columns |
| --- | ---: | --- |
| `spam.csv` | 5,572 | `v2`, `v1` |
| `dataset.csv` | 3,796 | `email`, `category` |

The email labels are normalized from `not-spam` to `ham`. After merging and removing duplicate messages, the notebook records 8,823 rows. Filtering unusually long messages leaves 8,384 training and evaluation examples.

The notebook implements the following workflow.

1. Clean text by lowercasing, removing HTML and punctuation, replacing URLs, correcting common SMS abbreviations, normalizing phone numbers, monetary amounts and shortcodes, and lemmatizing words.
2. Encode the labels and convert text to TF-IDF features using unigrams and bigrams (`ngram_range=(1, 2)`, `min_df=2`, `max_df=0.95`).
3. Use a stratified 80/20 train-test split with `random_state=42` (6,707 training and 1,677 test examples).
4. Compare Naive Bayes, Logistic Regression, Linear SVM, Decision Tree, Random Forest, Extra Trees, KNN, AdaBoost, Gradient Boosting, and XGBoost.
5. Tune selected models with five-fold cross-validation and F1 scoring, then save the tuned Linear SVM along with the fitted vectorizer and label encoder.

## Model performance

The following results are recorded in [`spam part1.ipynb`](spam%20part1.ipynb). Linear SVM achieved the highest F1 score in the initial ten-model comparison (97.16%). The exported model is the tuned `LinearSVC` with `C=100`.

| Model | Accuracy | Precision | Recall | F1 score |
| --- | ---: | ---: | ---: | ---: |
| Linear SVM (initial) | 98.63% | 99.24% | 95.17% | 97.16% |
| Linear SVM (tuned, exported) | 98.45% | 98.02% | 95.65% | 96.82% |
| XGBoost (tuned) | 97.79% | 97.72% | 93.24% | 95.43% |
| Random Forest (tuned) | 97.44% | 99.20% | 90.34% | 94.56% |

The tuned SVM's recorded confusion matrix contains 1,255 true negatives, 396 true positives, 8 false positives and 18 false negatives.

These are the notebook's saved evaluation results. Because the TF-IDF vectorizer is fitted before the train-test split, the evaluation may overestimate performance on unseen text. The web app also currently uses a smaller set of preprocessing steps than the training notebook, which can affect predictions.

## Run locally

Install Python 3.11 and clone the repository.

```bash
git clone https://github.com/RAJANDESHWAL/email-spam-classifier.git
cd email-spam-classifier
python -m venv .venv
```

Activate the virtual environment.

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Install the runtime dependencies. The saved label encoder was serialized using scikit-learn 1.9.0.

```bash
python -m pip install flask joblib scikit-learn==1.9.0
```

Start the Flask application from the repository root.

```bash
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser. The trained `.pkl` files are already included in the repository.

## Usage

1. Type or paste an email or SMS into the message box, or choose a sample from the dropdown.
2. Click **Check Message**.
3. View the predicted result, **SPAM** or **NOT SPAM**.

The Flask route handles the submitted message, converts it to lowercase, strips HTML tags, replaces URLs, transforms it with the saved TF-IDF vectorizer, runs the SVM prediction, and decodes the label for display.

## Explore or retrain the model

For the exploratory analysis and training notebooks, install the additional dependencies in the same environment.

```bash
python -m pip install notebook pandas numpy matplotlib seaborn nltk scipy xgboost
python -m nltk.downloader words punkt punkt_tab averaged_perceptron_tagger averaged_perceptron_tagger_eng wordnet omw-1.4
python -m notebook
```

Open `EDA.ipynb` to explore the datasets or `spam part1.ipynb` to review and rerun the training workflow. The training notebook includes a machine-specific NLTK setup cell with a hard-coded Windows path. After downloading the resources with the command above, that setup cell can be skipped if NLTK finds the resources in your environment. Its final export cell writes the three `.pkl` artifacts used by the web app.

## Project structure

```text
email-spam-classifier/
├── app.py                    # Flask application and inference
├── EDA.ipynb                 # Exploratory data analysis
├── spam part1.ipynb          # Preprocessing, training and evaluation
├── dataset.csv               # Email dataset
├── spam.csv                  # SMS dataset
├── spam_model.pkl            # Trained Linear SVM
├── tfidf_vectorizer.pkl      # Fitted TF-IDF vectorizer
├── label_encoder.pkl         # Fitted label encoder
├── static/
│   └── style.css             # Web interface styles
├── templates/
│   └── index.html            # Flask HTML template and sample messages
└── README.md
```

## Author

[Rajan Deshwal](https://github.com/RAJANDESHWAL)
