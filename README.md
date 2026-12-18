<div align="center">

# DeepSeek Company Reputation Analysis
### Reddit-Based Sentiment Analysis, Topic Modelling & Text Classification

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![NLP](https://img.shields.io/badge/Focus-NLP%20%7C%20Text%20Analytics-7952B3)](https://en.wikipedia.org/wiki/Natural_language_processing)
[![Scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)

**An end-to-end text analytics project exploring public Reddit discussions about DeepSeek to understand discussion themes, sentiment, and community perceptions.**

</div>

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Methods and Technologies](#methods-and-technologies)
- [Sentiment Labelling Strategy](#sentiment-labelling-strategy)
- [Classification Results](#classification-results)
- [Exploratory Analysis and Visualisations](#exploratory-analysis-and-visualisations)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Data and API Requirements](#data-and-api-requirements)
- [Reproducibility Notes and Limitations](#reproducibility-notes-and-limitations)
- [Potential Improvements](#potential-improvements)

---

## Project Overview

**DeepSeek Company Reputation Analysis** applies natural language processing (NLP), sentiment analysis, topic modelling, and machine learning to Reddit conversations about DeepSeek.

The project was designed to explore how people discuss DeepSeek, identify recurring themes in those discussions, derive sentiment labels from text, and build a classifier that predicts whether a comment expresses a **negative, neutral, or positive** sentiment.

The work combines lexicon-based sentiment methods with a transformer-based sentiment model, then evaluates traditional machine learning classifiers on the selected comments. It also uses word embeddings and clustering to explore relationships between terms and discussion patterns.

> **Scope:** This is an analysis of a selected Reddit discussion dataset. Its results describe the collected and filtered sample; they should not be interpreted as a representative measure of every user's opinion or as a definitive assessment of DeepSeek's reputation.

## Objectives

- Collect public Reddit comments from discussions related to DeepSeek.
- Discover recurring discussion themes using Latent Dirichlet Allocation (LDA).
- Filter comments to create a focused analysis dataset.
- Compare multiple sentiment-labelling techniques.
- Select a sentiment labelling approach using a manually reviewed sample.
- Clean and normalise text for downstream analysis.
- Compare count-based, TF-IDF, and Word2Vec representations.
- Train and evaluate multiclass sentiment classifiers.
- Visualise sentiment patterns, frequent terms, topics, and clusters.

## Dataset

### Data collection

The notebook uses **Async PRAW** (the asynchronous Python Reddit API wrapper) to collect comments from Reddit discussions matching the query `DeepSeek self:true`.

The notebook's documented collection snapshot was completed on **14 February 2025**, covering approximately the preceding 100 days. The collection code records information such as:

- Reddit thread URL and title
- Thread description
- Thread creation date
- Comment text
- Comment author
- Comment URL
- Comment creation date

The raw dataset recorded in the notebook contains **43,671 comments** across 8 columns.

### Topic-based filtering

LDA was applied to the raw comments to identify 10 discussion topics. After reviewing topic keywords and representative comments, the analysis focused on zero-indexed topic IDs **2, 5, and 9** (the third, sixth, and tenth topics).

The notebook then filtered comments using topic-probability and text-length criteria, removed duplicate comments, and retained comments in the 50–200 word range.

| Dataset stage | Recorded count |
|---|---:|
| Raw Reddit comments | 43,671 |
| After selected-topic and topic-probability filtering | 11,968 |
| After duplicate removal | 11,936 |
| Final filtered comments | **2,145** |

The final filtered dataset used for the main sentiment classification experiments contains **2,145 comments**.

## Project Workflow

```mermaid
flowchart TD
    A["Reddit discussion collection<br/>Async PRAW"] --> B["Raw comments dataset"]
    B --> C["Topic modelling<br/>TF-IDF + LDA"]
    C --> D["Topic inspection and filtering"]
    D --> E["Remove duplicates<br/>Filter comment length"]
    E --> F["Sentiment labelling comparison<br/>VADER · TextBlob · AFINN · BERT"]
    F --> G["Manual review of sample<br/>Select BERT comment labels"]
    G --> H["Text preprocessing"]
    H --> I["Text representation<br/>BoW · TF-IDF · Word2Vec"]
    I --> J["Model training and tuning<br/>Naive Bayes · Random Forest · SVM"]
    J --> K["Evaluation and visualisation"]
    H --> L["Topic and word analysis"]
    I --> M["K-means and hierarchical clustering"]
```

## Methods and Technologies

### 1. Reddit data collection

- **Async PRAW** for asynchronous Reddit data extraction.
- Search for DeepSeek-related text posts and retrieve their comments.
- Retry and back-off handling for rate-limit responses.
- Exclusion of deleted/removed comments and AutoModerator comments.

### 2. Topic modelling

- TF-IDF vectorisation of comment text.
- **Latent Dirichlet Allocation (LDA)** with 10 topics.
- Inspection of topic keywords and representative comments.
- Filtering by selected topics and topic-probability range.

### 3. Sentiment labelling

Four sentiment methods were compared:

| Method | Approach |
|---|---|
| VADER | Rule- and lexicon-based sentiment analysis |
| TextBlob | Lexicon-based polarity analysis |
| AFINN | Word-level sentiment scoring |
| BERT | Transformer-based sentiment model |

For BERT, the notebook uses `nlptown/bert-base-multilingual-uncased-sentiment`, which predicts a 1–5 star rating. The output is mapped to three sentiment classes:

- 1–2 stars → Negative
- 3 stars → Neutral
- 4–5 stars → Positive

The notebook also compares labelling based on the comment alone, thread title and description, and combined thread/comment text.

### 4. Text preprocessing

The preprocessing pipeline includes:

1. Lowercasing and whitespace normalisation.
2. URL removal.
3. Emoji conversion/removal using `demoji`.
4. Special-character and digit removal.
5. Removal of single-character tokens.
6. Tokenisation using NLTK.
7. English stop-word removal.
8. Part-of-speech (POS) tagging.
9. Snowball stemming.
10. POS-aware lemmatisation.

Both stemmed and lemmatised text are explored, with lemmatised tokens used in the recorded Word2Vec representation for the main embedding experiment.

### 5. Text representation

| Technique | Purpose |
|---|---|
| Bag of Words | Represents documents using token-frequency counts |
| TF-IDF | Weights terms according to their importance across documents |
| Word2Vec | Learns dense semantic word representations |
| Unigrams and n-grams | Examines individual terms and multi-word expressions |

The recorded Word2Vec experiment uses 500-dimensional vectors and averages the word vectors to represent each comment. The notebook also compares unigram, bigram, trigram, and four-gram patterns.

### 6. Classification

The project evaluates three traditional machine learning classifiers:

- **Multinomial Naive Bayes**
- **Random Forest**
- **Support Vector Machine (SVM)**

The notebook uses stratified train/test splitting, five-fold cross-validation, and grid search for hyperparameter selection. A combined pipeline searches over vectorisation and classifier settings.

### 7. Clustering

- **K-means clustering:** groups Word2Vec-based comment representations into three clusters and visualises the results using PCA.
- **Hierarchical clustering:** examines relationships between the top 50 Word2Vec terms using cosine distance and a dendrogram.

## Sentiment Labelling Strategy

A manually reviewed sample of **300 comments** was used to compare the sentiment labelling methods. The notebook records the following number of labels matching the manual review:

| Labelling method | Matches out of 300 |
|---|---:|
| VADER | 76 |
| TextBlob | 80 |
| AFINN | 83 |
| **BERT** | **104** |

Based on this comparison, **BERT sentiment labels generated from the comment text alone** were selected as the ground-truth labels for the subsequent classification experiments.

This is a project-specific selection based on the notebook's manual review, not a claim that the transformer labels are error-free.

## Classification Results

The main recorded pipeline uses TF-IDF features and an RBF-kernel SVM. It uses a stratified 80/20 train/test split with `random_state=42`.

### Model accuracy comparison

| Classifier | Accuracy |
|---|---:|
| Multinomial Naive Bayes | 58.28% |
| Random Forest | 59.67% |
| **Support Vector Machine (SVM)** | **62.47%** |

### Recorded SVM classification report

| Sentiment | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.64 | 0.96 | 0.77 | 251 |
| Neutral | 0.48 | 0.22 | 0.30 | 101 |
| Positive | 0.60 | 0.08 | 0.14 | 77 |
| **Accuracy** |  |  | **0.62** | **429** |
| Macro average | 0.57 | 0.42 | 0.40 | 429 |
| Weighted average | 0.60 | 0.62 | 0.55 | 429 |

### Interpretation

The SVM achieved the highest recorded accuracy among the three compared classifiers at approximately **62.47%**. However, the per-class results reveal an important limitation:

- Negative comments were identified with high recall (0.96).
- Neutral comments were more difficult to identify (recall 0.22).
- Positive comments had particularly low recall (0.08).

This indicates that the classifier favoured the negative class and struggled to distinguish the less frequent neutral and positive examples. Therefore, accuracy alone does not capture the model's limitations; macro-averaged F1 and class-level recall are important when interpreting these results.

## Exploratory Analysis and Visualisations

The notebook contains visual analysis for several stages of the project, including:

- LDA topic visualisation with `pyLDAvis`.
- Sentiment label distributions across VADER, TextBlob, AFINN, and BERT.
- Word clouds for the processed comments and sentiment categories.
- Part-of-speech tag distributions.
- Vocabulary comparisons before and after stemming and lemmatisation.
- Word2Vec embedding visualisations.
- Unigram, bigram, trigram, and four-gram frequency charts.
- Classification confusion matrices and sentiment distribution comparisons.
- PCA visualisation of K-means clusters.
- Hierarchical clustering dendrograms.

The charts and recorded notebook outputs are preserved in the Jupyter notebook.

## Repository Structure

```text
deepseek-company-reputation-analysis/
│
├── notebooks/
│   └── deepseek_company_reputation_analysis.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Getting Started

### Prerequisites

- Python 3.10 or later
- pip
- Jupyter Notebook or JupyterLab
- Internet access for downloading the transformer model and any externally hosted data

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/deepseek-company-reputation-analysis.git
cd deepseek-company-reputation-analysis
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

macOS/Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter

```bash
jupyter notebook
```

Open:

```text
notebooks/deepseek_company_reputation_analysis.ipynb
```

Run the notebook cells in order, after configuring access to the required data files and, when performing new Reddit data collection, Reddit API credentials.

## Data and API Requirements

The notebook references CSV files hosted externally through Google Drive. **The dataset files are not included in this repository.** Access to those files may depend on their sharing permissions and continued availability. Update the file paths in the notebook if the links are unavailable.

The Reddit collection section uses Async PRAW. To collect new data, create Reddit API credentials and configure the `client_id` and `client_secret` locally. Do not commit API secrets, access tokens, or private credentials to GitHub.

The notebook includes blank Reddit credential fields; the original credentials have not been included.

## Reproducibility Notes and Limitations

- The documented data snapshot relates to Reddit discussions collected up to **14 February 2025**. Running the collection code again uses a rolling 100-day window and will produce a different dataset.
- The externally hosted CSV files are required for the recorded analysis workflow and are not bundled here.
- Transformer inference requires downloading the selected Hugging Face model and may require substantial memory and processing time.
- The manual comparison used 300 comments; it is a limited validation sample.
- The final sentiment dataset is not balanced across the three classes. This affects classifier performance, especially for positive and neutral comments.
- The reported metrics are the outputs recorded in the notebook. They have not been independently reproduced as part of preparing this repository.

## Potential Improvements

- Use a larger, consistently annotated manual sentiment dataset.
- Evaluate inter-annotator agreement and the quality of automatically generated labels.
- Address class imbalance using suitable sampling, class weighting, or other strategies.
- Compare additional transformer models and fine-tune a model on manually verified Reddit comments.
- Report repeated or nested cross-validation results and confidence intervals.
- Separate data collection, preprocessing, training, and evaluation into reusable Python modules.
- Add configuration files and experiment tracking for improved reproducibility.
- Evaluate topic coherence and compare alternative topic-modelling approaches.

---

<div align="center">

**Built with Python, NLP, machine learning, and text analytics.**

</div>
