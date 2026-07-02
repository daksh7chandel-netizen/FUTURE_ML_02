# Support Ticket Classification & Prioritization

**Future Interns - Machine Learning Task 2**

## Overview

This project builds a machine learning pipeline that automatically classifies customer support tickets by category and predicts their priority level, using natural language processing (NLP) techniques applied to raw ticket text.

## Objective

Support teams receive large volumes of tickets daily, and manually sorting them by type and urgency wastes time and delays critical issues. This project explores whether ticket descriptions alone can be used to:

1. Classify a ticket into a category (Billing inquiry, Technical issue, Product inquiry, Refund request, Cancellation request)
2. Predict its priority level (Low, Medium, High, Critical)

## Dataset

[Customer Support Ticket Dataset](https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset) (Kaggle) — 8,469 customer support tickets with ticket descriptions, categories, priority labels, and metadata.

## Approach

1. **Text Cleaning** — lowercasing, punctuation removal, and stopword removal using NLTK
2. **Feature Extraction** — TF-IDF vectorization to convert cleaned text into numerical features
3. **Modeling** — Logistic Regression classifiers trained separately for Ticket Type and Ticket Priority
4. **Evaluation** — accuracy, precision, recall, and confusion matrices for both models

## Results

| Model | Accuracy | Random Baseline |
|---|---|---|
| Ticket Type (5 classes) | 19.5% | 20% |
| Ticket Priority (4 classes) | 26.3% | 25% |

## Key Finding

Both models performed close to random guessing. Investigation showed the `Ticket Description` field in this dataset is templated placeholder text (e.g., *"I'm having an issue with the {product_purchased}..."*) rather than genuine, varied customer complaints. Since nearly every ticket uses the same phrasing regardless of category or priority, there is no meaningful linguistic signal for a model to learn from.

## Business Takeaway

This is a realistic finding that mirrors a common real-world problem: **a model is only as good as the signal in its data.** Before deploying an NLP-based ticket classifier in production, teams should audit whether ticket text is genuinely descriptive and varied. If not, options include:

- Capturing richer, free-text input directly from customers
- Supplementing text features with structured signals (product type, customer tier, support channel, ticket history)
- Using a hybrid model combining text embeddings with structured features

## Tools Used

- Python, Jupyter Notebook
- NLTK (text preprocessing)
- Scikit-learn (TF-IDF, Logistic Regression, evaluation metrics)
- Matplotlib (confusion matrix visualization)

## Files

- `t2.ipynb` — full notebook with code, outputs, and analysis
- `customer_support_tickets.csv` — dataset used
