# Customer Segmentation with RFM Analysis and K-Means Clustering

A complete, production-style pipeline for segmenting customers based on
purchasing behavior using RFM (Recency, Frequency, Monetary) feature
engineering combined with unsupervised clustering algorithms.

## Overview

This project identifies distinct customer segments from transactional
retail data, enabling targeted marketing strategies, retention campaigns,
and customer lifetime value optimization. The pipeline is fully modular
and dataset-agnostic — any invoice-level transactional dataset with
customer ID, invoice date, quantity, and unit price can be used.

## Pipeline

1. **Data Cleaning** — Null handling, duplicate removal, type casting
2. **Exploratory Data Analysis** — Revenue trends, geographic distribution, order frequency
3. **RFM Feature Engineering** — Recency, Frequency, and Monetary value per customer
4. **Outlier Treatment** — Quantile-based capping
5. **Feature Scaling** — StandardScaler normalization
6. **Optimal Cluster Selection** — Elbow Method and Silhouette Score analysis
7. **K-Means Clustering** — Primary segmentation model
8. **Cluster Profiling** — Business-oriented segment labeling (Champions, Loyal, At Risk, Lost)
9. **Dimensionality Reduction** — PCA for 2D cluster visualization
10. **Model Validation** — Agglomerative Clustering and DBSCAN as cross-checks
11. **Export** — Final segmented customer list as CSV

## Project Structure

```
.
├── data/
│   └── retail_transactions.csv
├── Customer_Segmentation.ipynb
├── customer_segments.csv
├── requirements.txt
└── README.md
```

## Requirements

```
python >= 3.9
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Format

Place a transactional dataset at `data/retail_transactions.csv` with the
following minimum columns:

| Column        | Description                          |
|---------------|---------------------------------------|
| Customer ID   | Unique customer identifier            |
| Invoice       | Unique invoice/order identifier       |
| InvoiceDate   | Transaction timestamp                 |
| Quantity      | Units purchased                       |
| Price         | Unit price                            |
| Country       | Customer country (optional)           |

## Usage

```bash
jupyter notebook Customer_Segmentation.ipynb
```

Run all cells sequentially. The final segmented dataset is exported to
`customer_segments.csv`.

## Customer Segments

| Segment            | Behavior Profile                                   | Suggested Action                          |
|---------------------|-----------------------------------------------------|--------------------------------------------|
| Champions           | Recent, frequent, high spenders                     | Loyalty rewards, early access programs      |
| Loyal Customers      | Frequent purchasers, moderate recency               | Upsell and cross-sell campaigns             |
| At Risk             | Declining activity, previously valuable             | Win-back offers, personalized discounts     |
| Lost / Low Value    | Inactive, low historical spend                       | Low-cost reactivation or deprioritization   |

## Evaluation Metrics

- Silhouette Score
- Davies–Bouldin Index
- Cross-validation against Agglomerative Clustering and DBSCAN

## License

This project is released under the MIT License.
