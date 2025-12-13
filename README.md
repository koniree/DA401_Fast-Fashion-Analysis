# **Fast Fashion, Slow Change: How Awareness Campaigns Rewravel Consumer Sentiment Toward Fast Fashion**

## Overview

### Research Question

**What is the influence of digital sustainability awareness campaigns, particularly Fashion Revolution Week and Black Friday activism, on customer sentiments about fast fashion brands on Reddit.**

### Dataset

* **Source:** Reddit (via Academic Torrents)
* **Years:** 2018–2024
* **Scope:** 19,357 submissions and 134,991 comments
* **Communities Covered:**

  * r/SustainableFashion
  * r/ethicalfashion
  * r/femalefashionadvice
  * r/malefashionadvice
  * brand-specific mentions (Shein, Zara, H&M, etc.)

### Methods

* Interrupted Time Series (ITS)
* BERTopic sentiment analysis
* Behavioral language classification
* Engagement-weighted discourse intensity

---

## Key Findings

| Campaign                | Volume Change | Intensity Change | Engagement Change |
| ----------------------- | ------------- | ---------------- | ----------------- |
| Fashion Revolution 2020 | -60.2%        | -65.9%           | -76.1%            |
| Fashion Revolution 2021 | -83.3%        | -83.4%           | -87.6%            |
| Black Friday 2020       | -68.4%        | -72.1%           | -69.9%            |
| Black Friday 2021       | -71.2%        | -78.3%           | -76.9%            |

**Summary:** Campaign weeks are quieter—not louder—than baseline periods. Discourse rebounds *after* campaigns, not during them.

---

## Data Pipeline

```
1. Download Reddit archive (.zst)
2. Extract & filter fashion-related posts (get_data.py)
3. Generate subreddit-level CSVs
4. Combine all data into master datasets (combine_csv.py)
5. Perform campaign impact analysis (campaign_analysis.py)
6. Run ITS segmented regression (its_analysis.py)
7. Run BERTopic analysis (reddit_bertopic_analysis.py)
7. Produce summary files and visualizations
```

---

## How the Scripts Work 

### `get_data.py`: Extract & Filter Reddit Data

* Loads compressed Reddit dumps
* Filters by keywords (e.g., shein, zara, sustainable)
* Removes deleted/empty content
* Outputs cleaned CSVs per subreddit

### `combine_csv.py`: Merge All Data

* Combines per-subreddit CSVs into:

  * `submissions.csv`
  * `comments.csv`
* Ensures consistent schema

### `campaign_analysis.py` - Campaign Impact

* Identifies baseline, campaign, and post-campaign windows
* Computes:

  * % change in volume
  * behavioral language use
  * sentiment changes
  * engagement & discourse intensity
* Saves summary tables and visuals

### `its_analysis.py`: Interrupted Time Series

* Aggregates data to weekly time series
* Fits segmented regression models
* Generates counterfactual predictions
* Outputs brand-specific and overall ITS visualizations

### `reddit_bertopic_analysis`: BERTopic Analysis

* Generates embeddings, reduces dimensions (UMAP), and clusters posts (HDBSCAN) to produce BERTopic topics and document–topic assignments.
* Analyzes campaign vs. non-campaign differences by computing topic shifts, coherence, diversity, and weekly evolution.

---

## Project Structure

```
fast-fashion-analysis/
│
├── data/
│   ├── raw .zst files
│   ├── cleaned subreddit CSVs
│   ├── submissions.csv
│   └── comments.csv
│
├── scripts/
│   ├── get_data.py
│   ├── combine_csv.py
│   ├── campaign_analysis.py
│   ├── its_analysis.py   
│   └── reddit_bertopic_analysis.py
│   
└── results/
    ├── summary outputs
    ├── ITS models
    └── visualizations/
```

---

## Results Interpretation

### 1. Campaigns Suppress Discourse

Across all four events, discourse drops sharply during campaign windows, rebounding afterward. This contradicts common assumptions that awareness drives engagement.

### 2. Brand-Level Trends

* **Shein**: Rapid long-term increase in weekly mentions
* **Zara & H&M**: Long-term decline across years
* **Primark & Fashion Nova**: Sporadic, low engagement

Campaigns rarely produce significant spikes for any brand.

### 3. Behavioral Language Shows a 25:1 Intent–Action Gap

* ~30% express *intent* to buy sustainably
* ~1% report actual *behavior change*

This aligns with prior literature on sustainable consumption paradoxes.

### 4. ITS Models Show Structural Decline

Segmented regression estimates indicate:

* A steady long-term downward trend
* Campaigns embedded in this decline
* No strong evidence that campaigns reverse—or even pause—the downward trajectory

---

## Future Work

### Cross-Platform Expansion

* TikTok activism
* Instagram campaign content
* Google Trends search data

### Behavioral Validation

* Linking discourse patterns to real-world sales
* Identifying platform migration (e.g., Discord, Instagram)

---

## Citation

```bibtex
@article{kim2025paradox,
  title={Fast Fashion, Slow Change: How Awareness Campaigns Rewravel Consumer Sentiment Toward Fast Fashion},
  author={Kim, Long},
  year={2025},
  institution={Denison University},
  journal={DA-401 Research Project}
}
```

---
