"""
Configuration file for Reddit BERTopic Analysis
Modify these parameters to customize your analysis
"""

# Data paths
DATA_CONFIG = {
    'submissions_path': './data/submissions.csv',
    'comments_path': './data/comments.csv',
    'output_dir': './bertopic_results/'
}

# Campaign dates (Fashion Revolution Week by default)
# Format: List of (start_date, end_date) tuples
CAMPAIGN_DATES = [
    ('2018-04-22', '2018-04-28'),
    ('2019-04-22', '2019-04-28'),
    ('2020-04-22', '2020-04-28'),
    ('2021-04-22', '2021-04-28'),
    ('2022-04-22', '2022-04-28'),
    ('2023-04-22', '2023-04-28'),
    ('2024-04-22', '2024-04-28')
]

# BERTopic parameters
BERTOPIC_CONFIG = {
    'min_topic_size': 30,        # Minimum documents per topic
    'sample_size': 10000,        # Sample size for large datasets (None for all)
    'nr_topics': 'auto',         # Number of topics (auto or specific number)
    'ngram_range': (1, 2),       # N-gram range for topic words
    'top_n_words': 10,           # Number of words per topic
}

# UMAP parameters for dimensionality reduction
UMAP_CONFIG = {
    'n_neighbors': 15,
    'n_components': 5,
    'min_dist': 0.1,
    'metric': 'cosine'
}

# HDBSCAN clustering parameters
HDBSCAN_CONFIG = {
    'min_samples': 5,
    'metric': 'euclidean',
    'cluster_selection_method': 'eom'
}

# Text processing
TEXT_CONFIG = {
    'min_text_length': 10,       # Minimum text length in characters
    'remove_urls': True,
    'remove_reddit_refs': True,  # Remove /u/ and /r/ references
    'lowercase': True
}

# Visualization settings
VIZ_CONFIG = {
    'top_topics_to_show': 10,
    'figsize': (15, 12),
    'save_formats': ['png', 'pdf'],  # Formats to save figures
    'dpi': 300
}

# Analysis settings
ANALYSIS_CONFIG = {
    'calculate_coherence': True,
    'analyze_campaign_effects': True,
    'create_visualizations': True,
    'export_results': True
}

# Column mappings for different Reddit datasets
# Modify these if your CSV has different column names
COLUMN_MAPPINGS = {
    'submissions': {
        'id': 'id',
        'title': 'title',
        'selftext': 'selftext',
        'author': 'author',
        'score': 'score',
        'created_utc': 'created_utc',
        'date': 'date'
    },
    'comments': {
        'id': 'id',
        'body': 'body',
        'author': 'author',
        'score': 'score',
        'created_utc': 'created_utc',
        'date': 'date'
    }
}
