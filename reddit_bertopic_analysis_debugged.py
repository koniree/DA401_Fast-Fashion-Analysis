"""
Reddit Fast Fashion Discourse Analysis with BERTopic
Author: Long Kim
DA-401 Research Design

This script analyzes Reddit discourse patterns using BERTopic to identify
topic evolution and campaign effects on discussion themes.
"""

import pandas as pd
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from datetime import datetime, timedelta
import warnings
import html
import re
warnings.filterwarnings('ignore')


# ---------------------------------------------------------------------------
# Behavioral language patterns (subset used for purchase intent)
# ---------------------------------------------------------------------------
PURCHASE_INTENT_PATTERNS = [
    r"\b(i\s*(just\s*)?(bought|ordered|purchased|got|copped))\b",
    r"\b(in\s+my\s+cart|add(ed)?\s+to\s+(cart|basket)|checkout|checking\s+out)\b",
    r"\b(haul|try[-\s]?on)\b",
    r"\b(recommend|would\s+buy|will\s+buy|gonna\s+buy|going\s+to\s+buy|plan(ning)?\s+to\s+buy)\b",
    r"\b(returned|returning|refund|exchang(e|ing))\b",
    r"\b(shipping|arrived|delivery)\b",
]
_PURCHASE_RE = re.compile("|".join(PURCHASE_INTENT_PATTERNS), flags=re.IGNORECASE)

# ---------------------------------------------------------------------------
# Lightweight sentiment fallback (works offline). If VADER is available, we use it.
# ---------------------------------------------------------------------------
_POS_WORDS = set("""good great love loved amazing awesome excellent positive happy satisfied recommend worth best better transparent""".split())
_NEG_WORDS = set("""bad terrible hate hated awful horrible poor negative angry upset disappointed scam greenwashing greenwash exploit exploited slavery sweatshop unethical harmful pollution waste""".split())
_TOKEN_RE = re.compile(r"[A-Za-z']+")

# BERTopic and dependencies
from bertopic import BERTopic
from sentence_transformers import SentenceTransformer
import umap
import hdbscan
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Visualization
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

class RedditBERTopicAnalyzer:
    """
    Comprehensive BERTopic analysis for Reddit discourse data
    """
    
    def __init__(self, 
                 submissions_path=None, 
                 comments_path=None,
                 min_topic_size=30,
                 campaign_dates=None):
        """
        Initialize the analyzer
        
        Parameters:
        -----------
        submissions_path : str
            Path to submissions CSV file
        comments_path : str
            Path to comments CSV file
        min_topic_size : int
            Minimum size for topics in BERTopic
        campaign_dates : list of tuples
            List of (start_date, end_date) for campaigns
        """
        self.submissions_path = submissions_path
        self.comments_path = comments_path
        self.min_topic_size = min_topic_size
        
        # Default to Fashion Revolution Week dates
        if campaign_dates is None:
            self.campaign_dates = [
                ('2018-04-22', '2018-04-28'),
                ('2019-04-22', '2019-04-28'),
                ('2020-04-22', '2020-04-28'),
                ('2021-04-22', '2021-04-28'),
                ('2022-04-22', '2022-04-28'),
                ('2023-04-22', '2023-04-28')
            ]
        else:
            self.campaign_dates = campaign_dates
        
        self.df = None
        self.model = None
        self.topics = None
        self.probabilities = None
        
    def load_data(self):
        """
        Load and combine Reddit data from CSVs
        """
        print("Loading Reddit data...")
        
        # Load submissions
        if self.submissions_path:
            subs_df = pd.read_csv(self.submissions_path)
            # Combine title and selftext
            subs_df['text'] = subs_df['title'].fillna('') + ' ' + subs_df['selftext'].fillna('')
            subs_df['type'] = 'submission'
            subs_df['full_id'] = 't3_' + subs_df['id'].astype(str)
            
            # Select relevant columns
            subs_cols = ['full_id', 'text', 'author', 'score', 'created_utc', 
                        'date', 'type', 'matched_keywords', 'sustainability_discussion']
            subs_df = subs_df[subs_cols]
            print(f"  Loaded {len(subs_df)} submissions")
        else:
            subs_df = pd.DataFrame()
        
        # Load comments
        if self.comments_path:
            comm_df = pd.read_csv(self.comments_path)
            comm_df['text'] = comm_df['body'].fillna('')
            comm_df['type'] = 'comment'
            comm_df['full_id'] = 't1_' + comm_df['id'].astype(str)
            
            # Select relevant columns
            comm_cols = ['full_id', 'text', 'author', 'score', 'created_utc',
                        'date', 'type', 'matched_keywords', 'sustainability_discussion']
            comm_df = comm_df[comm_cols]
            print(f"  Loaded {len(comm_df)} comments")
        else:
            comm_df = pd.DataFrame()
        
        # Combine datasets
        if not subs_df.empty and not comm_df.empty:
            self.df = pd.concat([subs_df, comm_df], ignore_index=True)
        elif not subs_df.empty:
            self.df = subs_df
        else:
            self.df = comm_df
        
        # Convert date columns
        self.df['date'] = pd.to_datetime(self.df['date'])
        self.df['created_utc'] = pd.to_datetime(self.df['created_utc'], unit='s', errors='coerce')
        
        # Clean text
        self.df['text_clean'] = self.df['text'].apply(self._clean_text)
        
        # Remove empty texts
        self.df = self.df[self.df['text_clean'].str.len() > 10]
        
        # Add campaign period indicator
        self.df['is_campaign'] = self._identify_campaign_periods()
        
        print(f"Total documents for analysis: {len(self.df)}")
        print(f"Date range: {self.df['date'].min()} to {self.df['date'].max()}")
        
        return self.df
    
    def _clean_text(self, text):
        """
        Clean Reddit text for analysis
        """
        import re
        
        if pd.isna(text):
            return ''
        
        text = str(text)
        
        # Remove URLs
        text = re.sub(r'http\S+|www.\S+', '', text)
        
        
        # Remove Reddit-specific formatting
        text = re.sub(r'/u/\S+|/r/\S+', '', text)
        text = re.sub(r'\[deleted\]|\[removed\]', '', text)
        text = re.sub(r'[\u200B\u200C\u200D\uFEFF]', '', text)

        
        # Remove special characters but keep spaces
        # Decode HTML entities (&amp;, &lt;, etc.)
        text = html.unescape(text)

        # Remove HTML-encoded leftovers like "amp"
        text = re.sub(r'\bamp\b', '', text)

        # Remove special characters but keep spaces
        text = re.sub(r'[^\w\s]', ' ', text)

                
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        return text.lower()
    
    def _identify_campaign_periods(self):
        """
        Identify which posts fall within campaign periods
        """
        is_campaign = np.zeros(len(self.df), dtype=bool)
        
        for start_str, end_str in self.campaign_dates:
            start = pd.Timestamp(start_str)
            end = pd.Timestamp(end_str)
            
            mask = (self.df['date'] >= start) & (self.df['date'] <= end)
            is_campaign |= mask
        
        return is_campaign
    
    def fit_bertopic(self, sample_size=None, nr_topics='auto'):
        """
        Fit BERTopic model with optimized parameters for Reddit data
        """
        print("\nFitting BERTopic model...")
        
        # Sample data if needed (for large datasets)
        if sample_size and len(self.df) > sample_size:
            sample_df = self.df.sample(n=sample_size, random_state=42)
            print(f"  Using sample of {sample_size} documents")
        else:
            sample_df = self.df
            
        texts = sample_df['text_clean'].tolist()
        
        # 1. Sentence embeddings
        print("  Creating embeddings...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # 2. Dimensionality reduction
        print("  Configuring UMAP...")
        umap_model = umap.UMAP(
            n_neighbors=15,
            n_components=5,
            min_dist=0.1,
            metric='cosine',
            random_state=42
        )
        
        # 3. Clustering
        print("  Configuring HDBSCAN...")
        hdbscan_model = hdbscan.HDBSCAN(
            min_cluster_size=self.min_topic_size,
            min_samples=5,
            metric='euclidean',
            cluster_selection_method='eom',
            prediction_data=True
        )
        
        # 4. Tokenizer with stop words for cleaner topics
        vectorizer_model = CountVectorizer(
            stop_words='english',
            min_df=2,
            ngram_range=(1, 2)
        )
        
        # 5. Initialize BERTopic
        self.model = BERTopic(
            embedding_model=embedding_model,
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            nr_topics=nr_topics,
            calculate_probabilities=True,
            verbose=True
        )
        
        # Fit the model
        print("  Fitting model...")
        self.topics, self.probabilities = self.model.fit_transform(texts)
        
        # Add topics back to dataframe
        sample_df['topic'] = self.topics
        sample_df['topic_prob'] = self.probabilities.max(axis=1) if len(self.probabilities.shape) > 1 else self.probabilities
        
        # Get topic info
        self.topic_info = self.model.get_topic_info()
        
        print(f"\nModel fitted successfully!")
        print(f"  Number of topics: {len(set(self.topics)) - 1}")  # Exclude outliers
        print(f"  Outliers (-1 topic): {sum(1 for t in self.topics if t == -1)}")
        
        # Store the sample dataframe for analysis
        self.sample_df = sample_df
        
        return self.model
    
    def analyze_campaign_effects(self):
        """
        Analyze how campaigns affect topic distribution
        """
        if self.sample_df is None:
            print("Please fit the model first!")
            return
        
        print("\nAnalyzing campaign effects on topics...")
        
        # Get topic distributions for campaign vs non-campaign
        campaign_topics = self.sample_df[self.sample_df['is_campaign']]['topic'].value_counts(normalize=True)
        normal_topics = self.sample_df[~self.sample_df['is_campaign']]['topic'].value_counts(normalize=True)
        
        # Calculate topic shift
        all_topics = set(campaign_topics.index) | set(normal_topics.index)
        topic_shifts = []
        
        for topic in all_topics:
            if topic != -1:  # Skip outliers
                campaign_pct = campaign_topics.get(topic, 0) * 100
                normal_pct = normal_topics.get(topic, 0) * 100
                shift = campaign_pct - normal_pct
                
                # Get topic words
                if topic in self.model.get_topics():
                    words = [word for word, _ in self.model.get_topic(topic)[:5]]
                    topic_label = ', '.join(words)
                else:
                    topic_label = f"Topic {topic}"
                
                topic_shifts.append({
                    'topic_id': topic,
                    'topic_label': topic_label,
                    'normal_pct': normal_pct,
                    'campaign_pct': campaign_pct,
                    'shift': shift,
                    'abs_shift': abs(shift)
                })
        
        shifts_df = pd.DataFrame(topic_shifts).sort_values('abs_shift', ascending=False)
        
        # Print top shifts
        print("\nTop 10 Topic Shifts During Campaigns:")
        print("-" * 60)
        for idx, row in shifts_df.head(10).iterrows():
            direction = "↑" if row['shift'] > 0 else "↓"
            print(f"{direction} Topic {row['topic_id']}: {row['topic_label'][:40]}")
            print(f"   Normal: {row['normal_pct']:.1f}% → Campaign: {row['campaign_pct']:.1f}% (Δ: {row['shift']:+.1f}%)")
        
        return shifts_df
    
    def calculate_topic_coherence(self, top_n=10):
        """
        Calculate coherence scores for topics
        """
        if self.model is None:
            print("Please fit the model first!")
            return
        
        print(f"\nCalculating topic coherence (top {top_n} words)...")
        
        coherence_scores = {}
        texts = self.sample_df['text_clean'].tolist()
        
        # Create document term matrix for coherence calculation
        from sklearn.feature_extraction.text import CountVectorizer
        vectorizer = CountVectorizer(max_features=5000, stop_words='english')
        doc_term_matrix = vectorizer.fit_transform(texts)
        vocabulary = vectorizer.get_feature_names_out()
        
        for topic_id in self.model.get_topics():
            if topic_id != -1:  # Skip outlier topic
                # Get top words for this topic
                topic_words = [word for word, _ in self.model.get_topic(topic_id)[:top_n]]
                
                # Calculate C_V coherence (simplified version)
                coherence = self._calculate_cv_coherence(topic_words, texts)
                coherence_scores[topic_id] = coherence
        
        # Separate by campaign period
        campaign_docs = self.sample_df[self.sample_df['is_campaign']]['text_clean'].tolist()
        normal_docs = self.sample_df[~self.sample_df['is_campaign']]['text_clean'].tolist()
        
        campaign_coherence = []
        normal_coherence = []
        
        for topic_id in coherence_scores:
            # Check which period this topic appears more in
            topic_mask = self.sample_df['topic'] == topic_id
            campaign_prevalence = (topic_mask & self.sample_df['is_campaign']).sum()
            normal_prevalence = (topic_mask & ~self.sample_df['is_campaign']).sum()
            
            if campaign_prevalence > normal_prevalence:
                campaign_coherence.append(coherence_scores[topic_id])
            else:
                normal_coherence.append(coherence_scores[topic_id])
        
        avg_campaign_coherence = np.mean(campaign_coherence) if campaign_coherence else 0
        avg_normal_coherence = np.mean(normal_coherence) if normal_coherence else 0
        
        print(f"\nCoherence Results:")
        print(f"  Average coherence (all topics): {np.mean(list(coherence_scores.values())):.3f}")
        print(f"  Campaign-dominant topics: {avg_campaign_coherence:.3f}")
        print(f"  Normal-period topics: {avg_normal_coherence:.3f}")
        print(f"  Coherence decline: {(avg_normal_coherence - avg_campaign_coherence) / avg_normal_coherence * 100:.1f}%")
        
        return coherence_scores
    
    def _calculate_cv_coherence(self, words, documents):
        """
        Simplified C_V coherence calculation
        """
        coherence = 0
        valid_pairs = 0
        
        # Calculate pairwise coherence
        for i in range(len(words)):
            for j in range(i+1, len(words)):
                w1, w2 = words[i], words[j]
                
                # Count co-occurrences
                co_occur = sum(1 for doc in documents if w1 in doc and w2 in doc)
                w1_occur = sum(1 for doc in documents if w1 in doc)
                w2_occur = sum(1 for doc in documents if w2 in doc)
                
                # Calculate NPMI (Normalized Pointwise Mutual Information)
                if w1_occur > 0 and w2_occur > 0 and co_occur > 0:
                    p_w1 = w1_occur / len(documents)
                    p_w2 = w2_occur / len(documents)
                    p_w1_w2 = co_occur / len(documents)
                    
                    pmi = np.log(p_w1_w2 / (p_w1 * p_w2))
                    npmi = pmi / (-np.log(p_w1_w2))
                    
                    coherence += npmi
                    valid_pairs += 1
        
        return coherence / valid_pairs if valid_pairs > 0 else 0
    
    def visualize_topic_evolution(self):
        """
        Create comprehensive visualization of topic evolution
        """
        if self.sample_df is None:
            print("Please fit the model first!")
            return
        
        print("\nCreating topic evolution visualizations...")
        
        # Prepare data for visualization
        df_viz = self.sample_df.copy()
        df_viz['week'] = df_viz['date'].dt.to_period('W')
        
        # Get top topics
        top_topics = df_viz[df_viz['topic'] != -1]['topic'].value_counts().head(10).index
        
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=(
                'Topic Evolution Over Time',
                'Campaign vs Normal Period Distribution',
                'Topic Diversity (Shannon Entropy)'
            ),
            vertical_spacing=0.12,
            specs=[
                [{"secondary_y": False}],
                [{"type": "bar"}],
                [{"secondary_y": False}]
            ]
        )
        
        # 1. Topic evolution over time
        weekly_topics = (
            df_viz.groupby(['week', 'topic'])
                .size()
                .reset_index(name='count')
        )

        # ✅ FIX: convert Period('W') to actual datetime safely
        weekly_topics['week_start'] = weekly_topics['week'].dt.start_time
        weekly_topics = weekly_topics.sort_values('week_start')

        for topic in top_topics:
            topic_data = weekly_topics[weekly_topics['topic'] == topic]
            topic_words = [w for w, _ in self.model.get_topic(topic)[:3]]
            topic_label = f"T{topic}: {', '.join(topic_words)}"
            
            fig.add_trace(
                go.Scatter(
                    x=topic_data['week_start'],
                    y=topic_data['count'],
                    mode='lines',
                    name=topic_label,
                    stackgroup='one'
                ),
                row=1, col=1
            )
        
        # Add campaign periods
        for start_str, end_str in self.campaign_dates:
            fig.add_vrect(
                x0=start_str, x1=end_str,
                fillcolor="red", opacity=0.1,
                layer="below", line_width=0,
                row=1, col=1
            )
        
        # 2. Campaign vs Normal distribution
        campaign_dist = (
            df_viz[df_viz['is_campaign'] & (df_viz['topic'] != -1)]
            ['topic'].value_counts(normalize=True).head(10)
        )
        normal_dist = (
            df_viz[~df_viz['is_campaign'] & (df_viz['topic'] != -1)]
            ['topic'].value_counts(normalize=True).head(10)
        )
        
        topics_union = sorted(set(campaign_dist.index) | set(normal_dist.index))
        
        campaign_values = [campaign_dist.get(t, 0) * 100 for t in topics_union]
        normal_values = [normal_dist.get(t, 0) * 100 for t in topics_union]
        topic_labels = [f"T{t}" for t in topics_union]
        
        fig.add_trace(
            go.Bar(name='Normal Period', x=topic_labels, y=normal_values),
            row=2, col=1
        )
        fig.add_trace(
            go.Bar(name='Campaign Period', x=topic_labels, y=campaign_values),
            row=2, col=1
        )
        
        # 3. Topic diversity over time (Shannon entropy)
        from scipy.stats import entropy
        
        weekly_diversity = (
            df_viz.groupby('week')
                .apply(lambda x: entropy(x['topic'].value_counts(normalize=True)))
                .reset_index(name='entropy')
        )

        # ✅ FIX: same Period-to-datetime issue here
        weekly_diversity['week_start'] = weekly_diversity['week'].dt.start_time
        weekly_diversity = weekly_diversity.sort_values('week_start')
        
        fig.add_trace(
            go.Scatter(
                x=weekly_diversity['week_start'],
                y=weekly_diversity['entropy'],
                mode='lines',
                name='Topic Diversity',
                line=dict(color='purple', width=2)
            ),
            row=3, col=1
        )
        
        # Add campaign periods to entropy plot
        for start_str, end_str in self.campaign_dates:
            fig.add_vrect(
                x0=start_str, x1=end_str,
                fillcolor="red", opacity=0.1,
                layer="below", line_width=0,
                row=3, col=1
            )
        
        # Update layout
        fig.update_layout(
            height=900,
            showlegend=True,
            title_text="BERTopic Analysis: Topic Evolution and Campaign Effects",
            barmode='group'
        )
        
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Post Count", row=1, col=1)
        fig.update_yaxes(title_text="Percentage", row=2, col=1)
        fig.update_yaxes(title_text="Shannon Entropy", row=3, col=1)
        
        fig.show()
        
        # Save static version
        self._create_static_visualizations()

    def _create_static_visualizations(self):
        """
        Create publication-quality static visualizations
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Topic distribution
        topic_counts = self.sample_df[self.sample_df['topic'] != -1]['topic'].value_counts().head(15)
        
        axes[0, 0].barh(range(len(topic_counts)), topic_counts.values)
        axes[0, 0].set_yticks(range(len(topic_counts)))
        axes[0, 0].set_yticklabels([f"Topic {t}" for t in topic_counts.index])
        axes[0, 0].set_xlabel('Number of Posts')
        axes[0, 0].set_title('Top 15 Topics by Volume')
        axes[0, 0].invert_yaxis()
        
        # 2. Campaign effect on topics
        shifts_df = self.analyze_campaign_effects()
        top_shifts = shifts_df.head(10)
        
        colors = ['red' if s < 0 else 'green' for s in top_shifts['shift']]
        axes[0, 1].barh(range(len(top_shifts)), top_shifts['shift'].values, color=colors)
        axes[0, 1].set_yticks(range(len(top_shifts)))
        axes[0, 1].set_yticklabels([f"T{row['topic_id']}" for _, row in top_shifts.iterrows()])
        axes[0, 1].set_xlabel('Percentage Point Change')
        axes[0, 1].set_title('Topic Shifts During Campaigns')
        axes[0, 1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        axes[0, 1].invert_yaxis()
        
        # 3. Time series of post volume
        daily_posts = self.sample_df.groupby('date').size()
        axes[1, 0].plot(daily_posts.index, daily_posts.values, alpha=0.7)
        
        # Mark campaigns
        for start_str, end_str in self.campaign_dates:
            start = pd.Timestamp(start_str)
            end = pd.Timestamp(end_str)
            axes[1, 0].axvspan(start, end, alpha=0.2, color='red')
        
        axes[1, 0].set_xlabel('Date')
        axes[1, 0].set_ylabel('Daily Post Count')
        axes[1, 0].set_title('Post Volume Over Time')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Topic probability distribution
        if len(self.probabilities.shape) > 1:
            avg_probs = self.probabilities.mean(axis=0)
            axes[1, 1].hist(avg_probs, bins=30, edgecolor='black')
            axes[1, 1].set_xlabel('Average Topic Probability')
            axes[1, 1].set_ylabel('Frequency')
            axes[1, 1].set_title('Topic Probability Distribution')
        
        plt.suptitle('BERTopic Analysis Results', fontsize=16, y=1.02)
        plt.tight_layout()
        plt.show()
    
    def export_results(self, output_dir='./bertopic_results/'):
        """
        Export analysis results for use in paper
        """
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nExporting results to {output_dir}")
        
        # 1. Topic information
        self.topic_info.to_csv(f'{output_dir}topic_info.csv', index=False)
        
        # 2. Campaign effects
        shifts_df = self.analyze_campaign_effects()
        shifts_df.to_csv(f'{output_dir}campaign_topic_shifts.csv', index=False)
        
        # 3. Sample of documents with topics
        sample_export = self.sample_df[['date', 'text', 'topic', 'is_campaign']].sample(1000)
        sample_export.to_csv(f'{output_dir}sample_documents_with_topics.csv', index=False)
        
        # 4. Summary statistics
        summary = {
            'total_documents': len(self.sample_df),
            'num_topics': len(set(self.topics)) - 1,
            'outliers': sum(1 for t in self.topics if t == -1),
            'campaign_documents': self.sample_df['is_campaign'].sum(),
            'normal_documents': (~self.sample_df['is_campaign']).sum(),
            'date_range': f"{self.sample_df['date'].min()} to {self.sample_df['date'].max()}"
        }
        
        pd.DataFrame([summary]).to_csv(f'{output_dir}summary_statistics.csv', index=False)
        
        print("Results exported successfully!")
        
        return output_dir



# ========================================================================
# NEW: Awareness / Sentiment / Purchase-Intent time-series + VAR + count ITS
# ========================================================================

    def _compute_sentiment(self, text: str) -> float:
        """Compute sentiment. Uses VADER if installed; otherwise uses a small lexicon."""
        try:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            sia = SentimentIntensityAnalyzer()
            return float(sia.polarity_scores(text or "").get("compound", 0.0))
        except Exception:
            toks = [t.lower() for t in _TOKEN_RE.findall(text or "")]
            if not toks:
                return 0.0
            pos = sum(1 for t in toks if t in _POS_WORDS)
            neg = sum(1 for t in toks if t in _NEG_WORDS)
            return (pos - neg) / max(1.0, (len(toks) ** 0.5))

    def _compute_purchase_intent(self, text: str) -> int:
        return 1 if _PURCHASE_RE.search(text or "") else 0

    def build_weekly_panel(
        self,
        sustain_topic_ids=None,
        sustain_keywords=("sustainable","ethical","greenwash","labor","fair trade","organic","climate","environment"),
        min_week_posts: int = 10,
        start_date=None,
        end_date=None,
    ):
        """Build weekly panel (continuous indices) for OLS VAR.

        Outputs:
          - SDI_topic: share of docs classified as sustainability topics (0..1)
          - Sentiment_mean: mean sentiment (continuous)
          - PurchaseIntent_rate: share of docs with purchase-intent language (0..1)
          - N_posts: weekly volume
          - Sustain_posts / Purchase_posts: weekly counts (for optional count ITS)
        """
        if getattr(self, "sample_df", None) is None:
            raise RuntimeError("Run fit_bertopic() first (it sets self.sample_df).")

        df = self.sample_df.copy()

        # Date filters
        if start_date is not None:
            df = df[df["date"] >= pd.to_datetime(start_date)]
        if end_date is not None:
            df = df[df["date"] <= pd.to_datetime(end_date)]

        # Post-level sentiment + purchase intent
        if "sentiment" not in df.columns:
            df["sentiment"] = df["text_clean"].apply(self._compute_sentiment)
        if "purchase_intent" not in df.columns:
            df["purchase_intent"] = df["text_clean"].apply(self._compute_purchase_intent)

        # Infer sustainability topics if not provided
        if sustain_topic_ids is None:
            sustain_topic_ids = []
            for tid in self.model.get_topics().keys():
                if tid == -1:
                    continue
                words = [w for w, _ in self.model.get_topic(tid)[:15]]
                joined = " ".join(words).lower()
                if any(kw.lower() in joined for kw in sustain_keywords):
                    sustain_topic_ids.append(tid)

        df["is_sustain_topic"] = df["topic"].isin(sustain_topic_ids).astype(int)

        # Weekly aggregation
        df["week"] = df["date"].dt.to_period("W").dt.start_time
        weekly = (
            df.groupby("week")
              .agg(
                  N_posts=("full_id", "size"),
                  SDI_topic=("is_sustain_topic", "mean"),
                  Sentiment_mean=("sentiment", "mean"),
                  PurchaseIntent_rate=("purchase_intent", "mean"),
                  Sustain_posts=("is_sustain_topic", "sum"),
                  Purchase_posts=("purchase_intent", "sum"),
              )
              .reset_index()
              .sort_values("week")
        )

        weekly = weekly[weekly["N_posts"] >= min_week_posts].copy()
        weekly["log_posts"] = np.log1p(weekly["N_posts"])

        self.weekly_panel_ = weekly
        self.sustain_topic_ids_ = list(sustain_topic_ids)
        return weekly

    def add_campaign_weeks_to_panel(self):
        """Flag campaign weeks on the weekly panel based on self.campaign_dates."""
        if not hasattr(self, "weekly_panel_"):
            raise RuntimeError("Run build_weekly_panel() first.")
        weekly = self.weekly_panel_.copy()
        weekly["is_campaign_week"] = 0
        for start_str, end_str in self.campaign_dates:
            start = pd.to_datetime(start_str)
            end = pd.to_datetime(end_str)
            weekly.loc[(weekly["week"] >= start) & (weekly["week"] <= end), "is_campaign_week"] = 1
        self.weekly_panel_ = weekly
        return weekly

    def run_var_analysis(self, maxlags: int = 8, ic: str = "aic"):
        """Fit OLS VAR on (SDI_topic, Sentiment_mean, PurchaseIntent_rate)."""
        if not hasattr(self, "weekly_panel_"):
            raise RuntimeError("Run build_weekly_panel() first.")

        df = self.weekly_panel_[["SDI_topic", "Sentiment_mean", "PurchaseIntent_rate"]].copy()
        df = df + np.random.normal(scale=1e-9, size=df.shape)  # avoid singularities

        model = VAR(df)
        sel = model.select_order(maxlags=maxlags)
        p = sel.selected_orders.get(ic, 2) or 2
        res = model.fit(p)

        granger = {
            "SDI -> Sentiment": res.test_causality("Sentiment_mean", ["SDI_topic"]).pvalue,
            "SDI -> PurchaseIntent": res.test_causality("PurchaseIntent_rate", ["SDI_topic"]).pvalue,
            "Sentiment -> SDI": res.test_causality("SDI_topic", ["Sentiment_mean"]).pvalue,
            "PurchaseIntent -> SDI": res.test_causality("SDI_topic", ["PurchaseIntent_rate"]).pvalue,
        }

        self.var_results_ = res
        self.var_lag_order_ = p
        self.var_granger_pvalues_ = granger
        return res, p, granger

    def fit_count_its(self, outcome: str = "Sustain_posts", use_nb_if_overdispersed: bool = True):
        """Optional robustness: Poisson/NB ITS on weekly counts with offset(log_posts)."""
        if not hasattr(self, "weekly_panel_"):
            raise RuntimeError("Run build_weekly_panel() first.")
        weekly = self.weekly_panel_.copy()

        if "is_campaign_week" not in weekly.columns:
            raise RuntimeError("Run add_campaign_weeks_to_panel() first.")

        if weekly["is_campaign_week"].sum() == 0:
            raise RuntimeError("No campaign weeks flagged in weekly panel.")

        w = weekly.sort_values("week").reset_index(drop=True).copy()
        w["t"] = np.arange(len(w))
        t0 = int(w.loc[w["is_campaign_week"] == 1, "t"].min())
        w["post"] = (w["t"] >= t0).astype(int)
        w["time_after"] = (w["t"] - t0) * w["post"]

        y = w[outcome].astype(float)
        X = sm.add_constant(w[["t", "post", "time_after"]])
        offset = w["log_posts"]

        pois = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
        disp = float(pois.pearson_chi2 / max(1, pois.df_resid))

        nb = None
        if use_nb_if_overdispersed and disp > 1.5:
            nb = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=offset).fit()

        self.count_its_results_ = {"poisson": pois, "negative_binomial": nb, "dispersion": disp}
        return self.count_its_results_

    def run_full_pipeline(self, sample_size: int = 10000, nr_topics='auto', output_dir: str = './bertopic_results/'):
        """Convenience method: run full topic pipeline + exports."""
        self.load_data()
        self.fit_bertopic(sample_size=sample_size, nr_topics=nr_topics)
        shifts = self.analyze_campaign_effects()
        coherence = self.calculate_topic_coherence()
        try:
            self.visualize_topic_evolution()
        except Exception as e:
            print("Visualization skipped:", e)
        out = self.export_results(output_dir=output_dir)
        return {"shifts": shifts, "coherence": coherence, "output_dir": out}


def main():
    parser = argparse.ArgumentParser(description="Reddit BERTopic fast fashion analysis (+ VAR/ITS)")
    parser.add_argument("--submissions", type=str, required=True, help="Path to submissions CSV")
    parser.add_argument("--comments", type=str, required=True, help="Path to comments CSV")
    parser.add_argument("--output_dir", type=str, default="./bertopic_results/", help="Output directory")
    parser.add_argument("--min_topic_size", type=int, default=30, help="BERTopic min cluster size")
    parser.add_argument("--sample_size", type=int, default=10000, help="Docs used to fit BERTopic")
    parser.add_argument("--min_week_posts", type=int, default=10, help="Min weekly volume for VAR/ITS panel")
    args = parser.parse_args()

    analyzer = RedditBERTopicAnalyzer(
        submissions_path=args.submissions,
        comments_path=args.comments,
        min_topic_size=args.min_topic_size
    )

    # 1) BERTopic pipeline
    analyzer.run_full_pipeline(sample_size=args.sample_size, output_dir=args.output_dir)

    # 2) Weekly panel + VAR + (optional) count ITS
    try:
        weekly = analyzer.build_weekly_panel(min_week_posts=args.min_week_posts)
        weekly = analyzer.add_campaign_weeks_to_panel()

        # Save weekly panel
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        weekly.to_csv(Path(args.output_dir) / "weekly_panel_sdi_sentiment_purchase.csv", index=False)

        # VAR
        var_res, lag_p, granger = analyzer.run_var_analysis()
        with open(Path(args.output_dir) / "var_summary.txt", "w", encoding="utf-8") as f:
            f.write(str(var_res.summary()))
            f.write(f"\n\nSelected lag order (AIC): {lag_p}\n")
            f.write("Granger p-values:\n")
            for k, v in granger.items():
                f.write(f"  {k}: {float(v):.6g}\n")

        # Count ITS
        its = analyzer.fit_count_its(outcome="Sustain_posts")
        with open(Path(args.output_dir) / "count_its_summary.txt", "w", encoding="utf-8") as f:
            f.write(f"Dispersion (Poisson Pearson chi2/df): {its['dispersion']:.3f}\n\n")
            f.write("POISSON GLM ITS\n")
            f.write(str(its["poisson"].summary()))
            if its["negative_binomial"] is not None:
                f.write("\n\nNEGATIVE BINOMIAL GLM ITS\n")
                f.write(str(its["negative_binomial"].summary()))
    except Exception as e:
        print("Weekly VAR/ITS block skipped:", e)


if __name__ == "__main__":
    main()
