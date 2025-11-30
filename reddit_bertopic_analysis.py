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
from datetime import datetime, timedelta
import warnings
import html
warnings.filterwarnings('ignore')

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

def main():
    """
    Main execution function
    """
    parser = argparse.ArgumentParser(description="Reddit BERTopic Analysis")
    parser.add_argument("--submissions", type=str, required=True,
                        help="Path to submissions CSV")
    parser.add_argument("--comments", type=str, required=True,
                        help="Path to comments CSV")
    parser.add_argument("--min_topic_size", type=int, default=30)
    parser.add_argument("--sample_size", type=int, default=10000)

    args = parser.parse_args()

    print("="*60)
    print("REDDIT FAST FASHION BERTOPIC ANALYSIS")
    print("="*60)
    
    analyzer = RedditBERTopicAnalyzer(
        submissions_path=args.submissions,
        comments_path=args.comments,
        min_topic_size=args.min_topic_size
    )
    
    # Load data
    df = analyzer.load_data()
    
    # Fit BERTopic model
    # Note: For large datasets, you might want to sample
    model = analyzer.fit_bertopic(sample_size=args.sample_size)  # Adjust or remove sample_size
    
    # Analyze campaign effects
    shifts = analyzer.analyze_campaign_effects()
    
    # Calculate coherence
    coherence = analyzer.calculate_topic_coherence()
    
    # Create visualizations
    analyzer.visualize_topic_evolution()
    
    # Export results
    output_dir = analyzer.export_results()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE")
    print("="*60)
    print(f"Results saved to: {output_dir}")
    
    return analyzer

if __name__ == "__main__":
    analyzer = main()
