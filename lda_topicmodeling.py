# ============================================
# 5. BERTOPIC MODELING
# ============================================
#!/usr/bin/env python3
"""
Simplified Topic Modeling for Fast Fashion Discourse
Using LDA for topic extraction and tracking during campaigns
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# NLP and topic modeling
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from sklearn.preprocessing import normalize
import re

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Loading data for topic modeling...")
# Load datasets
submissions_df = pd.read_csv('.//data/submissions.csv', 
                            on_bad_lines='skip', engine='python')
comments_df = pd.read_csv('.//data/comments.csv',
                         on_bad_lines='skip', engine='python')

# Convert dates
submissions_df['date'] = pd.to_datetime(submissions_df['date'])
comments_df['date'] = pd.to_datetime(comments_df['date'])

print(f"Loaded {len(submissions_df)} submissions and {len(comments_df)} comments")

# Define campaign periods
campaign_periods = [
    ('2019-04-24', '2019-05-15', 'Fashion Revolution 2019'),
    ('2020-04-20', '2020-05-10', 'Fashion Revolution 2020'),
    ('2021-04-19', '2021-05-09', 'Fashion Revolution 2021'),
    ('2022-04-18', '2022-05-08', 'Fashion Revolution 2022'),
    ('2023-04-24', '2023-05-14', 'Fashion Revolution 2023'),
]

# ========================================
# TEXT PREPROCESSING
# ========================================

def preprocess_text(text):
    """Clean and preprocess text for topic modeling"""
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www.\S+', '', text)
    
    # Remove special characters but keep spaces
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra spaces
    text = ' '.join(text.split())
    
    return text

# Prepare text data
print("\nPreparing text data for topic modeling...")
submissions_df['clean_text'] = (submissions_df['title'].fillna('') + ' ' + 
                                submissions_df['selftext'].fillna('')).apply(preprocess_text)

# Filter out very short texts
submissions_df = submissions_df[submissions_df['clean_text'].str.len() > 20]

# Mark campaign periods
submissions_df['during_campaign'] = False
submissions_df['campaign_name'] = ''

for start, end, name in campaign_periods:
    mask = (submissions_df['date'] >= pd.to_datetime(start)) & \
           (submissions_df['date'] <= pd.to_datetime(end))
    submissions_df.loc[mask, 'during_campaign'] = True
    submissions_df.loc[mask, 'campaign_name'] = name

print(f"Documents during campaigns: {submissions_df['during_campaign'].sum()}")
print(f"Documents outside campaigns: {(~submissions_df['during_campaign']).sum()}")

# ========================================
# TOPIC MODELING WITH LDA
# ========================================

# Custom stop words for fashion context
custom_stops = [
    'fashion', 'clothing', 'clothes', 'wear', 'wearing', 'worn',
    'buy', 'bought', 'buying', 'shop', 'shopping', 'store',
    'brand', 'brands', 'company', 'companies', 'business',
    'like', 'really', 'just', 'know', 'think', 'want', 'need',
    'good', 'great', 'new', 'old', 'get', 'got', 'make', 'made',
    'https', 'http', 'www', 'com', 'reddit', 'post', 'comment'
]

# Create document-term matrix
print("\nCreating document-term matrix...")
vectorizer = CountVectorizer(
    max_features=100,
    min_df=5,
    max_df=0.8,
    stop_words='english',
    ngram_range=(1, 2)
)

# Add custom stop words
all_stops = list(vectorizer.get_stop_words()) + custom_stops if hasattr(vectorizer, 'get_stop_words') else custom_stops
vectorizer.stop_words = all_stops

doc_term_matrix = vectorizer.fit_transform(submissions_df['clean_text'])
feature_names = vectorizer.get_feature_names_out()

# Fit LDA model
print("\nFitting LDA topic model...")
n_topics = 15
lda = LatentDirichletAllocation(
    n_components=n_topics,
    random_state=42,
    max_iter=50,
    learning_method='batch',
    n_jobs=-1
)

doc_topics = lda.fit_transform(doc_term_matrix)

# Get dominant topic for each document
submissions_df['topic'] = doc_topics.argmax(axis=1)
submissions_df['topic_prob'] = doc_topics.max(axis=1)

# ========================================
# TOPIC ANALYSIS
# ========================================

def get_top_words(model, feature_names, n_top_words=10):
    """Extract top words for each topic"""
    topics = {}
    for topic_idx, topic in enumerate(model.components_):
        top_indices = topic.argsort()[-n_top_words:][::-1]
        top_words = [feature_names[i] for i in top_indices]
        topics[topic_idx] = top_words
    return topics

# Extract topics
topic_words = get_top_words(lda, feature_names, 10)

print("\n" + "="*60)
print("DISCOVERED TOPICS")
print("="*60)

for topic_id, words in topic_words.items():
    print(f"\nTopic {topic_id}: {', '.join(words[:5])}")

# ========================================
# CAMPAIGN VS NORMAL DISCOURSE ANALYSIS
# ========================================

print("\n" + "="*60)
print("DISCOURSE CHANGES DURING CAMPAIGNS")
print("="*60)

# Compare topic distributions
campaign_docs = submissions_df[submissions_df['during_campaign'] == True]
normal_docs = submissions_df[submissions_df['during_campaign'] == False]

campaign_dist = campaign_docs['topic'].value_counts(normalize=True).sort_index()
normal_dist = normal_docs['topic'].value_counts(normalize=True).sort_index()

# Ensure all topics are represented
for i in range(n_topics):
    if i not in campaign_dist.index:
        campaign_dist[i] = 0
    if i not in normal_dist.index:
        normal_dist[i] = 0

campaign_dist = campaign_dist.sort_index()
normal_dist = normal_dist.sort_index()

# Calculate differences
topic_shift = campaign_dist - normal_dist

print("\nTopics MORE prevalent during campaigns:")
for topic_id in topic_shift.nlargest(5).index:
    keywords = ', '.join(topic_words[topic_id][:5])
    print(f"  Topic {topic_id}: {keywords}")
    print(f"    During campaigns: {campaign_dist[topic_id]:.1%}")
    print(f"    Normal period: {normal_dist[topic_id]:.1%}")
    print(f"    Change: {topic_shift[topic_id]:+.1%}")

print("\nTopics LESS prevalent during campaigns:")
for topic_id in topic_shift.nsmallest(5).index:
    keywords = ', '.join(topic_words[topic_id][:5])
    print(f"  Topic {topic_id}: {keywords}")
    print(f"    During campaigns: {campaign_dist[topic_id]:.1%}")
    print(f"    Normal period: {normal_dist[topic_id]:.1%}")
    print(f"    Change: {topic_shift[topic_id]:+.1%}")

# ========================================
# TEMPORAL TOPIC EVOLUTION
# ========================================

# Aggregate topics by month
monthly_topics = submissions_df.groupby([pd.Grouper(key='date', freq='M'), 'topic']).size()
monthly_topics = monthly_topics.unstack(fill_value=0)

# Normalize to get proportions
monthly_topics_norm = monthly_topics.div(monthly_topics.sum(axis=1), axis=0)

# ========================================
# VISUALIZATIONS
# ========================================

# Create comprehensive visualization
fig = plt.figure(figsize=(20, 12))

# 1. Topic distribution comparison
ax1 = plt.subplot(2, 3, 1)
x = np.arange(n_topics)
width = 0.35
bars1 = ax1.bar(x - width/2, campaign_dist.values, width, label='During Campaigns', 
                color='red', alpha=0.7)
bars2 = ax1.bar(x + width/2, normal_dist.values, width, label='Normal Period', 
                color='blue', alpha=0.7)
ax1.set_xlabel('Topic ID')
ax1.set_ylabel('Proportion')
ax1.set_title('Topic Distribution: Campaign vs Normal', fontweight='bold')
ax1.set_xticks(x)
ax1.legend()
ax1.grid(True, alpha=0.3)

# 2. Topic shifts
ax2 = plt.subplot(2, 3, 2)
colors = ['red' if x > 0 else 'blue' for x in topic_shift.values]
bars = ax2.bar(range(n_topics), topic_shift.values, color=colors, alpha=0.7)
ax2.set_xlabel('Topic ID')
ax2.set_ylabel('Change in Proportion')
ax2.set_title('Topic Shifts During Campaigns', fontweight='bold')
ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax2.grid(True, alpha=0.3)

# 3. Topic evolution over time (top 5 topics)
ax3 = plt.subplot(2, 3, 3)
top_topics_overall = submissions_df['topic'].value_counts().head(5).index
for topic_id in top_topics_overall:
    if topic_id in monthly_topics_norm.columns:
        ax3.plot(monthly_topics_norm.index, monthly_topics_norm[topic_id], 
                label=f'Topic {topic_id}', marker='o', markersize=3)

# Add campaign periods
for start, end, name in campaign_periods:
    start_date = pd.to_datetime(start)
    end_date = pd.to_datetime(end)
    ax3.axvspan(start_date, end_date, alpha=0.2, color='red')

ax3.set_xlabel('Date')
ax3.set_ylabel('Topic Proportion')
ax3.set_title('Topic Evolution Over Time (Top 5)', fontweight='bold')
ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
ax3.grid(True, alpha=0.3)
plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)

# 4. Topic coherence heatmap
ax4 = plt.subplot(2, 3, 4)
# Calculate topic similarity based on word distributions
topic_similarity = np.corrcoef(lda.components_)
im = ax4.imshow(topic_similarity, cmap='RdBu_r', aspect='auto', vmin=-1, vmax=1)
ax4.set_xlabel('Topic')
ax4.set_ylabel('Topic')
ax4.set_title('Topic Similarity Matrix', fontweight='bold')
plt.colorbar(im, ax=ax4)

# 5. Campaign impact on engagement
ax5 = plt.subplot(2, 3, 5)
# Calculate average engagement by topic and campaign status
engagement_data = []
for campaign in [True, False]:
    mask = submissions_df['during_campaign'] == campaign
    avg_engagement = submissions_df[mask].groupby('topic')['score'].mean()
    engagement_data.append(avg_engagement)

campaign_engagement = engagement_data[0]
normal_engagement = engagement_data[1]

# Plot top 10 topics by overall frequency
top_10_topics = submissions_df['topic'].value_counts().head(10).index
x_pos = np.arange(len(top_10_topics))
width = 0.35

campaign_values = [campaign_engagement.get(t, 0) for t in top_10_topics]
normal_values = [normal_engagement.get(t, 0) for t in top_10_topics]

ax5.bar(x_pos - width/2, campaign_values, width, label='During Campaigns', 
        color='red', alpha=0.7)
ax5.bar(x_pos + width/2, normal_values, width, label='Normal Period', 
        color='blue', alpha=0.7)
ax5.set_xlabel('Topic ID')
ax5.set_ylabel('Average Score')
ax5.set_title('Engagement by Topic: Campaign vs Normal', fontweight='bold')
ax5.set_xticks(x_pos)
ax5.set_xticklabels(top_10_topics)
ax5.legend()
ax5.grid(True, alpha=0.3)

# 6. Word cloud alternative - Top words per topic
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')
text_summary = "TOP WORDS PER TOPIC (Campaign-Relevant)\n" + "="*40 + "\n\n"

# Focus on topics that change during campaigns
significant_topics = topic_shift.abs().nlargest(5).index
for i, topic_id in enumerate(significant_topics):
    words = ', '.join(topic_words[topic_id][:7])
    change = topic_shift[topic_id]
    direction = "↑" if change > 0 else "↓"
    text_summary += f"Topic {topic_id} ({direction}{abs(change):.1%}):\n{words}\n\n"

ax6.text(0.1, 0.9, text_summary, transform=ax6.transAxes,
         fontsize=10, verticalalignment='top', fontfamily='monospace')

plt.tight_layout()
plt.savefig('.//outputs/topic_analysis_lda.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved topic analysis visualization")

# ========================================
# SAVE RESULTS
# ========================================

print("\n" + "="*60)
print("SAVING TOPIC ANALYSIS RESULTS")
print("="*60)

# Save topic assignments
topic_results = submissions_df[['date', 'title', 'topic', 'topic_prob', 
                                'during_campaign', 'campaign_name']]
topic_results.to_csv('.//outputs/document_topics_lda.csv', index=False)
print("✓ Saved document-level topic assignments")

# Save topic keywords
topic_keywords_df = pd.DataFrame.from_dict(topic_words, orient='index')
topic_keywords_df.columns = [f'word_{i+1}' for i in range(topic_keywords_df.shape[1])]
topic_keywords_df.index.name = 'topic_id'
topic_keywords_df.to_csv('.//outputs/topic_keywords.csv')
print("✓ Saved topic keywords")

# Save topic distributions
distributions = pd.DataFrame({
    'topic_id': range(n_topics),
    'campaign_proportion': campaign_dist.values,
    'normal_proportion': normal_dist.values,
    'change': topic_shift.values
})
distributions['keywords'] = distributions['topic_id'].apply(
    lambda x: ', '.join(topic_words[x][:5])
)
distributions = distributions.sort_values('change', ascending=False)
distributions.to_csv('.//outputs/topic_distributions.csv', index=False)
print("✓ Saved topic distribution analysis")

# Save temporal evolution
monthly_topics_norm.to_csv('.//outputs/topics_over_time_monthly.csv')
print("✓ Saved monthly topic evolution")

print("\n" + "="*60)
print("TOPIC MODELING COMPLETE")
print("="*60)
print(f"\nKey Findings:")
print(f"- Identified {n_topics} distinct topics in discourse")
print(f"- {submissions_df['during_campaign'].sum()} documents during campaigns")
print(f"- Top shifting topics during campaigns:")
for topic_id in topic_shift.abs().nlargest(3).index:
    direction = "increase" if topic_shift[topic_id] > 0 else "decrease"
    print(f"  • Topic {topic_id}: {abs(topic_shift[topic_id]):.1%} {direction}")

print("\nAll results saved to .//outputs/")