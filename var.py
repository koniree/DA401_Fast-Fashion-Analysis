# ============================================
# VECTOR AUTOREGRESSION (VAR) MODELS
# ============================================

"""
Vector Autoregression (VAR) Analysis for Fast Fashion Discourse
Examines bidirectional relationships between discourse metrics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Statistical imports
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from scipy import stats

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

print("Loading data...")
# Load datasets with error handling for malformed rows
try:
    submissions_df = pd.read_csv('./data/submissions.csv',
                                 on_bad_lines='skip',
                                 engine='python')
except:
    submissions_df = pd.read_csv('./data/submissions.csv',
                                 error_bad_lines=False,
                                 warn_bad_lines=False)

try:    
    comments_df = pd.read_csv('./data/comments.csv',
                             on_bad_lines='skip',
                             engine='python')
except:
    comments_df = pd.read_csv('./data/comments.csv',
                             error_bad_lines=False,
                             warn_bad_lines=False)

# Convert dates
submissions_df['date'] = pd.to_datetime(submissions_df['date'])
comments_df['date'] = pd.to_datetime(comments_df['date'])

print(f"Loaded {len(submissions_df)} submissions and {len(comments_df)} comments")
print(f"Date range: {submissions_df['date'].min()} to {submissions_df['date'].max()}")

# ========================================
# PART 1: DATA PREPARATION
# ========================================

def calculate_simple_sentiment(text):
    """Simple sentiment approximation based on keywords"""
    if pd.isna(text):
        return 0
    
    text_lower = text.lower()
    
    # Positive keywords
    positive_words = ['good', 'great', 'love', 'awesome', 'excellent', 'happy', 
                     'sustainable', 'ethical', 'quality', 'beautiful', 'amazing',
                     'support', 'eco', 'responsible', 'fair']
    
    # Negative keywords  
    negative_words = ['bad', 'terrible', 'hate', 'awful', 'poor', 'cheap',
                     'fast fashion', 'waste', 'exploitation', 'unethical', 
                     'greenwashing', 'problem', 'pollute', 'harm']
    
    pos_count = sum(1 for word in positive_words if word in text_lower)
    neg_count = sum(1 for word in negative_words if word in text_lower)
    
    # Simple sentiment score (-1 to 1)
    if pos_count + neg_count == 0:
        return 0
    return (pos_count - neg_count) / (pos_count + neg_count)

def prepare_time_series_data(submissions_df, comments_df, frequency='W'):
    """
    Prepare aggregated time series data for VAR analysis
    """
    print(f"\nPreparing time series data at {frequency} frequency...")
    
    # Calculate sentiment
    print("Calculating sentiment scores...")
    submissions_df['sentiment'] = submissions_df['selftext'].apply(calculate_simple_sentiment)
    comments_df['sentiment'] = comments_df['body'].apply(calculate_simple_sentiment)
    
    # Aggregate submissions data
    submissions_agg = submissions_df.groupby(pd.Grouper(key='date', freq=frequency)).agg({
        'id': 'count',  # Post volume
        'sentiment': 'mean',  # Average sentiment
        'score': 'mean',  # Average engagement score
        'num_comments': 'sum',  # Total comments
        'sustainability_discussion': 'mean'  # Topic relevance
    }).rename(columns={
        'id': 'post_volume',
        'sentiment': 'post_sentiment',
        'score': 'avg_score',
        'num_comments': 'total_comments',
        'sustainability_discussion': 'topic_score'
    })
    
    # Aggregate comments data
    comments_agg = comments_df.groupby(pd.Grouper(key='date', freq=frequency)).agg({
        'id': 'count',  # Comment volume
        'sentiment': 'mean',  # Average sentiment
        'text_length': 'mean'  # Average engagement depth
    }).rename(columns={
        'id': 'comment_volume',
        'sentiment': 'comment_sentiment',
        'text_length': 'avg_comment_length'
    })
    
    # Combine datasets
    ts_data = pd.merge(submissions_agg, comments_agg, left_index=True, right_index=True, how='outer')
    ts_data = ts_data.fillna(0)
    
    # Calculate composite metrics for VAR
    ts_data['PostVolume'] = ts_data['post_volume'] + (ts_data['comment_volume'] / 10)  # Weighted volume
    ts_data['Sentiment'] = (ts_data['post_sentiment'] + ts_data['comment_sentiment']) / 2  # Average sentiment
    ts_data['TopicScore'] = ts_data['topic_score']  # Topic relevance score
    
    return ts_data

# Prepare weekly time series
ts_data = prepare_time_series_data(submissions_df, comments_df, frequency='W')

# Define key awareness campaign periods
campaign_periods = [
    ('2019-04-24', '2019-05-15', 'Fashion Revolution Week 2019'),
    ('2020-04-20', '2020-05-10', 'Fashion Revolution Week 2020'),
    ('2021-04-19', '2021-05-09', 'Fashion Revolution Week 2021'),
    ('2022-04-18', '2022-05-08', 'Fashion Revolution Week 2022'),
    ('2023-04-24', '2023-05-14', 'Fashion Revolution Week 2023'),
]

# ========================================
# PART 2: VAR MODEL ANALYSIS
# ========================================

def test_stationarity(series, name):
    """Test for stationarity using Augmented Dickey-Fuller test"""
    result = adfuller(series.dropna(), autolag='AIC')
    print(f"\nADF Test for {name}:")
    print(f"  ADF Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.4f}")
    
    if result[1] <= 0.05:
        print(f"  → {name} is stationary")
        return True
    else:
        print(f"  → {name} is non-stationary (needs differencing)")
        return False

def make_stationary(df, columns):
    """Make series stationary if needed"""
    df_stationary = df[columns].copy()
    diff_flags = {}
    
    for col in columns:
        if not test_stationarity(df_stationary[col], col):
            df_stationary[col] = df_stationary[col].diff()
            diff_flags[col] = True
            print(f"  Differenced {col}")
        else:
            diff_flags[col] = False
    
    return df_stationary.dropna(), diff_flags

def run_var_analysis(ts_data, variables=['PostVolume', 'Sentiment', 'TopicScore']):
    """
    Run comprehensive VAR analysis
    """
    print("\n" + "="*60)
    print("VECTOR AUTOREGRESSION (VAR) ANALYSIS")
    print("="*60)
    
    # Select variables and make stationary
    data = ts_data[variables].copy()
    data_stationary, diff_flags = make_stationary(data, variables)
    
    # Determine optimal lag order
    model = VAR(data_stationary)
    lag_order_results = model.select_order(maxlags=12)
    print(f"\nOptimal lag order selection:")
    print(lag_order_results.summary())
    optimal_lag = lag_order_results.aic
    print(f"Selected lag order (AIC): {optimal_lag}")
    
    # Fit VAR model
    var_model = model.fit(optimal_lag)
    print("\nVAR Model Summary:")
    print(var_model.summary())
    
    # Granger causality tests
    print("\n" + "="*60)
    print("GRANGER CAUSALITY TESTS")
    print("Testing whether external awareness signals predict discourse changes")
    print("="*60)
    
    causality_results = {}
    for target in variables:
        print(f"\nTesting causality for {target}:")
        for predictor in variables:
            if target != predictor:
                try:
                    gc_test = grangercausalitytests(
                        data_stationary[[target, predictor]], 
                        maxlag=optimal_lag, 
                        verbose=False
                    )
                    # Get p-value for optimal lag
                    p_value = gc_test[optimal_lag][0]['ssr_ftest'][1]
                    causality_results[f"{predictor}→{target}"] = p_value
                    
                    if p_value < 0.05:
                        print(f"  ✓ {predictor} → {target}: p={p_value:.4f} (SIGNIFICANT)")
                    else:
                        print(f"  ✗ {predictor} → {target}: p={p_value:.4f}")
                except Exception as e:
                    print(f"  Error testing {predictor} → {target}: {e}")
    
    # Impulse Response Functions
    irf = var_model.irf(periods=20)
    
    # Forecast Error Variance Decomposition
    fevd = var_model.fevd(periods=20)
    
    return var_model, irf, fevd, causality_results, optimal_lag

# Run VAR analysis
var_model, irf, fevd, causality_results, optimal_lag = run_var_analysis(
    ts_data, 
    variables=['PostVolume', 'Sentiment', 'TopicScore']
)

# ========================================
# PART 3: VISUALIZATIONS
# ========================================

# Create comprehensive figure
fig, axes = plt.subplots(4, 3, figsize=(18, 16))

# Row 1: Time series with campaign periods
for idx, var in enumerate(['PostVolume', 'Sentiment', 'TopicScore']):
    ax = axes[0, idx]
    ax.plot(ts_data.index, ts_data[var], color=f'C{idx}', linewidth=1.5)
    ax.set_title(f'{var} Over Time', fontsize=12, fontweight='bold')
    ax.set_xlabel('Date')
    ax.set_ylabel(var)
    
    # Highlight campaign periods
    for start, end, name in campaign_periods:
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)
        ax.axvspan(start_date, end_date, alpha=0.2, color='red')
    
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='x', rotation=45)

# Row 2: Impulse Response Functions
for shock_idx, shock_var in enumerate(['PostVolume', 'Sentiment', 'TopicScore']):
    ax = axes[1, shock_idx]
    periods = range(21)
    
    for response_idx, response_var in enumerate(['PostVolume', 'Sentiment', 'TopicScore']):
        irf_values = irf.irfs[:, response_idx, shock_idx]
        ax.plot(periods, irf_values, label=response_var, marker='o', markersize=3)
    
    ax.set_title(f'IRF: Response to {shock_var} Shock', fontsize=12, fontweight='bold')
    ax.set_xlabel('Periods')
    ax.set_ylabel('Response')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='-', linewidth=0.5)

# Row 3: Forecast Error Variance Decomposition
for idx, var in enumerate(['PostVolume', 'Sentiment', 'TopicScore']):
    ax = axes[2, idx]
    fevd_data = fevd.decomp[idx][-1]  # Last period decomposition
    
    bars = ax.bar(['PostVolume', 'Sentiment', 'TopicScore'], fevd_data, color=['C0', 'C1', 'C2'])
    ax.set_title(f'FEVD: {var}', fontsize=12, fontweight='bold')
    ax.set_ylabel('Variance Contribution')
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# Row 4: Campaign Effect Analysis
ax = axes[3, 0]
# Calculate average metrics during vs outside campaigns
campaign_mask = pd.Series(False, index=ts_data.index)
for start, end, _ in campaign_periods:
    mask = (ts_data.index >= pd.to_datetime(start)) & (ts_data.index <= pd.to_datetime(end))
    campaign_mask |= mask

campaign_avg = ts_data[campaign_mask][['PostVolume', 'Sentiment', 'TopicScore']].mean()
normal_avg = ts_data[~campaign_mask][['PostVolume', 'Sentiment', 'TopicScore']].mean()

x = np.arange(3)
width = 0.35
bars1 = ax.bar(x - width/2, campaign_avg, width, label='During Campaigns', color='red', alpha=0.7)
bars2 = ax.bar(x + width/2, normal_avg, width, label='Normal Period', color='blue', alpha=0.7)

ax.set_xlabel('Metrics')
ax.set_title('Average Metrics: Campaign vs Normal', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(['PostVolume', 'Sentiment', 'TopicScore'])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# Causality Matrix Heatmap
ax = axes[3, 1]
# Create causality matrix
vars = ['PostVolume', 'Sentiment', 'TopicScore']
causality_matrix = np.ones((3, 3))
for i, target in enumerate(vars):
    for j, predictor in enumerate(vars):
        if i != j:
            key = f"{predictor}→{target}"
            if key in causality_results:
                causality_matrix[i, j] = causality_results[key]

im = ax.imshow(causality_matrix, cmap='RdYlGn_r', vmin=0, vmax=0.1)
ax.set_xticks(np.arange(3))
ax.set_yticks(np.arange(3))
ax.set_xticklabels(vars, rotation=45)
ax.set_yticklabels(vars)
ax.set_xlabel('Predictor')
ax.set_ylabel('Target')
ax.set_title('Granger Causality P-values', fontsize=12, fontweight='bold')

# Add text annotations
for i in range(3):
    for j in range(3):
        if i != j:
            text = ax.text(j, i, f'{causality_matrix[i, j]:.3f}',
                          ha="center", va="center", color="black", fontsize=10)

plt.colorbar(im, ax=ax)

# Summary Statistics
ax = axes[3, 2]
ax.axis('off')
summary_text = f"""
VAR MODEL SUMMARY

Optimal Lag Order: {optimal_lag}

Significant Relationships:
"""
for rel, pval in sorted(causality_results.items(), key=lambda x: x[1]):
    if pval < 0.05:
        summary_text += f"\n{rel}: p={pval:.4f} ✓"

summary_text += f"""

Campaign Periods Analyzed: {len(campaign_periods)}

Data Range:
{ts_data.index.min().strftime('%Y-%m-%d')} to 
{ts_data.index.max().strftime('%Y-%m-%d')}

Total Observations: {len(ts_data)}
"""

ax.text(0.1, 0.9, summary_text, transform=ax.transAxes,
        fontsize=11, verticalalignment='top', fontfamily='monospace')

plt.tight_layout()
plt.savefig('./outputs/var_analysis_comprehensive.png', dpi=150, bbox_inches='tight')
print("\n✓ Saved comprehensive VAR analysis visualization")

# ========================================
# PART 4: SAVE RESULTS
# ========================================

print("\n" + "="*60)
print("SAVING RESULTS")
print("="*60)

# Save VAR causality results
var_results = pd.DataFrame({
    'Relationship': list(causality_results.keys()),
    'P_Value': list(causality_results.values()),
    'Significant': [p < 0.05 for p in causality_results.values()]
})
var_results = var_results.sort_values('P_Value')
var_results.to_csv('./outputs/var_causality_results.csv', index=False)
print(f"✓ Saved VAR causality results")

# Save time series data
ts_data.to_csv('./outputs/time_series_data.csv')
print(f"✓ Saved time series data")

# Save model diagnostics
diagnostics = {
    'optimal_lag': optimal_lag,
    'aic': var_model.aic,
    'bic': var_model.bic,
    'hqic': var_model.hqic,
    'log_likelihood': var_model.llf,
    'n_obs': var_model.nobs,
    'df_model': var_model.df_model,
    'df_resid': var_model.df_resid
}

diagnostics_df = pd.DataFrame([diagnostics])
diagnostics_df.to_csv('./outputs/var_model_diagnostics.csv', index=False)
print(f"✓ Saved model diagnostics")

# Campaign effect analysis
campaign_effect = pd.DataFrame({
    'Metric': ['PostVolume', 'Sentiment', 'TopicScore'],
    'During_Campaign': ts_data[campaign_mask][['PostVolume', 'Sentiment', 'TopicScore']].mean().values,
    'Normal_Period': ts_data[~campaign_mask][['PostVolume', 'Sentiment', 'TopicScore']].mean().values
})
campaign_effect['Percent_Change'] = ((campaign_effect['During_Campaign'] - campaign_effect['Normal_Period']) / 
                                     campaign_effect['Normal_Period'] * 100)
campaign_effect.to_csv('./outputs/campaign_effect_analysis.csv', index=False)
print(f"✓ Saved campaign effect analysis")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
print("\nKey Findings:")
print(f"- Identified {sum([p < 0.05 for p in causality_results.values()])} significant causal relationships")
print(f"- Optimal lag order: {optimal_lag} periods")

# Print significant relationships
print("\nSignificant Bidirectional Relationships:")
for rel, pval in sorted(causality_results.items(), key=lambda x: x[1]):
    if pval < 0.05:
        predictor, target = rel.split('→')
        print(f"  • {predictor} predicts {target} (p={pval:.4f})")

# Print campaign effects
print("\nCampaign Effects on Discourse:")
for _, row in campaign_effect.iterrows():
    print(f"  • {row['Metric']}: {row['Percent_Change']:+.1f}% change during campaigns")

print(f"\nAll results saved to ./outputs/")