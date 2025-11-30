#!/usr/bin/env python3
"""
Interrupted Time Series & Discourse Analysis
For Fast Fashion Campaign Research

Implements:
1. ITS analysis with segmented regression for each brand
2. Discourse intensity measurement during campaign periods
3. Trend analysis and statistical testing
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from scipy import stats
from statsmodels.tsa.stattools import adfuller
from statsmodels.regression.linear_model import OLS
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)

# ============================================================================
# BRAND CONFIGURATION
# ============================================================================

BRANDS = ['shein', 'zara', 'H&amp;M', 'forever 21', 'uniqlo', 'primark', 'fashion nova']

CAMPAIGN_PERIODS = {
    'Fashion Revolution 2020': ('2020-04-13', '2020-04-26'),
    'Fashion Revolution 2021': ('2021-04-19', '2021-04-25'),
    'Black Friday 2020': ('2020-11-20', '2020-11-30'),
    'Black Friday 2021': ('2021-11-20', '2021-11-30')
}

# ============================================================================
# DATA LOADING AND PREPARATION
# ============================================================================

def load_and_prepare_data(file_path):
    """Load Reddit data and prepare for time series analysis."""
    print(f"Loading data from {file_path}...")
    
    try:
        df = pd.read_csv(file_path, encoding='utf-8')
    except UnicodeDecodeError:
        print("UTF-8 encoding failed, trying Windows encoding...")
        df = pd.read_csv(file_path, encoding='cp1252')
    
    print(f"Loaded {len(df):,} rows")
    print(f"Columns found: {', '.join(df.columns.tolist())}")
    
    # Convert timestamp - try multiple possible column names
    date_col = None
    for possible_col in ['date', 'created_utc', 'date_iso', 'timestamp', 'created']:
        if possible_col in df.columns:
            date_col = possible_col
            print(f"Found date column: '{date_col}'")
            break
    
    if date_col is None:
        print("\nERROR: No date column found!")
        print("Expected one of: 'date', 'created_utc', 'date_iso', 'timestamp', 'created'")
        print(f"Your columns: {', '.join(df.columns.tolist())}")
        raise ValueError("No date column found in CSV file")
    
    # Convert to datetime
    print(f"Converting '{date_col}' to datetime...")
    if date_col == 'created_utc' or date_col == 'timestamp':
        # Try as unix timestamp first
        if df[date_col].dtype in ['int64', 'float64']:
            df['date'] = pd.to_datetime(df[date_col], unit='s')
        else:
            df['date'] = pd.to_datetime(df[date_col])
    else:
        df['date'] = pd.to_datetime(df[date_col])
    
    print(f"Date conversion successful!")
    print(f"Date range: {df['date'].min()} to {df['date'].max()}")
    
    # Get text for analysis
    if 'title' in df.columns and 'selftext' in df.columns:
        df['text'] = df['title'].fillna('') + ' ' + df['selftext'].fillna('')
        print("Created 'text' column from 'title' + 'selftext'")
    elif 'body' in df.columns:
        df['text'] = df['body'].fillna('')
        print("Using 'body' column as 'text'")
    elif 'text' in df.columns:
        print("Using existing 'text' column")
    else:
        print("WARNING: No text columns found (title/selftext/body)")
        df['text'] = ''
    
    print(f"\nData loading complete: {len(df):,} posts")
    return df


def identify_brand_mentions(df, brands):
    """Identify which brands are mentioned in each post."""
    print("\nIdentifying brand mentions...")
    
    for brand in brands:
        brand_col = f'mentions_{brand.replace(" ", "_").replace("&", "and")}'
        df[brand_col] = df['text'].str.lower().str.contains(
            brand.lower(), 
            case=False, 
            na=False
        ).astype(int)
    
    # Count total brand mentions
    brand_cols = [col for col in df.columns if col.startswith('mentions_')]
    df['total_brand_mentions'] = df[brand_cols].sum(axis=1)
    
    print(f"Brand mention columns created: {len(brand_cols)}")
    
    return df

# ============================================================================
# INTERRUPTED TIME SERIES ANALYSIS
# ============================================================================

def prepare_time_series_data(df, brand=None, frequency='W'):
    """
    Prepare time series data aggregated by time period.
    
    Args:
        df: DataFrame with posts
        brand: Specific brand to filter (None for all posts)
        frequency: Aggregation frequency ('D'=daily, 'W'=weekly, 'M'=monthly)
    
    Returns:
        Time series DataFrame with aggregated metrics (with DatetimeIndex)
        Returns None if insufficient data
    """
    # Filter for specific brand if specified
    if brand:
        brand_col = f'mentions_{brand.replace(" ", "_").replace("&", "and")}'
        if brand_col not in df.columns:
            print(f"Warning: Brand column '{brand_col}' not found")
            return None
        df_filtered = df[df[brand_col] == 1].copy()
        print(f"  Filtered to {len(df_filtered):,} posts for brand '{brand}'")
    else:
        df_filtered = df.copy()
        print(f"  Using all {len(df_filtered):,} posts")
    
    # Check if we have any data
    if len(df_filtered) == 0:
        print(f"  ERROR: No data after filtering!")
        return None
    
    # Verify date column exists
    if 'date' not in df_filtered.columns:
        print(f"  ERROR: 'date' column not found in DataFrame!")
        print(f"  Available columns: {', '.join(df_filtered.columns.tolist())}")
        return None
    
    # Set date as index
    print(f"  Setting 'date' as index...")
    try:
        df_filtered = df_filtered.set_index('date')
    except Exception as e:
        print(f"  ERROR setting date as index: {e}")
        return None
    
    # Aggregate by time period
    print(f"  Resampling by {frequency}...")
    ts_data = pd.DataFrame()
    ts_data['post_count'] = df_filtered.resample(frequency).size()
    
    # Check if resample produced any data
    if len(ts_data) == 0:
        print(f"  ERROR: Resample produced no data!")
        return None
    
    print(f"  Created {len(ts_data)} time periods")
    
    if 'score' in df_filtered.columns:
        ts_data['avg_score'] = df_filtered['score'].resample(frequency).mean()
        ts_data['total_score'] = df_filtered['score'].resample(frequency).sum()
    
    if 'num_comments' in df_filtered.columns:
        ts_data['avg_comments'] = df_filtered['num_comments'].resample(frequency).mean()
        ts_data['total_comments'] = df_filtered['num_comments'].resample(frequency).sum()
    
    # Discourse intensity measure
    ts_data['discourse_intensity'] = (
        ts_data['post_count'] * 
        (1 + ts_data.get('avg_score', 0) / 100) * 
        (1 + ts_data.get('avg_comments', 0) / 10)
    )
    
    # Fill missing values
    ts_data = ts_data.fillna(0)
    
    # Add time_index as a column (keeping DatetimeIndex)
    ts_data['time_index'] = range(len(ts_data))
    
    # Verify we have a DatetimeIndex after resample
    if not isinstance(ts_data.index, pd.DatetimeIndex):
        print(f"  WARNING: After resample, got {type(ts_data.index)} instead of DatetimeIndex")
        return None
    
    print(f"  ✓ Time series prepared successfully")
    return ts_data


def test_stationarity(ts_data, column='post_count'):
    """Test for stationarity using Augmented Dickey-Fuller test."""
    result = adfuller(ts_data[column].dropna())
    
    print(f"\nADF Stationarity Test for {column}:")
    print(f"  ADF Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.4f}")
    print(f"  Critical Values:")
    for key, value in result[4].items():
        print(f"    {key}: {value:.4f}")
    
    if result[1] <= 0.05:
        print(f"  → Series is STATIONARY (reject null hypothesis)")
        return True
    else:
        print(f"  → Series is NON-STATIONARY (fail to reject null hypothesis)")
        return False


def create_intervention_variables(ts_data, campaign_periods):
    """
    Create intervention variables for ITS analysis.
    
    Creates:
    - level_change: Binary indicator (0 before, 1 during/after)
    - time_since_intervention: Time since intervention started
    - slope_change: Interaction term for slope change
    """
    ts_data = ts_data.copy()
    
    # Verify index is DatetimeIndex
    if not isinstance(ts_data.index, pd.DatetimeIndex):
        raise ValueError(f"Expected DatetimeIndex but got {type(ts_data.index)}")
    
    # Initialize intervention variables
    ts_data['intervention'] = 0
    ts_data['time_since_intervention'] = 0
    
    # Mark campaign periods
    for campaign_name, (start_date, end_date) in campaign_periods.items():
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        
        # Make sure we're comparing timezone-naive timestamps
        if ts_data.index.tz is not None:
            start = start.tz_localize(ts_data.index.tz)
            end = end.tz_localize(ts_data.index.tz)
        
        mask = (ts_data.index >= start) & (ts_data.index <= end)
        ts_data.loc[mask, 'intervention'] = 1
    
    # Create cumulative intervention variable
    intervention_started = ts_data['intervention'].cumsum() > 0
    ts_data['level_change'] = intervention_started.astype(int)
    
    # Time since first intervention (in weeks for weekly data)
    if ts_data['level_change'].sum() > 0:
        first_intervention_idx = ts_data[ts_data['level_change'] == 1].index[0]
        
        # Calculate weeks since intervention
        ts_data['time_since_intervention'] = 0.0
        post_intervention = ts_data.index >= first_intervention_idx
        
        for idx in ts_data.index[post_intervention]:
            weeks_since = (idx - first_intervention_idx).days / 7.0
            ts_data.loc[idx, 'time_since_intervention'] = weeks_since
    
    # Slope change (interaction term)
    ts_data['slope_change'] = ts_data['level_change'] * ts_data['time_index']
    
    return ts_data


def run_its_analysis(ts_data, outcome='post_count'):
    """
    Run Interrupted Time Series analysis using segmented regression.
    
    Model: Y = β0 + β1*time + β2*level_change + β3*slope_change + ε
    
    Where:
    - β1 = baseline trend
    - β2 = immediate level change
    - β3 = change in trend (slope)
    """
    print(f"\n{'='*70}")
    print(f"ITS ANALYSIS: {outcome}")
    print(f"{'='*70}")
    
    # Prepare variables - ensure we're using columns, not index
    X = ts_data[['time_index', 'level_change', 'slope_change']].copy()
    X = sm.add_constant(X)
    y = ts_data[outcome].copy()
    
    # Remove any rows with NaN
    valid_mask = ~(X.isna().any(axis=1) | y.isna())
    X = X[valid_mask]
    y = y[valid_mask]
    
    # Fit model
    model = OLS(y, X).fit()
    
    print(model.summary())
    
    # Interpret results
    print(f"\n{'='*70}")
    print("INTERPRETATION:")
    print(f"{'='*70}")
    print(f"Baseline trend (β1): {model.params['time_index']:.4f}")
    print(f"  → Average change per time period before intervention")
    
    print(f"\nImmediate level change (β2): {model.params['level_change']:.4f}")
    if model.pvalues['level_change'] < 0.05:
        direction = "increase" if model.params['level_change'] > 0 else "decrease"
        print(f"  → Significant immediate {direction} after intervention (p={model.pvalues['level_change']:.4f})")
    else:
        print(f"  → No significant immediate change (p={model.pvalues['level_change']:.4f})")
    
    print(f"\nSlope change (β3): {model.params['slope_change']:.4f}")
    if model.pvalues['slope_change'] < 0.05:
        direction = "steeper" if model.params['slope_change'] > 0 else "flatter"
        print(f"  → Trend became {direction} after intervention (p={model.pvalues['slope_change']:.4f})")
    else:
        print(f"  → No significant trend change (p={model.pvalues['slope_change']:.4f})")
    
    return model


def plot_its_results(ts_data, model, outcome='post_count', brand=None, output_file=None):
    """Plot ITS analysis results with counterfactual."""
    fig, ax = plt.subplots(figsize=(14, 7))
    
    # Ensure we have DatetimeIndex
    if not isinstance(ts_data.index, pd.DatetimeIndex):
        print("Warning: ts_data does not have DatetimeIndex for plotting")
        return fig
    
    # Actual data
    ax.plot(ts_data.index, ts_data[outcome], 'o-', 
            color='#2C3E50', alpha=0.6, label='Observed', linewidth=2)
    
    # Fitted values
    X = ts_data[['time_index', 'level_change', 'slope_change']].copy()
    X = sm.add_constant(X)
    
    # Remove NaN rows
    valid_mask = ~(X.isna().any(axis=1) | ts_data[outcome].isna())
    X_valid = X[valid_mask]
    
    fitted = model.predict(X_valid)
    ax.plot(ts_data.index[valid_mask], fitted, '-', 
            color='#E74C3C', alpha=0.8, label='Fitted (with intervention)', linewidth=2)
    
    # Counterfactual (what would have happened without intervention)
    X_counterfactual = ts_data[['time_index']].copy()
    X_counterfactual['level_change'] = 0
    X_counterfactual['slope_change'] = 0
    X_counterfactual = sm.add_constant(X_counterfactual)
    X_counterfactual = X_counterfactual[valid_mask]
    
    counterfactual = model.predict(X_counterfactual)
    ax.plot(ts_data.index[valid_mask], counterfactual, '--', 
            color='#3498DB', alpha=0.6, label='Counterfactual (no intervention)', linewidth=2)
    
    # Mark campaign periods
    campaign_labels_added = set()
    for campaign_name, (start_date, end_date) in CAMPAIGN_PERIODS.items():
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        if start >= ts_data.index.min() and end <= ts_data.index.max():
            label = 'Campaign Periods' if 'Campaign Periods' not in campaign_labels_added else ''
            if label:
                campaign_labels_added.add('Campaign Periods')
            ax.axvspan(start, end, alpha=0.2, color='red', label=label)
    
    # Formatting
    brand_text = f" for {brand}" if brand else ""
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel(outcome.replace('_', ' ').title(), fontsize=12, fontweight='bold')
    ax.set_title(f'Interrupted Time Series Analysis{brand_text}', fontsize=14, fontweight='bold')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_file}")
    
    return fig

# ============================================================================
# DISCOURSE INTENSITY ANALYSIS
# ============================================================================

def calculate_discourse_metrics(df, campaign_periods):
    """
    Calculate comprehensive discourse metrics for campaign periods.
    """
    print(f"\n{'='*70}")
    print("DISCOURSE INTENSITY ANALYSIS")
    print(f"{'='*70}")
    
    results = {}
    
    for campaign_name, (start_date, end_date) in campaign_periods.items():
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        
        # Define periods
        duration = (end - start).days
        baseline_start = start - timedelta(days=duration + 30)
        baseline_end = start - timedelta(days=1)
        post_start = end + timedelta(days=1)
        post_end = end + timedelta(days=duration + 30)
        
        # Filter data for each period
        baseline = df[(df['date'] >= baseline_start) & (df['date'] <= baseline_end)]
        campaign = df[(df['date'] >= start) & (df['date'] <= end)]
        post_campaign = df[(df['date'] >= post_start) & (df['date'] <= post_end)]
        
        metrics = {
            'baseline': calculate_period_metrics(baseline),
            'campaign': calculate_period_metrics(campaign),
            'post_campaign': calculate_period_metrics(post_campaign)
        }
        
        # Calculate changes
        metrics['campaign_vs_baseline'] = calculate_change(
            metrics['campaign'], 
            metrics['baseline']
        )
        metrics['post_vs_baseline'] = calculate_change(
            metrics['post_campaign'], 
            metrics['baseline']
        )
        
        results[campaign_name] = metrics
        
        # Print results
        print(f"\n{campaign_name}:")
        print(f"  Baseline: {metrics['baseline']['post_count']} posts, "
              f"intensity={metrics['baseline']['discourse_intensity']:.2f}")
        print(f"  Campaign: {metrics['campaign']['post_count']} posts, "
              f"intensity={metrics['campaign']['discourse_intensity']:.2f} "
              f"({metrics['campaign_vs_baseline']['discourse_intensity_pct']:+.1f}%)")
        print(f"  Post-Campaign: {metrics['post_campaign']['post_count']} posts, "
              f"intensity={metrics['post_campaign']['discourse_intensity']:.2f} "
              f"({metrics['post_vs_baseline']['discourse_intensity_pct']:+.1f}%)")
    
    return results


def calculate_period_metrics(df):
    """Calculate discourse metrics for a time period."""
    if len(df) == 0:
        return {
            'post_count': 0,
            'avg_score': 0,
            'avg_comments': 0,
            'total_engagement': 0,
            'discourse_intensity': 0,
            'posts_per_day': 0
        }
    
    # Get date range
    days = (df['date'].max() - df['date'].min()).days + 1
    
    metrics = {
        'post_count': len(df),
        'posts_per_day': len(df) / days if days > 0 else 0,
    }
    
    if 'score' in df.columns:
        metrics['avg_score'] = df['score'].mean()
        metrics['total_score'] = df['score'].sum()
    else:
        metrics['avg_score'] = 0
        metrics['total_score'] = 0
    
    if 'num_comments' in df.columns:
        metrics['avg_comments'] = df['num_comments'].mean()
        metrics['total_comments'] = df['num_comments'].sum()
    else:
        metrics['avg_comments'] = 0
        metrics['total_comments'] = 0
    
    # Engagement metric
    metrics['total_engagement'] = metrics.get('total_score', 0) + metrics.get('total_comments', 0)
    
    # Discourse intensity (composite measure)
    metrics['discourse_intensity'] = (
        metrics['post_count'] * 
        (1 + metrics['avg_score'] / 100) * 
        (1 + metrics['avg_comments'] / 10)
    )
    
    return metrics


def calculate_change(current, baseline):
    """Calculate percentage changes between periods."""
    changes = {}
    
    for key in current.keys():
        if key in baseline and baseline[key] != 0:
            change = ((current[key] - baseline[key]) / baseline[key]) * 100
            changes[f'{key}_pct'] = change
        else:
            changes[f'{key}_pct'] = 0
    
    return changes


def plot_discourse_intensity(discourse_results, output_file=None):
    """Plot discourse intensity across campaign periods."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, (campaign_name, metrics) in enumerate(discourse_results.items()):
        ax = axes[idx]
        
        periods = ['Baseline', 'Campaign', 'Post-Campaign']
        intensities = [
            metrics['baseline']['discourse_intensity'],
            metrics['campaign']['discourse_intensity'],
            metrics['post_campaign']['discourse_intensity']
        ]
        post_counts = [
            metrics['baseline']['post_count'],
            metrics['campaign']['post_count'],
            metrics['post_campaign']['post_count']
        ]
        
        # Bar plot
        x = np.arange(len(periods))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, intensities, width, label='Discourse Intensity', color='#3498DB', alpha=0.8)
        bars2 = ax.bar(x + width/2, post_counts, width, label='Post Count', color='#E74C3C', alpha=0.8)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.0f}',
                       ha='center', va='bottom', fontsize=9)
        
        ax.set_xlabel('Period', fontweight='bold')
        ax.set_ylabel('Value', fontweight='bold')
        ax.set_title(campaign_name, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(periods)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Discourse Intensity Across Campaign Periods', 
                 fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_file}")
    
    return fig


def plot_brand_comparison_its(df, brands, output_file=None):
    """Create comparison plot of ITS results for all brands."""
    fig, axes = plt.subplots(3, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for idx, brand in enumerate(brands):
        if idx >= len(axes):
            break
        
        ax = axes[idx]
        
        # Prepare time series for this brand
        ts_data = prepare_time_series_data(df, brand=brand, frequency='W')
        
        if ts_data is None or len(ts_data) < 10:  # Skip if insufficient data
            ax.text(0.5, 0.5, f'Insufficient data\nfor {brand}', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.set_title(brand.title(), fontweight='bold')
            ax.axis('off')
            continue
        
        # Create intervention variables
        try:
            ts_data = create_intervention_variables(ts_data, CAMPAIGN_PERIODS)
        except Exception as e:
            ax.text(0.5, 0.5, f'Error processing\n{brand}', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=10)
            ax.set_title(brand.title(), fontweight='bold')
            ax.axis('off')
            continue
        
        # Simple plot (without full model)
        ax.plot(ts_data.index, ts_data['post_count'], 'o-', 
               color='#2C3E50', alpha=0.6, markersize=3)
        
        # Mark campaigns
        for campaign_name, (start_date, end_date) in CAMPAIGN_PERIODS.items():
            start = pd.to_datetime(start_date)
            end = pd.to_datetime(end_date)
            if start >= ts_data.index.min() and end <= ts_data.index.max():
                ax.axvspan(start, end, alpha=0.2, color='red')
        
        ax.set_title(brand.title(), fontweight='bold')
        ax.set_xlabel('Date', fontsize=9)
        ax.set_ylabel('Weekly Posts', fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=8)
    
    # Hide unused subplots
    for idx in range(len(brands), len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Brand-Specific Discourse Trends Over Time', 
                 fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_file}")
    
    return fig

# ============================================================================
# MAIN EXECUTION
# ============================================================================

# Import statsmodels here (after defining functions)
try:
    import statsmodels.api as sm
except ImportError:
    print("Installing statsmodels...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'statsmodels', '--break-system-packages', '-q'])
    import statsmodels.api as sm


def main():
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python its_discourse_analysis.py <data_file.csv> [output_dir]")
        print("\nThis script performs:")
        print("  1. Interrupted Time Series analysis")
        print("  2. Discourse intensity measurement")
        print("  3. Brand-specific trend analysis")
        sys.exit(1)
    
    # Load data
    data_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else '.'
    from pathlib import Path
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    df = load_and_prepare_data(data_file)
    
    # Filter to research period
    df = df[(df['date'] >= '2019-01-01') & (df['date'] <= '2023-12-31')]
    print(f"\nFiltered to research period: {len(df):,} posts (2019-2023)")
    
    # Identify brand mentions
    df = identify_brand_mentions(df, BRANDS)
    
    print(f"\n{'='*70}")
    print("PART 1: INTERRUPTED TIME SERIES ANALYSIS")
    print(f"{'='*70}")
    
    # Overall ITS analysis
    print("\n--- OVERALL DISCOURSE TRENDS ---")
    ts_data = prepare_time_series_data(df, brand=None, frequency='W')
    
    if ts_data is None or len(ts_data) < 10:
        print(f"ERROR: Insufficient overall data for ITS analysis (got {len(ts_data) if ts_data is not None else 0} time periods)")
        print("Please check:")
        print("  1. Does your CSV have a 'date' column?")
        print("  2. Are dates in a valid format?")
        print("  3. Do you have at least 10 weeks of data?")
        import sys
        sys.exit(1)
    
    ts_data = create_intervention_variables(ts_data, CAMPAIGN_PERIODS)
    
    # Test stationarity
    test_stationarity(ts_data, 'post_count')
    
    # Run ITS model
    model_overall = run_its_analysis(ts_data, outcome='post_count')
    
    # Plot results
    plot_its_results(
        ts_data, model_overall, 
        outcome='post_count',
        brand=None,
        output_file=output_path / 'its_overall_analysis.png'
    )
    
    # Brand-specific ITS for top brands
    print(f"\n{'='*70}")
    print("BRAND-SPECIFIC ITS ANALYSIS")
    print(f"{'='*70}")
    
    top_brands = ['shein', 'zara', 'H&amp;M']  # Analyze top 3 brands
    
    for brand in top_brands:
        print(f"\n--- {brand.upper()} ---")
        ts_brand = prepare_time_series_data(df, brand=brand, frequency='W')
        
        if ts_brand is None or len(ts_brand) < 10:
            print(f"Insufficient data for {brand} (got {len(ts_brand) if ts_brand is not None else 0} weeks)")
            continue
        
        try:
            ts_brand = create_intervention_variables(ts_brand, CAMPAIGN_PERIODS)
            model_brand = run_its_analysis(ts_brand, outcome='post_count')
            plot_its_results(
                ts_brand, model_brand,
                outcome='post_count',
                brand=brand,
                output_file=output_path / f'its_{brand.replace(" ", "_")}_analysis.png'
            )
        except Exception as e:
            print(f"Could not complete ITS for {brand}: {e}")
    
    # Brand comparison plot
    plot_brand_comparison_its(
        df, BRANDS,
        output_file=output_path / 'brand_comparison_trends.png'
    )
    
    print(f"\n{'='*70}")
    print("PART 2: DISCOURSE INTENSITY ANALYSIS")
    print(f"{'='*70}")
    
    # Calculate discourse metrics
    discourse_results = calculate_discourse_metrics(df, CAMPAIGN_PERIODS)
    
    # Plot discourse intensity
    plot_discourse_intensity(
        discourse_results,
        output_file=output_path / 'discourse_intensity_analysis.png'
    )
    
    # Create summary report
    print(f"\n{'='*70}")
    print("GENERATING SUMMARY REPORT")
    print(f"{'='*70}")
    
    summary_file = output_path / 'its_discourse_summary.txt'
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("INTERRUPTED TIME SERIES & DISCOURSE ANALYSIS SUMMARY\n")
        f.write("="*70 + "\n\n")
        
        f.write("OVERALL ITS MODEL RESULTS\n")
        f.write("-"*70 + "\n")
        f.write(f"Baseline trend: {model_overall.params['time_index']:.4f}\n")
        f.write(f"Level change: {model_overall.params['level_change']:.4f} ")
        f.write(f"(p={model_overall.pvalues['level_change']:.4f})\n")
        f.write(f"Slope change: {model_overall.params['slope_change']:.4f} ")
        f.write(f"(p={model_overall.pvalues['slope_change']:.4f})\n")
        f.write(f"R-squared: {model_overall.rsquared:.4f}\n\n")
        
        f.write("DISCOURSE INTENSITY FINDINGS\n")
        f.write("-"*70 + "\n")
        for campaign_name, metrics in discourse_results.items():
            f.write(f"\n{campaign_name}:\n")
            f.write(f"  Campaign vs Baseline:\n")
            f.write(f"    Post count: {metrics['campaign_vs_baseline']['post_count_pct']:+.1f}%\n")
            f.write(f"    Discourse intensity: {metrics['campaign_vs_baseline']['discourse_intensity_pct']:+.1f}%\n")
            f.write(f"    Engagement: {metrics['campaign_vs_baseline']['total_engagement_pct']:+.1f}%\n")
    
    print(f"✓ Saved: {summary_file}")
    
    print(f"\n{'='*70}")
    print("✓ ANALYSIS COMPLETE!")
    print(f"{'='*70}")
    print(f"\nOutputs saved to: {output_path}")
    print("  1. its_overall_analysis.png - Overall ITS with counterfactual")
    print("  2. its_[brand]_analysis.png - Brand-specific ITS")
    print("  3. brand_comparison_trends.png - All brands comparison")
    print("  4. discourse_intensity_analysis.png - Intensity metrics")
    print("  5. its_discourse_summary.txt - Statistical summary")


if __name__ == "__main__":
    main()