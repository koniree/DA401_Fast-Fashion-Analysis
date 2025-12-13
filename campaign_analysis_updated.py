#!/usr/bin/env python3
"""
Campaign Impact Analysis for Fast Fashion Awareness Research
Generates:
1. Campaign Volume Impact graph
2. Behavioral Language Analysis graph
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.tsa.api import VAR
from datetime import datetime, timedelta
import re
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 6)

# ============================================================================
# BEHAVIORAL LANGUAGE PATTERNS
# ============================================================================
BEHAVIORAL_PATTERNS = {
    'Purchase Intent': [
        r'\bbuy\b', r'\bbought\b', r'\bbuying\b', r'\bpurchase(d|s|ing)?\b',
        r'\bshop(ped|ping)?\b', r'\bshopping\b', r'\bwant to buy\b', r'\bgoing to buy\b',
        r'\border(ed|ing)?\b', r'\badd(ed)? to (cart|basket)\b', r'\bcheckout\b',
        r'\bpaid for\b', r'\bpreorder(ed)?\b', r'\bplaced (my )?order\b',
        r'\bmade (a|the)? purchase\b', r'\b(took|taking) the plunge\b',
        r'\b(snagged|get|got|grabbed|picked|bought) (one|it)\b',
        r'\bcan(\'t)? wait to (buy|get|receive)\b', r'\bworth (buying|get(ting)|trying)\b',
        r'\bfinally (ordered|bought|got)\b', r'\bjust (ordered|bought|paid)\b',
        r'\bsaving up (for|to buy)\b', r'\bready to (buy|order)\b', r'\bplan(ning)? to buy\b',
        r'\b(on|waiting for) sale\b', r'\badd(ed)? to wishlist\b', r'\bpreordered mine\b'
    ],
    'Boycott Intent': [
        r'\bboycott(ing)?\b', r'\bstop(ped)? (buying|supporting)\b', r'\bnever buy\b',
        r'\bwon\'t buy\b', r'\brefuse to (buy|support)\b', r'\bavoid(ing)? (this )?(brand|company|label)\b',
        r'\bno longer support\b', r'\bquit(ting)? (shopping|buying)\b', r'\bstopped shopping\b',
        r'\brefused to spend\b', r'\bdone with (them|this brand|this company)\b',
        r'\bcancel(l)?ed order\b', r'\bboycott fast fashion\b', r'\bstopped (ordering|supporting)\b',
        r'\bnot buying anymore\b', r'\bcancel my order\b', r'\bnever again\b',
        r'\bavoiding unethical\b', r'\bquit this (brand|label|company)\b'
    ],
    'Information Seeking': [
        r'\bwhere can i\b', r'\bhow do i\b', r'\bwhat is\b', r'\bcan someone\b',
        r'\bdoes anyone know\b', r'\banyone know where\b', r'\bhow to\b', r'\bhow does it work\b',
        r'\blooking for\b.*(info|details|brand|recommendation)\b', r'\bquestion about\b',
        r'\bneed (help|advice|recommendation)\b', r'\brecommend(ations)?\b',
        r'\bsuggestions?\b', r'\badvice\b', r'\bwhere to (find|buy|get)\b',
        r'\bwhat are\b.*(alternatives|options)\b', r'\bany (ideas|thoughts|opinions)\b',
        r'\bwhich (brand|product|one) (is|would be)\b', r'\btrying to decide\b',
        r'\bcurious (about|if|to know)\b', r'\banyone tried\b', r'\bseeking (guidance|advice)\b'
    ],
    'Alternatives': [
        r'\balternative(s)? to\b', r'\binstead of\b', r'\brather than\b',
        r'\bsecond hand\b', r'\bthrift(ed|ing)?\b', r'\bvintage\b', r'\bpreowned\b',
        r'\bsustainable (option|brand|fashion|choice)\b', r'\beco.?friendly\b',
        r'\bethical (brand|choice|alternative|option)\b', r'\bfair trade\b',
        r'\bslow fashion\b', r'\bminimal(ist|ism)\b', r'\bquality over quantity\b',
        r'\b(local|handmade|artisanal) (brand|product)\b', r'\bupcycled\b',
        r'\brecycled (fabric|material|clothing)\b', r'\bzero waste\b',
        r'\bconscious (purchase|brand|fashion)\b', r'\bnon fast fashion\b'
    ],
    'Brand Criticism': [
        r'\bgreenwash(ing)?\b', r'\bfake\b.*sustainab', r'\bfalse (eco|green)\b',
        r'\bmisleading\b', r'\bunethical\b', r'\b(exploit|abuse)\w*\b',
        r'\blabor\b.*(abuse|violation|exploit)\b', r'\bsweatshop\b',
        r'\bworst (brand|company)\b', r'\bbad\b.*(practices|ethics|reputation)\b',
        r'\bproblematic\b', r'\bavoid\b.*(shein|zara|h&m)\b', r'\bcheap labor\b',
        r'\bunfair (pay|wages)\b', r'\bchild labor\b', r'\bunsafe (factory|conditions)\b',
        r'\bfalse marketing\b', r'\bpretend(ing)? to be (green|ethical)\b',
        r'\b(toxic|harmful|polluting)\b', r'\b(environmental|labor) scandal\b'
    ],
    'Positive Action': [
        r'\bswitch(ed|ing)?( my)? habits\b', r'\bchange(d|s|ing)? (my )?habits\b',
        r'\b(started|begin|beginning) (buying|shopping)\b', r'\bnow i\b.*(buy|shop|choose)\b',
        r'\bcommit(ted)?\b.*(to|towards)\b', r'\bmade (the )?change\b', r'\btransition(ed)?\b.*(to|toward)\b',
        r'\badopt(ed|ing)?\b.*(ethical|sustainable)\b', r'\bi only buy\b', r'\bi choose\b', r'\bi support\b',
        r'\bshopping sustainably\b', r'\bbuy(ing)? secondhand\b', r'\bsupport(ing)? small (business|brand)\b',
        r'\bshop(ping)? (local|ethically)\b', r'\bquit fast fashion\b',
        r'\bstarted thrifting\b', r'\b(switch|moved) to sustainable\b',
        r'\bcommitted to change\b', r'\bconscious(ly)? shopping\b',
        r'\breduced waste\b', r'\bmaking sustainable choices\b'
    ],
    'Skepticism': [
        r'\bdoubt\b', r'\bskeptic(al|ism)\b', r'\bnot sure if\b', r'\bquestionable\b',
        r'\bseems like\b.*greenwash', r'\bis it really\b', r'\bhow can we trust\b',
        r'\bprobably not\b', r'\bunlikely to\b', r'\bdoesn\'t really\b.*change\b',
        r'\bjust marketing\b', r'\btoo good to be true\b', r'\bcan\'t trust\b',
        r'\bnot convinced\b', r'\bsounds fake\b', r'\bPR (move|stunt)\b',
        r'\bpretend(ing)? to care\b', r'\b(feels|seems) (shady|dishonest|deceptive)\b',
        r'\bquestion(ing)? their (claims|ethics)\b', r'\bfalse promise(s)?\b',
        r'\bmarketing (ploy|trick|gimmick)\b', r'\bempty marketing\b',
        r'\bdoesn\'t seem legit\b', r'\bcan\'t believe\b'
    ]
}

# ============================================================================
# CAMPAIGN PERIOD DEFINITIONS
# Fashion Revolution Week: typically April 19-25 (week of Rana Plaza collapse)
# ============================================================================


# ============================================================================
# SUSTAINABILITY DISCOURSE (keyword-based SDI proxy) + lightweight sentiment
# ============================================================================
SUSTAINABILITY_KEYWORDS = [
    r"\bsustainab(le|ility)\b", r"\bethic(al|s)?\b", r"\bgreenwash(ing)?\b",
    r"\bfair\s*trade\b", r"\blabor\b", r"\bworker(s)?\b", r"\bwage(s)?\b",
    r"\bclimate\b", r"\benvironment(al)?\b", r"\bcarbon\b", r"\brecycl(e|ed|ing)\b",
    r"\bslow\s+fashion\b", r"\bcircular\b", r"\borganic\b", r"\btransparen(t|cy)\b"
]
_SUST_RE = re.compile("|".join(SUSTAINABILITY_KEYWORDS), flags=re.IGNORECASE)

# offline sentiment fallback
_POS_WORDS = set("good great love loved amazing awesome excellent positive happy satisfied recommend worth best better transparent".split())
_NEG_WORDS = set("bad terrible hate hated awful horrible poor negative angry upset disappointed scam greenwashing greenwash exploit exploited slavery sweatshop unethical harmful pollution waste".split())
_TOKEN_RE = re.compile(r"[A-Za-z']+")

def lex_sentiment(text: str) -> float:
    toks = [t.lower() for t in _TOKEN_RE.findall(text or "")]
    if not toks:
        return 0.0
    pos = sum(1 for t in toks if t in _POS_WORDS)
    neg = sum(1 for t in toks if t in _NEG_WORDS)
    return (pos - neg) / max(1.0, (len(toks) ** 0.5))

def is_sustainability_text(text: str) -> int:
    return 1 if _SUST_RE.search(text or "") else 0

FASHION_REVOLUTION_PERIODS = {
    'Fashion Revolution 20': {  # 2020
        'start': '2020-04-13',
        'end': '2020-04-26',
        'label': 'Fashion Revolution 20'
    },
    'Fashion Revolution 21': {  # 2021
        'start': '2021-04-19',
        'end': '2021-04-25',
        'label': 'Fashion Revolution 21'
    },
    'Black Friday 2020': {
        'start': '2020-11-20',
        'end': '2020-11-30',
        'label': 'Black Friday 2020'
    },
    'Black Friday 2021': {
        'start': '2021-11-20',
        'end': '2021-11-30',
        'label': 'Black Friday 2021'
    }
}


def load_reddit_data(file_path):
    """Load Reddit data from CSV file."""
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Convert timestamp to datetime
    if 'created_utc' in df.columns:
        df['created_utc'] = pd.to_datetime(df['created_utc'], unit='s')
    elif 'date' in df.columns:
        df['created_utc'] = pd.to_datetime(df['date'])
    elif 'date_iso' in df.columns:
        df['created_utc'] = pd.to_datetime(df['date_iso'])
    
    print(f"Loaded {len(df):,} posts")
    print(f"Date range: {df['created_utc'].min()} to {df['created_utc'].max()}")
    
    return df


def classify_behavioral_language(text):
    """
    Classify text into behavioral categories.
    Returns dict with category: 1/0 for each category.
    """
    if pd.isna(text) or not isinstance(text, str):
        return {cat: 0 for cat in BEHAVIORAL_PATTERNS.keys()}
    
    text = text.lower()
    results = {}
    
    for category, patterns in BEHAVIORAL_PATTERNS.items():
        # Check if any pattern matches
        matched = any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns)
        results[category] = 1 if matched else 0
    
    return results


def analyze_behavioral_language(df):
    """
    Analyze behavioral language in posts.
    Returns DataFrame with behavioral classifications and percentage summary.
    """
    print("\nAnalyzing behavioral language patterns...")
    
    # Combine title and selftext for analysis
    if 'title' in df.columns and 'selftext' in df.columns:
        df['combined_text'] = df['title'].fillna('') + ' ' + df['selftext'].fillna('')
    elif 'body' in df.columns:  # for comments
        df['combined_text'] = df['body'].fillna('')
    else:
        print("Warning: No text columns found")
        return None, None
    
    # Apply classification to each post
    behavioral_results = []
    for idx, row in df.iterrows():
        result = classify_behavioral_language(row['combined_text'])
        behavioral_results.append(result)
        
        if (idx + 1) % 1000 == 0:
            print(f"  Processed {idx + 1:,} posts...")
    
    # Convert to DataFrame
    behavioral_df = pd.DataFrame(behavioral_results)
    
    # Calculate percentages (posts can match multiple categories)
    total_posts = len(df)
    percentages = {}
    for category in BEHAVIORAL_PATTERNS.keys():
        count = behavioral_df[category].sum()
        percentages[category] = (count / total_posts) * 100
    
    print(f"\nBehavioral Language Analysis Results:")
    for category, pct in percentages.items():
        print(f"  {category}: {pct:.2f}%")
    
    return behavioral_df, percentages


def calculate_campaign_volume_impact(df, campaign_periods, baseline_window=30):
    """
    Calculate volume impact during campaign periods compared to baseline.
    
    Args:
        df: DataFrame with Reddit posts
        campaign_periods: Dict of campaign periods
        baseline_window: Days before campaign to use as baseline
    
    Returns:
        Dict with campaign impacts
    """
    print("\nCalculating campaign volume impacts...")
    
    impacts = {}
    
    for campaign_name, period in campaign_periods.items():
        start_date = pd.to_datetime(period['start'])
        end_date = pd.to_datetime(period['end'])
        
        # Define baseline period (same duration before campaign)
        campaign_duration = (end_date - start_date).days
        baseline_start = start_date - timedelta(days=campaign_duration + baseline_window)
        baseline_end = start_date - timedelta(days=1)
        
        # Count posts in each period
        baseline_posts = df[
            (df['created_utc'] >= baseline_start) & 
            (df['created_utc'] <= baseline_end)
        ]
        
        campaign_posts = df[
            (df['created_utc'] >= start_date) & 
            (df['created_utc'] <= end_date)
        ]
        
        baseline_count = len(baseline_posts)
        campaign_count = len(campaign_posts)
        
        # Calculate percentage change
        if baseline_count > 0:
            pct_change = ((campaign_count - baseline_count) / baseline_count) * 100
        else:
            pct_change = 0
        
        impacts[period['label']] = {
            'pct_change': pct_change,
            'baseline_count': baseline_count,
            'campaign_count': campaign_count
        }
        
        print(f"\n  {campaign_name}:")
        print(f"    Baseline: {baseline_count} posts")
        print(f"    Campaign: {campaign_count} posts")
        print(f"    Change: {pct_change:+.1f}%")
    
    return impacts


def plot_campaign_volume_impact(impacts, output_file='campaign_volume_impact.png'):
    """Create Campaign Volume Impact visualization."""
    print("\nGenerating Campaign Volume Impact graph...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data
    campaigns = list(impacts.keys())
    pct_changes = [impacts[c]['pct_change'] for c in campaigns]
    
    # Create bar chart
    colors = ['#E74C3C' if x < 0 else '#2ECC71' for x in pct_changes]
    bars = ax.bar(range(len(campaigns)), pct_changes, color=colors, alpha=0.8)
    
    # Customize
    ax.set_xlabel('Campaign Period', fontsize=12, fontweight='bold')
    ax.set_ylabel('% Change from Baseline', fontsize=12, fontweight='bold')
    ax.set_title('Campaign Volume Impact', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(range(len(campaigns)))
    ax.set_xticklabels(campaigns, rotation=45, ha='right')
    ax.axhline(y=0, color='black', linewidth=0.8, linestyle='-')
    ax.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, pct_changes)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}%',
                ha='center', va='bottom' if height > 0 else 'top',
                fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    
    return fig


def plot_behavioral_language_analysis(percentages, output_file='behavioral_language_analysis.png'):
    """Create Behavioral Language Analysis visualization."""
    print("\nGenerating Behavioral Language Analysis graph...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Prepare data - order by percentage
    sorted_items = sorted(percentages.items(), key=lambda x: x[1], reverse=True)
    categories = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    
    # Create bar chart
    colors = ['#2C3E50', '#34495E', '#5D6D7E', '#85929E'] * 2  # Dark blue tones
    bars = ax.bar(range(len(categories)), values, color=colors[:len(categories)], alpha=0.8)
    
    # Customize
    ax.set_xlabel('Behavioral Category', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage of Posts', fontsize=12, fontweight='bold')
    ax.set_title('Behavioral Language Analysis', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=45, ha='right')
    ax.set_ylim(0, max(values) * 1.15)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.1f}%'))
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2f}%',
                ha='center', va='bottom',
                fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_file}")
    
    return fig


def generate_summary_report(df, impacts, percentages, output_file='analysis_summary.txt'):
    """Generate text summary of analysis."""
    print("\nGenerating summary report...")
    
    with open(output_file, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("CAMPAIGN IMPACT ANALYSIS - SUMMARY REPORT\n")
        f.write("=" * 80 + "\n\n")
        
        # Dataset info
        f.write("DATASET INFORMATION\n")
        f.write("-" * 80 + "\n")
        f.write(f"Total posts analyzed: {len(df):,}\n")
        f.write(f"Date range: {df['created_utc'].min().date()} to {df['created_utc'].max().date()}\n")
        f.write(f"Time span: {(df['created_utc'].max() - df['created_utc'].min()).days} days\n\n")
        
        # Campaign volume impacts
        f.write("CAMPAIGN VOLUME IMPACTS\n")
        f.write("-" * 80 + "\n")
        for campaign, data in impacts.items():
            f.write(f"\n{campaign}:\n")
            f.write(f"  Baseline posts: {data['baseline_count']}\n")
            f.write(f"  Campaign posts: {data['campaign_count']}\n")
            f.write(f"  Change: {data['pct_change']:+.1f}%\n")
        
        # Key finding
        avg_impact = np.mean([d['pct_change'] for d in impacts.values()])
        f.write(f"\nAverage campaign impact: {avg_impact:+.1f}%\n")
        if avg_impact < 0:
            f.write("Counterintuitive finding: Campaigns associated with DECREASED discourse volume\n")
        f.write("\n")
        
        # Behavioral language
        f.write("BEHAVIORAL LANGUAGE ANALYSIS\n")
        f.write("-" * 80 + "\n")
        for category, pct in sorted(percentages.items(), key=lambda x: x[1], reverse=True):
            f.write(f"{category:.<40} {pct:>6.2f}%\n")
        
        # Key insights
        f.write("\n\nKEY INSIGHTS\n")
        f.write("-" * 80 + "\n")
        
        # Highest behavioral category
        top_category = max(percentages.items(), key=lambda x: x[1])
        f.write(f"• Dominant behavioral pattern: {top_category[0]} ({top_category[1]:.2f}%)\n")
        
        # Action vs. Intent
        action_pct = percentages.get('Positive Action', 0)
        purchase_pct = percentages.get('Purchase Intent', 0)
        if action_pct > 0 or purchase_pct > 0:
            ratio = action_pct / purchase_pct if purchase_pct > 0 else 0
            f.write(f"• Action-to-Intent ratio: {ratio:.2f}x\n")
            f.write(f"  (Positive Action: {action_pct:.2f}% vs Purchase Intent: {purchase_pct:.2f}%)\n")
        
        # Attitude-behavior gap indicator
        info_seeking = percentages.get('Information Seeking', 0)
        alternatives = percentages.get('Alternatives', 0)
        if info_seeking > purchase_pct:
            f.write(f"• Evidence of attitude-behavior gap: More information seeking ({info_seeking:.2f}%)\n")
            f.write(f"  than purchase intent ({purchase_pct:.2f}%)\n")
        
        f.write("\n" + "=" * 80 + "\n")
    
    print(f"✓ Saved: {output_file}")





def build_weekly_panel_with_sdi(df, min_week_posts=10):
    """Build weekly panel with SDI (keyword-based), sentiment mean, and purchase intent rate."""
    # Build combined_text (same logic as behavioral analysis)
    if 'title' in df.columns and 'selftext' in df.columns:
        df = df.copy()
        df['combined_text'] = df['title'].fillna('') + ' ' + df['selftext'].fillna('')
    elif 'body' in df.columns:
        df = df.copy()
        df['combined_text'] = df['body'].fillna('')
    else:
        raise ValueError("No text columns found (need title/selftext or body).")

    df['week'] = df['created_utc'].dt.to_period('W').dt.start_time
    df['sustain_flag'] = df['combined_text'].apply(is_sustainability_text)
    df['sentiment'] = df['combined_text'].apply(lex_sentiment)
    # purchase intent from existing behavioral patterns
    purchase_regex = re.compile("|".join(BEHAVIORAL_PATTERNS['Purchase Intent']), flags=re.IGNORECASE)
    df['purchase_intent'] = df['combined_text'].apply(lambda t: 1 if purchase_regex.search(t or "") else 0)

    weekly = (df.groupby('week')
                .agg(N_posts=('combined_text','size'),
                     Sustain_posts=('sustain_flag','sum'),
                     SDI=('sustain_flag','mean'),
                     Sentiment_mean=('sentiment','mean'),
                     Purchase_posts=('purchase_intent','sum'),
                     PurchaseIntent_rate=('purchase_intent','mean'))
                .reset_index()
                .sort_values('week'))
    weekly = weekly[weekly['N_posts'] >= min_week_posts].copy()
    weekly['log_posts'] = np.log1p(weekly['N_posts'])
    return weekly

def add_campaign_week_flag(weekly, campaign_periods):
    weekly = weekly.copy()
    weekly['is_campaign_week'] = 0
    for _, period in campaign_periods.items():
        start = pd.to_datetime(period['start'])
        end = pd.to_datetime(period['end'])
        weekly.loc[(weekly['week'] >= start) & (weekly['week'] <= end), 'is_campaign_week'] = 1
    return weekly

def run_var_on_weekly_panel(weekly, maxlags=8, ic='aic'):
    """OLS VAR for (SDI, Sentiment_mean, PurchaseIntent_rate)."""
    df = weekly[['SDI','Sentiment_mean','PurchaseIntent_rate']].copy()
    df = df + np.random.normal(scale=1e-9, size=df.shape)
    model = VAR(df)
    sel = model.select_order(maxlags=maxlags)
    p = sel.selected_orders.get(ic, 2) or 2
    res = model.fit(p)
    granger = {
        "SDI -> Sentiment": res.test_causality('Sentiment_mean', ['SDI']).pvalue,
        "SDI -> PurchaseIntent": res.test_causality('PurchaseIntent_rate', ['SDI']).pvalue,
        "Sentiment -> SDI": res.test_causality('SDI', ['Sentiment_mean']).pvalue,
    }
    return res, p, granger

def fit_count_its_glm(weekly, outcome='Sustain_posts', use_nb_if_overdispersed=True):
    """Poisson/NB ITS on weekly counts with offset log_posts."""
    w = weekly.sort_values('week').reset_index(drop=True).copy()
    if w['is_campaign_week'].sum() == 0:
        raise ValueError("No campaign weeks flagged.")
    w['t'] = np.arange(len(w))
    t0 = w.loc[w['is_campaign_week']==1, 't'].min()
    w['post'] = (w['t'] >= t0).astype(int)
    w['time_after'] = (w['t'] - t0) * w['post']

    y = w[outcome].astype(float)
    X = sm.add_constant(w[['t','post','time_after']])
    offset = w['log_posts']

    pois = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit()
    disp = pois.pearson_chi2 / max(1, pois.df_resid)

    nb = None
    if use_nb_if_overdispersed and disp > 1.5:
        nb = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=1.0), offset=offset).fit()

    return {'poisson': pois, 'negative_binomial': nb, 'dispersion': disp}


def main():
    """Main analysis pipeline."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python campaign_analysis.py <data_file.csv> [output_dir]")
        print("\nThis script analyzes Reddit data for campaign impacts and behavioral language.")
        print("Expected CSV columns: created_utc (or date), title, selftext (or body)")
        sys.exit(1)
    
    # Load data
    data_file = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else '.'
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    df = load_reddit_data(data_file)
    
    # Filter to research period (2019-2023)
    df = df[(df['created_utc'] >= '2019-01-01') & (df['created_utc'] <= '2023-12-31')]
    print(f"\nFiltered to research period: {len(df):,} posts (2019-2023)")
    
    # Run analyses
    print("\n" + "=" * 80)
    print("RUNNING CAMPAIGN IMPACT ANALYSIS")
    print("=" * 80)
    
    # 1. Campaign volume impact
    impacts = calculate_campaign_volume_impact(df, FASHION_REVOLUTION_PERIODS)
    
    # 2. Behavioral language analysis
    behavioral_df, percentages = analyze_behavioral_language(df)


# 3. Weekly panel (SDI + sentiment + purchase intent) + VAR + count-ITS robustness
weekly = build_weekly_panel_with_sdi(df, min_week_posts=10)
weekly = add_campaign_week_flag(weekly, FASHION_REVOLUTION_PERIODS)

# Save weekly panel
weekly.to_csv(output_path / 'weekly_panel_sdi_sentiment_purchase.csv', index=False)
print(f"✓ Saved weekly panel: {output_path / 'weekly_panel_sdi_sentiment_purchase.csv'}")

# VAR
try:
    var_res, lag_p, granger = run_var_on_weekly_panel(weekly)
    with open(output_path / 'var_summary.txt', 'w') as f:
        f.write(str(var_res.summary()))
        f.write("\n\nSelected lag order (AIC): %s\n" % lag_p)
        f.write("Granger p-values:\n")
        for k,v in granger.items():
            f.write(f"  {k}: {v:.6f}\n")
    print(f"✓ Saved VAR summary: {output_path / 'var_summary.txt'}")
except Exception as e:
    print("VAR step skipped:", e)

# Count ITS (Poisson/NB) on sustainability-post counts (offset by total volume)
try:
    its = fit_count_its_glm(weekly, outcome='Sustain_posts')
    with open(output_path / 'count_its_summary.txt', 'w') as f:
        f.write("Dispersion (Poisson Pearson chi2/df): %.3f\n\n" % its['dispersion'])
        f.write("POISSON GLM ITS\n")
        f.write(str(its['poisson'].summary()))
        if its['negative_binomial'] is not None:
            f.write("\n\nNEGATIVE BINOMIAL GLM ITS\n")
            f.write(str(its['negative_binomial'].summary()))
    print(f"✓ Saved count ITS summary: {output_path / 'count_its_summary.txt'}")
except Exception as e:
    print("Count ITS step skipped:", e)
    
    # Generate visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    plot_campaign_volume_impact(
        impacts, 
        output_file=output_path / 'campaign_volume_impact.png'
    )
    
    plot_behavioral_language_analysis(
        percentages,
        output_file=output_path / 'behavioral_language_analysis.png'
    )
    
    # Generate summary
    generate_summary_report(
        df, impacts, percentages,
        output_file=output_path / 'analysis_summary.txt'
    )
    
    # Save detailed results
    if behavioral_df is not None:
        results_file = output_path / 'behavioral_classification_results.csv'
        behavioral_df.to_csv(results_file, index=False)
        print(f"✓ Saved detailed results: {results_file}")
    
    print("\n" + "=" * 80)
    print("✓ ANALYSIS COMPLETE!")
    print("=" * 80)
    print(f"\nOutputs saved to: {output_path}")
    print("  1. campaign_volume_impact.png")
    print("  2. behavioral_language_analysis.png")
    print("  3. analysis_summary.txt")
    print("  4. behavioral_classification_results.csv")


if __name__ == "__main__":
    main()