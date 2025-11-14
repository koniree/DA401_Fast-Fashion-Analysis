#!/usr/bin/env python3
"""
Filter Reddit submissions and comments by keywords and export to CSV.
Supports both file types with appropriate field filtering.
OPTIMIZED: Skips entries without keywords before JSON parsing.
INCLUDES: Date extraction and binary variables.
"""

import zstandard as zstd
import json
import csv
import sys
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# Keywords to search for (case-insensitive)
KEYWORDS = [
    "fast fashion",
    "zara",
    "H&amp;M",
    "forever 21",
    "shein",
    "sustainable",
    "environment",
    "ethical"
]

# Brand keywords for binary variable
BRAND_KEYWORDS = [
    "zara",
    "H&amp;M",
    "forever 21",
    "shein",
    "uniqlo",
    "primark",
    "fashion nova"
]

# Sustainability keywords for binary variable
SUSTAINABILITY_KEYWORDS = [
    "sustainable",
    "sustainability",
    "environment",
    "environmental",
    "ethical",
    "ethics",
    "eco-friendly",
    "eco friendly",
    "green fashion",
    "slow fashion"
]

# Define which original fields to keep for each type
SUBMISSION_ORIGINAL_FIELDS = [
    'id', 'permalink', 'title', 'selftext', 'url', 
    'author', 'score', 'num_comments', 'created_utc'
]

COMMENT_ORIGINAL_FIELDS = [
    'id', 'parent_id', 'link_id', 'body', 
    'author', 'score', 'created_utc'
]


def stream_zst_file(file_path, chunk_size=65536):
    """Stream decompress a .zst file line by line."""
    with open(file_path, 'rb') as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            text_buffer = ""
            
            while True:
                chunk = reader.read(chunk_size)
                if not chunk:
                    break
                
                try:
                    text_chunk = chunk.decode('utf-8', errors='ignore')
                except UnicodeDecodeError:
                    continue
                    
                text_buffer += text_chunk
                lines = text_buffer.split('\n')
                text_buffer = lines[-1]
                
                for line in lines[:-1]:
                    if line.strip():
                        yield line
            
            if text_buffer.strip():
                yield text_buffer


def detect_file_type(file_path, sample_size=100):
    """
    Auto-detect whether file contains submissions or comments.
    
    Args:
        file_path: Path to the .zst file
        sample_size: Number of lines to check
    
    Returns:
        'submission' or 'comment' or None if cannot determine
    """
    submission_indicators = 0
    comment_indicators = 0
    
    for i, line in enumerate(stream_zst_file(file_path)):
        if i >= sample_size:
            break
        
        try:
            data = json.loads(line)
            
            # Submissions have 'title' and 'selftext'
            if 'title' in data and 'selftext' in data:
                submission_indicators += 1
            
            # Comments have 'body' and 'parent_id' and 'link_id'
            if 'body' in data and 'parent_id' in data and 'link_id' in data:
                comment_indicators += 1
                
        except json.JSONDecodeError:
            continue
    
    if submission_indicators > comment_indicators:
        return 'submission'
    elif comment_indicators > submission_indicators:
        return 'comment'
    else:
        return None


def quick_keyword_check(line, keywords):
    """
    Fast check if line contains any keyword before full JSON parsing.
    
    Args:
        line: Raw JSON line string
        keywords: List of keywords to search for
    
    Returns:
        bool: True if any keyword found
    """
    line_lower = line.lower()
    return any(keyword.lower() in line_lower for keyword in keywords)


def contains_keywords(text, keywords):
    """
    Check if text contains any of the keywords (case-insensitive).
    
    Args:
        text: Text to search in
        keywords: List of keywords to search for
    
    Returns:
        Tuple of (bool, list of matched keywords)
    """
    if not text:
        return False, []
    
    text_lower = text.lower()
    matched = []
    
    for keyword in keywords:
        if keyword.lower() in text_lower:
            matched.append(keyword)
    
    return len(matched) > 0, matched


def check_binary_mentions(text, brand_keywords, sustainability_keywords):
    """
    Check for brand mentions and sustainability discussion.
    
    Args:
        text: Text to search in
        brand_keywords: List of brand keywords
        sustainability_keywords: List of sustainability keywords
    
    Returns:
        Tuple of (brand_mention: int, sustainability_discussion: int, 
                  brands_found: list, sustainability_terms_found: list)
    """
    if not text:
        return 0, 0, [], []
    
    text_lower = text.lower()
    
    # Check for brand mentions
    brands_found = []
    for brand in brand_keywords:
        if brand.lower() in text_lower:
            brands_found.append(brand)
    
    # Check for sustainability discussion
    sustainability_found = []
    for term in sustainability_keywords:
        if term.lower() in text_lower:
            sustainability_found.append(term)
    
    brand_mention = 1 if brands_found else 0
    sustainability_discussion = 1 if sustainability_found else 0
    
    return brand_mention, sustainability_discussion, brands_found, sustainability_found


def format_date(created_utc):
    """
    Convert Unix timestamp to readable date formats.
    
    Args:
        created_utc: Unix timestamp (seconds since epoch)
    
    Returns:
        Dict with date fields
    """
    try:
        dt = datetime.utcfromtimestamp(created_utc)
        return {
            'date_iso': dt.strftime('%Y-%m-%d %H:%M:%S'),
            'date': dt.strftime('%Y-%m-%d'),
            'year': dt.year,
            'month': dt.month,
            'year_month': dt.strftime('%Y-%m'),
            'day_of_week': dt.strftime('%A'),
            'quarter': f"Q{(dt.month-1)//3 + 1}"
        }
    except (ValueError, OSError, OverflowError):
        return {
            'date_iso': None,
            'date': None,
            'year': None,
            'month': None,
            'year_month': None,
            'day_of_week': None,
            'quarter': None
        }


def filter_original_fields(data, file_type):
    """
    Keep only specified original fields based on file type.
    
    Args:
        data: Original data dict
        file_type: 'submission' or 'comment'
    
    Returns:
        Filtered dict with only allowed original fields
    """
    if file_type == 'submission':
        allowed_fields = SUBMISSION_ORIGINAL_FIELDS
        # Handle num_comments vs num_com discrepancy
        filtered = {}
        for field in allowed_fields:
            if field == 'num_comments':
                # Try both possible field names
                filtered[field] = data.get('num_comments') or data.get('num_com')
            else:
                filtered[field] = data.get(field)
    else:  # comment
        allowed_fields = COMMENT_ORIGINAL_FIELDS
        filtered = {field: data.get(field) for field in allowed_fields}
        
        # Calculate text_length if not present
        if 'text_length' not in filtered:
            body = data.get('body', '')
            filtered['text_length'] = len(body) if body else 0
    
    return filtered


def filter_reddit_data(input_file, output_file, file_type=None, keywords=None, batch_size=1000):
    """
    Filter Reddit data (submissions or comments) by keywords and save to CSV.
    Keeps only specified original fields and all newly created fields.
    
    Args:
        input_file: Path to input .zst file
        output_file: Path to output CSV file
        file_type: 'submission' or 'comment' (auto-detect if None)
        keywords: List of keywords to search for (default: KEYWORDS)
        batch_size: Number of rows to accumulate before writing
    """
    if keywords is None:
        keywords = KEYWORDS
    
    # Auto-detect file type if not specified
    if file_type is None:
        print("Auto-detecting file type...")
        file_type = detect_file_type(input_file)
        if file_type is None:
            print("Error: Could not determine file type. Please specify --submission or --comment")
            return
        print(f"✓ Detected file type: {file_type}")
    
    print(f"\nProcessing {file_type} file: {input_file}")
    print(f"Searching for keywords: {', '.join(keywords)}")
    
    if file_type == 'submission':
        print(f"Original fields to keep: {', '.join(SUBMISSION_ORIGINAL_FIELDS)}")
        search_fields_desc = "title + selftext"
    else:
        print(f"Original fields to keep: {', '.join(COMMENT_ORIGINAL_FIELDS)}")
        search_fields_desc = "body"
    
    print(f"Search fields: {search_fields_desc}")
    print(f"Optimization: Skipping entries without keywords before JSON parsing")
    print("-" * 70)
    
    batch = []
    headers = None
    csv_file = None
    csv_writer = None
    
    # Statistics
    total_processed = 0
    total_skipped = 0
    total_matched = 0
    keyword_stats = defaultdict(int)
    brand_mention_count = 0
    sustainability_mention_count = 0
    both_mentions_count = 0
    earliest_date = None
    latest_date = None
    
    try:
        csv_file = open(output_file, 'w', newline='', encoding='utf-8')
        
        for line_num, line in enumerate(stream_zst_file(input_file), 1):
            total_processed += 1
            
            # Quick keyword check before parsing
            if not quick_keyword_check(line, keywords):
                total_skipped += 1
                continue
            
            try:
                original_data = json.loads(line)
                
                # Get text to search based on file type
                if file_type == 'submission':
                    title = original_data.get('title', '')
                    selftext = original_data.get('selftext', '')
                    search_text = f"{title} {selftext}"
                else:  # comment
                    search_text = original_data.get('body', '')
                
                # Check for keyword matches
                has_match, matched_keywords = contains_keywords(search_text, keywords)
                
                if has_match:
                    # Start with filtered original fields
                    data = filter_original_fields(original_data, file_type)
                    
                    # Add date fields
                    created_utc = original_data.get('created_utc')
                    if created_utc:
                        date_info = format_date(created_utc)
                        data.update(date_info)
                        
                        # Track date range
                        date_str = date_info.get('date_iso')
                        if date_str:
                            if earliest_date is None or date_str < earliest_date:
                                earliest_date = date_str
                            if latest_date is None or date_str > latest_date:
                                latest_date = date_str
                    
                    # Add matched keywords
                    data['matched_keywords'] = ', '.join(matched_keywords)
                    
                    # Check for binary variables
                    brand_mention, sustainability_discussion, brands_found, sustainability_found = \
                        check_binary_mentions(search_text, BRAND_KEYWORDS, SUSTAINABILITY_KEYWORDS)
                    
                    # Add binary columns and details
                    data['brand_mention'] = brand_mention
                    data['sustainability_discussion'] = sustainability_discussion
                    data['brands_mentioned'] = ', '.join(brands_found) if brands_found else ''
                    data['sustainability_terms'] = ', '.join(sustainability_found) if sustainability_found else ''
                    
                    # Update stats
                    total_matched += 1
                    for kw in matched_keywords:
                        keyword_stats[kw] += 1
                    
                    if brand_mention:
                        brand_mention_count += 1
                    if sustainability_discussion:
                        sustainability_mention_count += 1
                    if brand_mention and sustainability_discussion:
                        both_mentions_count += 1
                    
                    # Initialize CSV writer with headers from first matched row
                    if headers is None:
                        headers = list(data.keys())
                        csv_writer = csv.DictWriter(csv_file, fieldnames=headers)
                        csv_writer.writeheader()
                        print(f"CSV initialized with {len(headers)} columns")
                        print(f"Columns: {', '.join(headers[:10])}{'...' if len(headers) > 10 else ''}")
                        print()
                    
                    # Add to batch
                    batch.append(data)
                    
                    # Write batch when it reaches batch_size
                    if len(batch) >= batch_size:
                        csv_writer.writerows(batch)
                        batch = []
                        skip_rate = (total_skipped / total_processed * 100)
                        print(f"Processed: {total_processed:,} | Matched: {total_matched:,} | Skipped: {total_skipped:,} ({skip_rate:.1f}%)", end='\r')
                    
            except json.JSONDecodeError:
                continue
            except Exception as e:
                print(f"\nWarning: Error at line {line_num}: {e}")
                continue
        
        # Write remaining batch
        if batch and csv_writer:
            csv_writer.writerows(batch)
        
        print(f"\n")
        print("=" * 70)
        print(f"✓ Processing complete!")
        print(f"✓ File type: {file_type}")
        print(f"✓ Total lines processed: {total_processed:,}")
        print(f"✓ Lines skipped (no keywords): {total_skipped:,} ({total_skipped/total_processed*100:.1f}%)")
        print(f"✓ Lines parsed (had keywords): {total_processed - total_skipped:,}")
        print(f"✓ Entries matched (confirmed): {total_matched:,} ({total_matched/total_processed*100:.2f}%)")
        print(f"✓ Output saved to: {output_file}")
        print()
        
        if earliest_date and latest_date:
            print("Date Range:")
            print(f"  Earliest: {earliest_date}")
            print(f"  Latest: {latest_date}")
            print()
        
        print("Performance gain:")
        print(f"  Avoided parsing {total_skipped:,} JSON objects ({total_skipped/total_processed*100:.1f}% efficiency)")
        print()
        
        print("Binary Variable Statistics:")
        if total_matched > 0:
            print(f"  Entries with brand mentions: {brand_mention_count:,} ({brand_mention_count/total_matched*100:.1f}%)")
            print(f"  Entries with sustainability discussion: {sustainability_mention_count:,} ({sustainability_mention_count/total_matched*100:.1f}%)")
            print(f"  Entries with BOTH: {both_mentions_count:,} ({both_mentions_count/total_matched*100:.1f}%)")
        print()
        
        print("Keyword breakdown:")
        for keyword, count in sorted(keyword_stats.items(), key=lambda x: -x[1]):
            if count > 0:
                print(f"  '{keyword}': {count:,} entries")
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        raise
    finally:
        if csv_file:
            csv_file.close()


def preview_sample_data(input_file, num_samples=10, file_type=None, keywords=None):
    """Preview sample entries that match keywords."""
    if keywords is None:
        keywords = KEYWORDS
    
    # Auto-detect file type if not specified
    if file_type is None:
        print("Auto-detecting file type...")
        file_type = detect_file_type(input_file)
        if file_type is None:
            print("Error: Could not determine file type")
            return
        print(f"✓ Detected file type: {file_type}\n")
    
    print(f"Finding sample {file_type}s with keywords: {', '.join(keywords)}")
    print(f"Using optimized keyword filtering")
    print("-" * 70)
    
    found = 0
    processed = 0
    skipped = 0
    
    for line in stream_zst_file(input_file):
        if found >= num_samples:
            break
        
        processed += 1
        
        # Quick check before parsing
        if not quick_keyword_check(line, keywords):
            skipped += 1
            continue
        
        try:
            data = json.loads(line)
            
            # Get text based on file type
            if file_type == 'submission':
                title = data.get('title', '')
                selftext = data.get('selftext', '')
                search_text = f"{title} {selftext}"
            else:  # comment
                search_text = data.get('body', '')
            
            has_match, matched_keywords = contains_keywords(search_text, keywords)
            
            if has_match:
                found += 1
                
                # Format date
                created_utc = data.get('created_utc')
                date_info = format_date(created_utc) if created_utc else {}
                
                # Check binary variables
                brand_mention, sustainability_discussion, brands_found, sustainability_found = \
                    check_binary_mentions(search_text, BRAND_KEYWORDS, SUSTAINABILITY_KEYWORDS)
                
                print(f"\n[{found}] Type: {file_type}")
                print(f"    ID: {data.get('id', 'unknown')}")
                print(f"    Date: {date_info.get('date_iso', 'Unknown')}")
                print(f"    Year-Month: {date_info.get('year_month', 'Unknown')}")
                print(f"    Author: u/{data.get('author', 'unknown')}")
                print(f"    Score: {data.get('score', 0)}")
                print(f"    Matched: {', '.join(matched_keywords)}")
                print(f"    Brand Mention: {brand_mention} {('(' + ', '.join(brands_found) + ')') if brands_found else ''}")
                print(f"    Sustainability Discussion: {sustainability_discussion} {('(' + ', '.join(sustainability_found) + ')') if sustainability_found else ''}")
                
                if file_type == 'submission':
                    print(f"    Title: {title[:100]}...")
                    if selftext:
                        print(f"    Body: {selftext[:150]}...")
                else:  # comment
                    print(f"    Body: {search_text[:200]}...")
                    print(f"    Parent ID: {data.get('parent_id', 'unknown')}")
                    
        except:
            continue
    
    print(f"\n✓ Found {found} matching entries")
    print(f"✓ Scanned {processed:,} lines")
    print(f"✓ Skipped {skipped:,} lines without keywords ({skipped/processed*100:.1f}%)")


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Filter data (auto-detect type):")
        print("    python reddit_filter.py <input.zst> <output.csv> [batch_size]")
        print("\n  Filter data (specify type):")
        print("    python reddit_filter.py <input.zst> <output.csv> --submission [batch_size]")
        print("    python reddit_filter.py <input.zst> <output.csv> --comment [batch_size]")
        print("\n  Preview sample matches:")
        print("    python reddit_filter.py <input.zst> --preview [num_samples]")
        print("    python reddit_filter.py <input.zst> --preview --submission [num_samples]")
        print("    python reddit_filter.py <input.zst> --preview --comment [num_samples]")
        print("\nKeywords searched (case-insensitive):")
        for kw in KEYWORDS:
            print(f"  - '{kw}'")
        print("\nOriginal fields kept:")
        print("  Submissions:", ', '.join(SUBMISSION_ORIGINAL_FIELDS))
        print("  Comments:", ', '.join(COMMENT_ORIGINAL_FIELDS))
        print("\nNewly created fields (kept for both types):")
        print("  - Date fields: date_iso, date, year, month, year_month, day_of_week, quarter")
        print("  - Keyword fields: matched_keywords")
        print("  - Binary variables: brand_mention, sustainability_discussion")
        print("  - Details: brands_mentioned, sustainability_terms")
        print("\nExamples:")
        print("  python reddit_filter.py submissions.zst filtered_submissions.csv")
        print("  python reddit_filter.py comments.zst filtered_comments.csv --comment")
        print("  python reddit_filter.py data.zst --preview 20")
        sys.exit(1)
    
    input_file = sys.argv[1]
    
    if not Path(input_file).exists():
        print(f"Error: File '{input_file}' not found")
        sys.exit(1)
    
    # Check for file type specification
    file_type = None
    if '--submission' in sys.argv:
        file_type = 'submission'
        sys.argv.remove('--submission')
    elif '--comment' in sys.argv:
        file_type = 'comment'
        sys.argv.remove('--comment')
    
    # Preview mode
    if len(sys.argv) > 2 and sys.argv[2] == '--preview':
        num_samples = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        preview_sample_data(input_file, num_samples, file_type)
        return
    
    if len(sys.argv) < 3:
        print("Error: Output file required (or use --preview)")
        sys.exit(1)
    
    output_file = sys.argv[2]
    batch_size = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    
    filter_reddit_data(input_file, output_file, file_type, KEYWORDS, batch_size)


if __name__ == "__main__":
    main()