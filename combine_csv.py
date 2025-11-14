#!/usr/bin/env python3
"""
Combine multiple CSV files by type.
- Combines all files ending with _comments.csv into comments.csv
- Combines all files ending with _sub.csv into submissions.csv
"""

import pandas as pd
from pathlib import Path
import sys


def combine_csv_files(data_folder, output_folder=None, suffix_mapping=None):
    """
    Combine CSV files by suffix pattern.
    
    Args:
        data_folder: Path to folder containing CSV files
        output_folder: Where to save combined files (defaults to data_folder)
        suffix_mapping: Dict mapping suffix patterns to output filenames
    """
    if suffix_mapping is None:
        suffix_mapping = {
            '_comments.csv': 'comments.csv',
            '_sub.csv': 'submissions.csv'
        }
    
    data_path = Path(data_folder)
    if not data_path.exists():
        print(f"Error: Folder '{data_folder}' not found")
        return
    
    if output_folder is None:
        output_folder = data_folder
    
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Searching in: {data_path}")
    print(f"Output folder: {output_path}")
    print("=" * 70)
    
    # Process each suffix pattern
    for suffix, output_filename in suffix_mapping.items():
        print(f"\nProcessing files ending with '{suffix}'...")
        
        # Find all matching CSV files
        csv_files = sorted(data_path.glob(f'*{suffix}'))
        
        if not csv_files:
            print(f"  ⚠ No files found matching pattern '*{suffix}'")
            continue
        
        print(f"  Found {len(csv_files)} files:")
        for f in csv_files:
            print(f"    - {f.name}")
        
        # Combine the CSV files
        combined_df = None
        total_rows = 0
        
        for i, csv_file in enumerate(csv_files):
            try:
                print(f"\n  Reading {csv_file.name}...", end=' ')
                df = pd.read_csv(csv_file)
                rows = len(df)
                total_rows += rows
                print(f"({rows:,} rows)")
                
                if combined_df is None:
                    combined_df = df
                    print(f"    Columns: {', '.join(df.columns[:5])}{'...' if len(df.columns) > 5 else ''}")
                else:
                    # Check if columns match
                    if list(df.columns) != list(combined_df.columns):
                        print(f"    ⚠ Warning: Column mismatch detected!")
                        print(f"      Expected: {list(combined_df.columns)}")
                        print(f"      Got: {list(df.columns)}")
                        print(f"    Attempting to merge with column alignment...")
                    
                    combined_df = pd.concat([combined_df, df], ignore_index=True)
                    
            except Exception as e:
                print(f"    ✗ Error reading {csv_file.name}: {e}")
                continue
        
        if combined_df is not None and len(combined_df) > 0:
            # Save combined file
            output_file = output_path / output_filename
            print(f"\n  Saving combined file to: {output_file}")
            combined_df.to_csv(output_file, index=False)
            
            print(f"  ✓ Successfully combined {len(csv_files)} files")
            print(f"  ✓ Total rows: {total_rows:,}")
            print(f"  ✓ Output: {output_file}")
            print(f"  ✓ Columns: {len(combined_df.columns)}")
            
            # Show some statistics
            print(f"\n  Statistics:")
            print(f"    Shape: {combined_df.shape}")
            if 'date' in combined_df.columns or 'year' in combined_df.columns:
                if 'year' in combined_df.columns:
                    year_counts = combined_df['year'].value_counts().sort_index()
                    print(f"    Years: {dict(year_counts)}")
            if 'matched_keywords' in combined_df.columns:
                total_matches = combined_df['matched_keywords'].notna().sum()
                print(f"    Entries with keywords: {total_matches:,}")
        else:
            print(f"  ✗ No data to save")
    
    print("\n" + "=" * 70)
    print("✓ Processing complete!")


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python combine_csv_files.py <data_folder> [output_folder]")
        print("\nDescription:")
        print("  Combines CSV files in data_folder:")
        print("    - All files ending with '_comments.csv' → comments.csv")
        print("    - All files ending with '_sub.csv' → submissions.csv")
        print("\nExamples:")
        print("  python combine_csv_files.py ./data")
        print("  python combine_csv_files.py ./data ./output")
        sys.exit(1)
    
    data_folder = sys.argv[1]
    output_folder = sys.argv[2] if len(sys.argv) > 2 else None
    
    combine_csv_files(data_folder, output_folder)


if __name__ == "__main__":
    main()