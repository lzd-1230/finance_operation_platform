import os
import sys
import pandas as pd

# Add parent directory to path to import backend modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_sources.preprocessor import DataPreprocessor

def process_all_stocks():
    """
    Process all stocks in database/stockData and save to database/trainDataset
    with uniform technical indicators.
    """
    # Define paths
    base_dir = os.path.dirname(os.path.abspath(__file__))
    source_dir = os.path.join(base_dir, "database", "stockData")
    target_dir = os.path.join(base_dir, "database", "trainDataset")
    
    if not os.path.exists(source_dir):
        print(f"Source directory not found: {source_dir}")
        return
        
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Define indicators to match the 21-feature standard
    # Base features (10): Open, Close, High, Low, Vol, Amount, Amplitude, ChgPct, ChgAmt, Turnover
    # Added features (11): MACD(3), Boll(3), RSI(1), CCI(1), DX(1), SMA(2)
    indicators = [
        'macd', 'boll', 'rsi_30', 'cci_30', 'dx_30', 
        'close_30_sma', 'close_60_sma'
    ]
    
    # Process each file
    processed_count = 0
    errors = 0
    
    print(f"Processing stocks from {source_dir} to {target_dir}...")
    
    for filename in os.listdir(source_dir):
        if not filename.endswith(".csv"):
            continue
            
        try:
            source_path = os.path.join(source_dir, filename)
            df = pd.read_csv(source_path)
            
            # Skip if empty
            if df.empty:
                print(f"Skipping empty file: {filename}")
                continue
                
            # Add indicators
            df_processed = preprocessor.add_technical_indicators(df, indicators)
            
            # Standardize columns: keep only OHLCV, Amount and Indicators
            # Explicitly list all generated indicator columns
            indicator_cols = [
                'macd', 'macd_signal', 'macd_hist',
                'boll_ub', 'boll_lb', 'boll_mb',
                'rsi_30', 'cci_30', 'dx_30',
                'close_30_sma', 'close_60_sma'
            ]
            
            keep_cols = [
                # Identifiers
                'date', 'code', '日期', '股票代码',
                # OHLCV + Amount (Chinese)
                '开盘', '收盘', '最高', '最低', '成交量', '成交额',
                # OHLCV + Amount (English)
                'open', 'close', 'high', 'low', 'volume', 'amount'
            ] + indicator_cols
            
            # Filter columns that exist in the dataframe
            final_cols = [c for c in keep_cols if c in df_processed.columns]
            df_final = df_processed[final_cols]
            
            # Save to train dataset
            target_path = os.path.join(target_dir, filename)
            df_final.to_csv(target_path, index=False)
            
            print(f"Processed {filename}: {df.shape[1]} -> {df_final.shape[1]} features (standardized)")
            processed_count += 1
            
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            errors += 1
            
    print(f"\nCompleted! Processed: {processed_count}, Errors: {errors}")
    print("All stocks in database/trainDataset should now have consistent features.")

if __name__ == "__main__":
    process_all_stocks()
