"""
Data management API routes.
"""

import os
import sys
import json
import asyncio
from pathlib import Path
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from data_sources.akshare_source import AKShareDataSource
from data_sources.preprocessor import DataPreprocessor, TRAINING_INDICATORS
from core.config import SystemConfig

router = APIRouter()

# Data source registry
_data_sources = {
    'akshare': AKShareDataSource()
}
_current_source = 'akshare'


def _is_etf_code(symbol: str) -> bool:
    """Best-effort ETF code detection (same rule as AKShareDataSource)."""
    return len(symbol) == 6 and symbol.startswith(('51', '52', '15', '16', '11', '56'))


def _looks_like_nav_fallback_frame(df) -> bool:
    """
    Detect suspicious NAV-derived OHLCV rows.

    Heuristic:
    - volume/amount/turnover are all zero;
    - high/low are exact envelope of open/close;
    - open ~= previous close for most rows.
    """
    import pandas as pd

    if df is None or df.empty or len(df) < 3:
        return False

    def _pick_col(candidates):
        for c in candidates:
            if c in df.columns:
                return c
        return None

    open_col = _pick_col(["开盘", "open", "Open"])
    close_col = _pick_col(["收盘", "close", "Close"])
    high_col = _pick_col(["最高", "high", "High"])
    low_col = _pick_col(["最低", "low", "Low"])
    vol_col = _pick_col(["成交量", "volume", "Volume", "vol"])
    amt_col = _pick_col(["成交额", "amount", "Amount"])
    turn_col = _pick_col(["换手率", "turnover", "Turnover"])

    if not all([open_col, close_col, high_col, low_col]):
        return False
    if not (vol_col or amt_col or turn_col):
        return False

    o = pd.to_numeric(df[open_col], errors="coerce")
    c = pd.to_numeric(df[close_col], errors="coerce")
    h = pd.to_numeric(df[high_col], errors="coerce")
    l = pd.to_numeric(df[low_col], errors="coerce")

    if o.isna().all() or c.isna().all() or h.isna().all() or l.isna().all():
        return False

    eps = 1e-8
    shape_ok = ((h - pd.concat([o, c], axis=1).max(axis=1)).abs() <= eps) & (
        (l - pd.concat([o, c], axis=1).min(axis=1)).abs() <= eps
    )
    prev_close_ok = (o.iloc[1:].reset_index(drop=True) - c.iloc[:-1].reset_index(drop=True)).abs() <= eps

    zero_masks = []
    if vol_col:
        v = pd.to_numeric(df[vol_col], errors="coerce").fillna(0.0)
        zero_masks.append((v.abs() <= eps))
    if amt_col:
        a = pd.to_numeric(df[amt_col], errors="coerce").fillna(0.0)
        zero_masks.append((a.abs() <= eps))
    if turn_col:
        t = pd.to_numeric(df[turn_col], errors="coerce").fillna(0.0)
        zero_masks.append((t.abs() <= eps))

    if not zero_masks:
        return False

    zero_all = zero_masks[0]
    for m in zero_masks[1:]:
        zero_all = zero_all & m

    valid_rows = min(len(df) - 1, len(prev_close_ok))
    if valid_rows <= 0:
        return False

    suspicious_rows = (shape_ok.iloc[1:].reset_index(drop=True) & prev_close_ok & zero_all.iloc[1:].reset_index(drop=True))
    ratio = suspicious_rows.mean() if len(suspicious_rows) > 0 else 0.0

    # Require strong signal to avoid false positives on occasional zero-volume days.
    return len(suspicious_rows) >= 3 and ratio >= 0.8


class DataSourceInfo(BaseModel):
    id: str
    name: str
    is_active: bool
    is_available: bool


class StockInfo(BaseModel):
    code: str
    name: str


class StockDataRequest(BaseModel):
    symbol: str
    start_date: str = "20000101"
    end_date: Optional[str] = None
    adjust: str = "qfq"
    allow_nav_fallback: bool = False  # Allow NAV-derived ETF data when market data unavailable


class DataProcessRequest(BaseModel):
    code: str
    train_ratio: float = 0.8


@router.get("/sources", response_model=List[DataSourceInfo])
async def list_data_sources():
    """List all available data sources."""
    sources = []
    for source_id, source in _data_sources.items():
        sources.append(DataSourceInfo(
            id=source_id,
            name=source.get_source_name(),
            is_active=(source_id == _current_source),
            is_available=source.is_available()
        ))
    return sources


@router.get("/files")
async def list_downloaded_files(
    include_row_counts: bool = Query(True, description="Count CSV rows for each file"),
    include_names: bool = Query(True, description="Resolve stock/ETF names from data source")
):
    """List all downloaded stock data files (raw data only)."""
    def _list_files():
        import glob
        from datetime import datetime

        config = SystemConfig()
        files = []

        name_lookup = {}

        if include_names:
            # Get stock/ETF name lookup from data source cache
            source = _data_sources[_current_source]

            # Build name lookup from cached stock list
            try:
                stocks = source.list_available_stocks()
                for s in stocks:
                    name_lookup[s['code']] = s['name']
            except Exception as e:
                print(f"[FILES] Failed to load stock names: {e}")

            # Also get ETF names (separate try-except to avoid one failure affecting the other)
            try:
                etfs = source.list_available_etfs()
                for e in etfs:
                    name_lookup[e['code']] = e['name']
            except Exception as ex:
                print(f"[FILES] Failed to load ETF names: {ex}")

        # Scan raw data directory
        raw_path = config.paths.stock_data_path

        if os.path.exists(raw_path):
            csv_files = glob.glob(os.path.join(raw_path, "*.csv"))
            for file_path in csv_files:
                code = os.path.splitext(os.path.basename(file_path))[0]
                stat = os.stat(file_path)

                row_count = None
                if include_row_counts:
                    try:
                        with open(file_path, "r", encoding="utf-8-sig", errors="ignore") as f:
                            row_count = max(sum(1 for _ in f) - 1, 0)
                    except Exception:
                        row_count = 0

                # Get name from lookup
                name = name_lookup.get(code, "")
                asset_type = "etf" if _is_etf_code(code) else "stock"

                files.append({
                    "code": code,
                    "name": name,
                    "asset_type": asset_type,
                    "asset_type_label": "ETF" if asset_type == "etf" else "股票",
                    "file_path": file_path,
                    "size_kb": round(stat.st_size / 1024, 2),
                    "modified_at": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "row_count": row_count,
                    "dataset": "raw"  # 统一标记为 raw
                })

        # Sort by modified time, newest first
        files.sort(key=lambda x: x["modified_at"], reverse=True)
        return {"files": files}

    return await asyncio.to_thread(_list_files)


@router.get("/names")
async def resolve_security_names(
    codes: List[str] = Query(default=[], description="Stock/ETF codes to resolve")
):
    """Resolve stock/ETF names from local cache without scanning data files."""
    normalized_codes = sorted({
        str(code).strip()
        for code in codes
        if str(code).strip()
    })

    def _load_name_cache():
        config = SystemConfig()
        data_root = Path(config.paths.stock_data_path).parent
        name_lookup = {}

        for filename in ("stocks_cache.json", "etfs_cache.json"):
            cache_path = data_root / filename
            if not cache_path.exists():
                continue
            try:
                with cache_path.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                items = payload.get("items", []) if isinstance(payload, dict) else payload
                for item in items:
                    code = str(item.get("code", "")).strip()
                    name = str(item.get("name", "")).strip()
                    if code and name:
                        name_lookup[code] = name
            except Exception as e:
                print(f"[NAMES] Failed to read {cache_path}: {e}")

        if not normalized_codes:
            return {"names": name_lookup}

        return {
            "names": {
                code: name_lookup.get(code, "")
                for code in normalized_codes
            }
        }

    return await asyncio.to_thread(_load_name_cache)


@router.post("/sources/{source_id}/switch")
async def switch_data_source(source_id: str):
    """Switch to a different data source."""
    global _current_source
    
    if source_id not in _data_sources:
        raise HTTPException(status_code=404, detail=f"Data source '{source_id}' not found")
    
    _current_source = source_id
    return {"message": f"Switched to {source_id}", "active_source": source_id}


@router.get("/stocks")
async def list_stocks(
    market: Optional[str] = Query(None, description="Market filter: sh, sz, or all"),
    page: int = Query(1, description="Page number (1-indexed)"),
    page_size: int = Query(100, description="Number of stocks per page")
):
    """List available stocks from current data source.

    Response format: { "stocks": [StockInfo, ...] }
    """
    source = _data_sources[_current_source]

    try:
        def _fetch_stocks():
            # Get all stocks from source
            all_stocks = source.list_available_stocks(market)

            # Calculate pagination
            start_idx = (page - 1) * page_size
            end_idx = start_idx + page_size

            # Apply pagination
            paginated_stocks = all_stocks[start_idx:end_idx]

            # Get row counts for each stock
            import pandas as pd
            from core.config import SystemConfig
            config = SystemConfig()

            result = []
            for s in paginated_stocks:
                stock_info = {
                    'code': s['code'],
                    'name': s.get('name', ''),
                    'row_count': 0
                }

                # Try to get row count from data file
                try:
                    file_path = os.path.join(config.paths.stock_data_path, f"{s['code']}.csv")
                    if os.path.exists(file_path):
                        df = pd.read_csv(file_path, encoding='utf-8-sig')
                        stock_info['row_count'] = len(df)
                except:
                    pass

                result.append(stock_info)
            return result

        result = await asyncio.to_thread(_fetch_stocks)
        return {"stocks": result}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stocks/search")
async def search_stocks(
    keyword: str = Query(..., description="Search keyword"),
    limit: int = Query(20, description="Maximum results")
):
    """Search stocks by code or name."""
    source = _data_sources[_current_source]
    
    try:
        results = source.search_stocks(keyword)
        return [StockInfo(**s) for s in results[:limit]]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stocks/{code}/check")
async def check_stock_availability(code: str):
    """
    Check if stock/ETF data is available from source.
    Returns availability status, type (stock/ETF), and date range.
    """
    source = _data_sources[_current_source]
    
    try:
        result = source.check_data_availability(code)
        return {
            "code": code,
            **result
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stocks/download")
async def download_stock_data(request: StockDataRequest):
    """Download and save stock historical data."""
    source = _data_sources[_current_source]
    config = SystemConfig()
    
    try:
        from datetime import datetime

        end_date = request.end_date or datetime.now().strftime("%Y%m%d")
        df = source.fetch_stock_data(
            symbol=request.symbol,
            start_date=request.start_date,
            end_date=end_date,
            adjust=request.adjust
        )

        if df is None or df.empty:
            raise HTTPException(status_code=500, detail="Failed to download data")

        # Check for NAV fallback data
        is_nav_fallback = _is_etf_code(request.symbol) and _looks_like_nav_fallback_frame(df)
        if is_nav_fallback and not request.allow_nav_fallback:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Downloaded data for {request.symbol} appears to be NAV-derived fallback "
                    f"(zero volume/amount). Set allow_nav_fallback=true to accept this data, "
                    f"but note it may affect backtesting accuracy."
                ),
            )

        os.makedirs(config.paths.stock_data_path, exist_ok=True)
        file_path = os.path.join(config.paths.stock_data_path, f"{request.symbol}.csv")
        df.to_csv(file_path, index=False, encoding='utf-8-sig')

        response = {
            "status": "success",
            "message": f"Data for {request.symbol} downloaded successfully",
            "path": file_path
        }

        # Add warning if NAV fallback data was accepted
        if is_nav_fallback and request.allow_nav_fallback:
            response["warning"] = "NAV-derived data with volume=0 accepted. May affect backtesting accuracy."

        return response
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stocks/process")
async def process_stock_data(request: DataProcessRequest):
    """Split stock data into train/test sets with technical indicators."""
    import pandas as pd
    
    config = SystemConfig()
    preprocessor = DataPreprocessor(train_ratio=request.train_ratio)
    
    try:
        # Load raw data
        source_file = os.path.join(config.paths.stock_data_path, f"{request.code}.csv")
        if not os.path.exists(source_file):
            raise HTTPException(status_code=404, detail=f"Source file not found: {source_file}")
        
        df = pd.read_csv(source_file, encoding='utf-8-sig')

        # Add technical indicators
        # Default: MACD, Bollinger Bands, RSI-30, CCI-30, DX-30, SMA-30, SMA-60
        print(f"[Process] Adding technical indicators to {request.code}...")
        df = preprocessor.add_technical_indicators(df, [
            'macd',         # MACD + Signal + Histogram
            'boll',         # Bollinger Bands (Upper/Lower/Middle)
            'rsi_30',       # 30-day RSI
            'cci_30',       # 30-day CCI
            'dx_30',        # 30-day Directional Index
            'close_30_sma', # 30-day SMA
            'close_60_sma'  # 60-day SMA
        ])
        
        # Drop rows with NaN (typically first 26 rows due to MACD's 26-period EMA)
        initial_rows = len(df)
        df = df.dropna()
        dropped_rows = initial_rows - len(df)
        print(f"[Process] Dropped {dropped_rows} rows with NaN values (technical indicator warmup period)")
        
        # Split into train/test
        train_df, test_df = preprocessor.split_train_test(df, request.train_ratio)
        
        # Save
        os.makedirs(config.paths.train_dataset_path, exist_ok=True)
        os.makedirs(config.paths.test_dataset_path, exist_ok=True)
        
        train_path = os.path.join(config.paths.train_dataset_path, f"{request.code}.csv")
        test_path = os.path.join(config.paths.test_dataset_path, f"{request.code}.csv")
        
        train_df.to_csv(train_path, index=False)
        test_df.to_csv(test_path, index=False)
        
        print(f"[Process] Split {request.code}: {len(train_df)} train, {len(test_df)} test samples")
        print(f"[Process] Features: {list(df.columns)}")
        
        return {
            "status": "success",
            "message": f"Data for {request.code} processed successfully with technical indicators",
            "train_path": train_path,
            "test_path": test_path,
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "features": list(df.columns),
            "dropped_rows": dropped_rows
        }
            
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/stocks/{code}/update")
async def update_stock_data(code: str, adjust: str = Query("qfq", description="Adjustment type: hfq, qfq, or empty")):
    """Update stock data with latest available data from source.

    IMPORTANT: The 'adjust' parameter must match the adjustment type used when
    the data was originally downloaded. Mixing different adjustment types will
    result in inconsistent price data.
    """
    import pandas as pd
    from datetime import datetime, timedelta

    source = _data_sources[_current_source]
    config = SystemConfig()
    is_etf = _is_etf_code(code)

    try:
        # Load existing data
        existing_path = os.path.join(config.paths.stock_data_path, f"{code}.csv")
        if not os.path.exists(existing_path):
            raise HTTPException(status_code=404, detail=f"Data file not found for {code}")

        existing_df = pd.read_csv(existing_path, encoding='utf-8-sig')

        # Column normalization helpers (ETF data may differ from stock format)
        column_map_cn_to_en = {
            '日期': 'date',
            '股票代码': 'code',
            '开盘': 'open',
            '收盘': 'close',
            '最高': 'high',
            '最低': 'low',
            '成交量': 'volume',
            '成交额': 'amount',
            '振幅': 'amplitude',
            '涨跌幅': 'pct_change',
            '涨跌额': 'change',
            '换手率': 'turnover'
        }
        column_map_en_to_cn = {v: k for k, v in column_map_cn_to_en.items()}

        def _detect_style(columns) -> str:
            cn_hits = sum(1 for c in ['日期', '开盘', '收盘'] if c in columns)
            en_hits = sum(1 for c in ['date', 'open', 'close'] if c in columns)
            if cn_hits == 0 and en_hits == 0:
                return "unknown"
            return "cn" if cn_hits >= en_hits else "en"

        def _normalize_to_style(df: pd.DataFrame, style: str) -> pd.DataFrame:
            if style == "cn":
                return df.rename(columns=column_map_en_to_cn)
            if style == "en":
                return df.rename(columns=column_map_cn_to_en)
            return df

        # Find last date in existing data
        date_col = None
        for col in ['日期', 'date', 'Date']:
            if col in existing_df.columns:
                date_col = col
                break

        if not date_col:
            raise HTTPException(status_code=400, detail="Cannot find date column in existing data")

        # Normalize date column to avoid mixed formats like "YYYY-MM-DD 00:00:00"
        existing_dates = pd.to_datetime(existing_df[date_col], format='mixed', errors='coerce')
        if existing_dates.isna().all():
            raise HTTPException(status_code=400, detail=f"Invalid dates in existing data for {code}")
        existing_df[date_col] = existing_dates.dt.strftime("%Y-%m-%d")

        # Get last date and start from next day
        last_date = existing_dates.max()
        start_date = (last_date + timedelta(days=1)).strftime("%Y%m%d")
        end_date = datetime.now().strftime("%Y%m%d")

        print(f"[UPDATE] Fetching new data for {code} from {start_date} to {end_date} (adjust={adjust})")

        # Check if data is already up-to-date (start_date > end_date means no new trading days)
        if start_date > end_date:
            return {
                "status": "success",
                "message": f"Data for {code} is already up-to-date (last date: {last_date.strftime('%Y-%m-%d')})",
                "new_rows": 0,
                "last_date": last_date.strftime("%Y-%m-%d")
            }

        # Fetch new data with the specified adjustment type
        new_df = source.fetch_stock_data(
            symbol=code,
            start_date=start_date,
            end_date=end_date,
            adjust=adjust  # Use the specified adjustment type
        )
        
        if new_df.empty:
            return {
                "status": "success",
                "message": f"No new data available for {code} (market may be closed)",
                "new_rows": 0
            }

        # Normalize new data to match existing column style
        existing_style = _detect_style(existing_df.columns)
        new_df = _normalize_to_style(new_df, existing_style)

        # Ensure date column matches existing
        if date_col and date_col not in new_df.columns:
            for alt in ['日期', 'date', 'Date']:
                if alt in new_df.columns:
                    new_df = new_df.rename(columns={alt: date_col})
                    break
        if date_col in new_df.columns:
            new_dates = pd.to_datetime(new_df[date_col], format='mixed', errors='coerce')
            if new_dates.isna().all():
                raise HTTPException(status_code=400, detail=f"Invalid dates in new data for {code}")
            new_df = new_df.loc[~new_dates.isna()].copy()
            new_df[date_col] = new_dates.loc[~new_dates.isna()].dt.strftime("%Y-%m-%d")

        if is_etf and _looks_like_nav_fallback_frame(new_df):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Update for {code} was blocked: detected NAV-derived fallback rows "
                    f"(zero volume/amount/turnover)."
                ),
            )

        # Align columns to avoid ETF/stock schema mismatch on update
        existing_cols = existing_df.columns.tolist()
        if is_etf:
            critical_volume_cols = [c for c in existing_cols if c in ['成交量', '成交额', 'volume', 'amount']]
            missing_critical = [c for c in critical_volume_cols if c not in new_df.columns]
            if missing_critical:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"Update for {code} was blocked: ETF payload missing critical market fields "
                        f"{missing_critical}. Strict mode refuses zero-fill."
                    ),
                )

        for col in existing_cols:
            if col not in new_df.columns:
                if col in ['股票代码', 'code']:
                    new_df[col] = code
                elif col in ['成交量', '成交额', '换手率', 'volume', 'amount', 'turnover']:
                    new_df[col] = 0
                else:
                    new_df[col] = pd.NA

        extra_cols = [c for c in new_df.columns if c not in existing_cols]
        if extra_cols:
            new_df = new_df.drop(columns=extra_cols)
        new_df = new_df[existing_cols]
        
        # Merge data
        combined_df = pd.concat([existing_df, new_df], ignore_index=True)
        
        # Ensure date column is string for consistent comparison
        combined_df[date_col] = combined_df[date_col].astype(str)
        
        # Remove duplicates based on date
        combined_df = combined_df.drop_duplicates(subset=[date_col], keep='last')
        combined_df = combined_df.sort_values(by=date_col).reset_index(drop=True)
        
        # Save combined data
        combined_df.to_csv(existing_path, index=False)
        
        new_rows = len(combined_df) - len(existing_df)
        
        return {
            "status": "success",
            "message": f"Updated {code} with {new_rows} new rows",
            "new_rows": new_rows,
            "total_rows": len(combined_df)
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stocks/{code}")
async def get_stock_data(
    code: str,
    dataset: str = Query("raw", description="Dataset type: raw, train, test"),
    limit: int = Query(1000, description="Maximum rows to return")
):
    """Get stock data from local storage."""
    config = SystemConfig()
    
    if dataset == "raw":
        path = os.path.join(config.paths.stock_data_path, f"{code}.csv")
    elif dataset == "train":
        path = os.path.join(config.paths.train_dataset_path, f"{code}.csv")
    elif dataset == "test":
        path = os.path.join(config.paths.test_dataset_path, f"{code}.csv")
    else:
        raise HTTPException(status_code=400, detail=f"Invalid dataset type: {dataset}")
    
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail=f"Data file not found: {path}")
    
    try:
        import pandas as pd
        df = pd.read_csv(path, encoding='utf-8-sig')

        return {
            "code": code,
            "dataset": dataset,
            "total_rows": len(df),
            "columns": df.columns.tolist(),
            "data": df.head(limit).to_dict(orient="records")
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/stocks/{code}/preview")
async def preview_stock_chart(code: str, dataset: str = "raw"):
    """Get chart data for stock preview."""
    config = SystemConfig()
    
    if dataset == "raw":
        path = os.path.join(config.paths.stock_data_path, f"{code}.csv")
    elif dataset == "train":
        path = os.path.join(config.paths.train_dataset_path, f"{code}.csv")
    else:
        path = os.path.join(config.paths.test_dataset_path, f"{code}.csv")
    
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Data not found")
    
    try:
        import pandas as pd
        from analysis.visualizer import ChartGenerator

        df = pd.read_csv(path, encoding='utf-8-sig')
        generator = ChartGenerator()
        
        chart_data = generator.generate_candlestick_chart_data(df)
        return chart_data

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/indicators")
async def get_training_indicators():
    """获取 RL 训练时使用的技术指标列表."""
    # 指标描述映射
    indicator_descriptions = {
        'macd': 'MACD (趋势指标，含信号线和柱状图)',
        'boll': '布林带 (上轨/中轨/下轨)',
        'rsi_14': 'RSI-14 (14日相对强弱指数)',
        'rsi_30': 'RSI-30 (30日相对强弱指数)',
        'kdj': 'KDJ随机指标 (K/D/J三线)',
        'wr': 'Williams %R (威廉指标)',
        'cci_30': 'CCI-30 (30日顺势指标)',
        'dx_30': 'DX-30 (30日方向运动指数)',
        'atr': 'ATR (平均真实波幅)',
        'ma5': 'MA5 (5日均线)',
        'ma10': 'MA10 (10日均线)',
        'ma20': 'MA20 (20日均线)',
        'close_30_sma': 'SMA-30 (30日简单移动平均)',
        'close_60_sma': 'SMA-60 (60日简单移动平均)',
        'close_120_sma': 'SMA-120 (120日简单移动平均)',
        'obv': 'OBV (能量潮指标)',
    }

    indicators = []
    for ind in TRAINING_INDICATORS:
        indicators.append({
            'name': ind,
            'description': indicator_descriptions.get(ind, ind)
        })

    return {
        'count': len(indicators),
        'indicators': indicators
    }
