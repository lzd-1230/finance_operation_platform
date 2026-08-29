"""
AKShare data source implementation.
Provides access to Chinese A-share market data via AKShare library.
"""

import os
import time
import re
import json
import requests
from typing import List, Optional, Dict
from datetime import datetime, timedelta
from requests.exceptions import ConnectionError, Timeout
import pandas as pd

try:
    import akshare as ak
    AKSHARE_AVAILABLE = True
except ImportError:
    AKSHARE_AVAILABLE = False
    ak = None

from .base import DataSourceBase


class AKShareDataSource(DataSourceBase):
    """AKShare-based data source for Chinese A-share market."""

    # 可用性缓存（类级别，所有实例共享）
    _availability_cache: bool = None
    _availability_cache_time: float = None
    _availability_cache_ttl: int = 300  # 5分钟过期

    # Column name mapping from Chinese to English (keep both for compatibility)
    COLUMN_MAPPING = {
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

    # Standard column order for all output DataFrames
    STANDARD_COLUMNS = ['日期', '股票代码', '开盘', '收盘', '最高', '最低', '成交量', '成交额', '振幅', '涨跌幅', '涨跌额', '换手率']

    def get_source_name(self) -> str:
        return "AKShare (中国A股)"
    
    def get_source_id(self) -> str:
        return "akshare"
    
    def _is_etf_code(self, symbol: str) -> bool:
        """Check if the symbol is an ETF code."""
        # ETF codes: 5xxxxx (上证), 1xxxxx (深证), 159xxx (深证)
        if len(symbol) == 6:
            return symbol.startswith(('51', '52', '15', '16', '11', '56'))
        return False

    def _standardize_columns(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """统一DataFrame列顺序，确保包含股票代码列"""
        if df is None or df.empty:
            return df
        df = df.copy()
        if '股票代码' not in df.columns:
            df['股票代码'] = symbol
        existing = [c for c in self.STANDARD_COLUMNS if c in df.columns]
        extra = [c for c in df.columns if c not in self.STANDARD_COLUMNS]
        return df[existing + extra]

    def _fetch_sina_etf(self, symbol: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        从新浪财经获取ETF K线数据，包含真实OHLC和成交量。

        接口: https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData

        Args:
            symbol: ETF代码 (e.g., '510300')
            start_date: Start date YYYYMMDD
            end_date: End date YYYYMMDD

        Returns:
            DataFrame with standard columns, or None if failed
        """
        # 根据ETF代码判断交易所前缀
        if symbol.startswith(('51', '52', '56')):
            prefix = 'sh'
        else:
            prefix = 'sz'

        url = 'https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData'
        params = {
            'symbol': f'{prefix}{symbol}',
            'scale': '240',
            'ma': 'no',
            'datalen': '1500',
        }
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Referer': 'https://finance.sina.com.cn/',
        }

        try:
            resp = requests.get(url, params=params, headers=headers, timeout=30)
            if resp.status_code != 200:
                print(f"[SINA-ETF] HTTP {resp.status_code} for {symbol}")
                return None

            data = resp.json()
            if not data or not isinstance(data, list) or len(data) == 0:
                print(f"[SINA-ETF] No data returned for {symbol}")
                return None

            records = []
            for item in data:
                open_val = float(item.get('open', 0))
                close_val = float(item.get('close', 0))
                high_val = float(item.get('high', 0))
                low_val = float(item.get('low', 0))
                volume_val = float(item.get('volume', 0))

                pct_change = (close_val - open_val) / open_val * 100 if open_val != 0 else 0
                change = close_val - open_val

                records.append({
                    '日期': item.get('day', ''),
                    '开盘': round(open_val, 4),
                    '收盘': round(close_val, 4),
                    '最高': round(high_val, 4),
                    '最低': round(low_val, 4),
                    '成交量': round(volume_val, 0),
                    '成交额': round(volume_val * close_val, 2),
                    '振幅': round(abs(pct_change), 4),
                    '涨跌幅': round(pct_change, 4),
                    '涨跌额': round(change, 4),
                    '换手率': 0,
                })

            df = pd.DataFrame(records)
            df['日期'] = pd.to_datetime(df['日期']).dt.strftime('%Y-%m-%d')
            df = df.sort_values('日期')

            start_str = datetime.strptime(start_date, '%Y%m%d').strftime('%Y-%m-%d')
            end_str = datetime.strptime(end_date, '%Y%m%d').strftime('%Y-%m-%d')
            df = df[(df['日期'] >= start_str) & (df['日期'] <= end_str)]
            df = df.reset_index(drop=True)

            print(f"[SINA-ETF] Got {len(df)} rows for {symbol}")
            return df

        except Exception as e:
            print(f"[SINA-ETF] Error fetching {symbol}: {e}")
            return None

    def fetch_etf_nav_direct(self, symbol: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """
        直接从 Eastmoney 获取 ETF 净值数据，绕过 akshare 问题接口。

        接口: http://fund.eastmoney.com/pingzhongdata/{symbol}.js
        返回: DataFrame with complete OHLC data for charting

        Args:
            symbol: ETF code (e.g., '518880')
            start_date: Start date YYYYMMDD
            end_date: End date YYYYMMDD

        Returns:
            DataFrame with OHLC columns (date, code, open, close, high, low, volume, etc.)
            or None if failed
        """
        url = f'http://fund.eastmoney.com/pingzhongdata/{symbol}.js'
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json, text/plain, */*',
            'Accept-Language': 'zh-CN,zh;q=0.9',
            'Referer': 'https://fund.eastmoney.com/',
        }

        try:
            resp = requests.get(url, headers=headers, timeout=30)
            if resp.status_code != 200:
                print(f"[ETF-DIRECT] HTTP {resp.status_code} for {symbol}")
                return None

            # 解析 Data_ACWorthTrend = [[时间戳, 净值], ...]
            match = re.search(r'var Data_ACWorthTrend = (\[\[.*?\]\])', resp.text, re.DOTALL)
            if not match:
                print(f"[ETF-DIRECT] No nav data found for {symbol}")
                return None

            data = json.loads(match.group(1))
            if not data or len(data) < 2:
                print(f"[ETF-DIRECT] Insufficient data for {symbol}")
                return None

            # 生成完整的 OHLC 数据
            records = []
            for i, (ts, nav) in enumerate(data):
                # Eastmoney timestamps are UTC-based; convert to China date to avoid off-by-one in non-CN timezones.
                dt = datetime.utcfromtimestamp(ts / 1000) + timedelta(hours=8)
                close_val = nav
                open_val = data[i-1][1] if i > 0 else nav  # 开盘价是前一天收盘价

                # 计算涨跌幅
                if open_val != 0:
                    pct_change = (close_val - open_val) / open_val * 100
                    change = close_val - open_val
                else:
                    pct_change = 0
                    change = 0

                records.append({
                    '日期': dt.strftime('%Y-%m-%d'),
                    '开盘': round(open_val, 4),
                    '收盘': round(close_val, 4),
                    '最高': round(max(open_val, close_val), 4),
                    '最低': round(min(open_val, close_val), 4),
                    '成交量': 0,
                    '成交额': 0,
                    '振幅': round(abs(pct_change), 4),
                    '涨跌幅': round(pct_change, 4),
                    '涨跌额': round(change, 4),
                    '换手率': 0
                })

            df = pd.DataFrame(records)
            # 转换为datetime后再转回统一的字符串格式 YYYY-MM-DD
            # 避免 datetime64 在后续 astype(str) 时变成 "2026-02-03 00:00:00" 格式
            df['日期'] = pd.to_datetime(df['日期']).dt.strftime('%Y-%m-%d')
            df = df.sort_values('日期')

            # Filter by date range - 使用字符串比较，与 df['日期'] 类型一致
            start_str = datetime.strptime(start_date, '%Y%m%d').strftime('%Y-%m-%d')
            end_str = datetime.strptime(end_date, '%Y%m%d').strftime('%Y-%m-%d')
            df = df[(df['日期'] >= start_str) & (df['日期'] <= end_str)]

            # Reset index so date is a column, not index
            df = df.reset_index(drop=True)

            print(f"[ETF-DIRECT] Got {len(df)} rows for {symbol}")
            return df

        except Exception as e:
            print(f"[ETF-DIRECT] Error fetching {symbol}: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _fetch_with_retry(
        self,
        func,
        *args,
        max_retries: int = 3,
        retry_delay: float = 2.0,
        **kwargs
    ):
        """
        Execute a function with retry on connection errors.

        Args:
            func: Function to execute
            *args: Positional arguments for func
            max_retries: Maximum number of retry attempts
            retry_delay: Base delay between retries (seconds)
            **kwargs: Keyword arguments for func

        Returns:
            Result from func

        Raises:
            ConnectionError: If all retries fail
            Timeout: If timeout occurs after retries
            Original exception: For non-connection errors
        """
        last_error = None

        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except (ConnectionError, Timeout) as e:
                last_error = e
                print(f"[RETRY] Attempt {attempt + 1}/{max_retries} failed: {type(e).__name__}: {e}")
                if attempt < max_retries - 1:
                    sleep_time = retry_delay * (2 ** attempt)  # 指数退避: 2s, 4s, 8s
                    print(f"[RETRY] Waiting {sleep_time}s before retry...")
                    time.sleep(sleep_time)
                    continue
            except Exception as e:
                # 其他异常不重试，直接抛出
                raise e

        # 所有重试都失败
        raise ConnectionError(f"Failed after {max_retries} attempts: {type(last_error).__name__}: {last_error}")
    
    def check_data_availability(
        self,
        symbol: str,
        adjust: str = "hfq"
    ) -> dict:
        """
        Check if data is available for a symbol using lightweight API.
        Does NOT download full historical data - uses info APIs instead.
        
        Args:
            symbol: Stock or ETF code
            adjust: Price adjustment type
            
        Returns:
            Dict with availability info: {available, is_etf, start_date, end_date, name, error}
        """
        if not AKSHARE_AVAILABLE:
            return {"available": False, "error": "akshare not installed"}
        
        try:
            is_etf = self._is_etf_code(symbol)
            
            if is_etf:
                # Use lightweight ETF spot API to check if ETF exists
                print(f"[CHECK] Checking ETF {symbol} using fund_etf_spot_em...")
                try:
                    # Get ETF spot data - this returns all ETFs, filter by code
                    df = ak.fund_etf_spot_em()
                    if df is not None and not df.empty:
                        # Find column names
                        code_col = None
                        name_col = None
                        for col in ['代码', 'symbol', 'code']:
                            if col in df.columns:
                                code_col = col
                                break
                        for col in ['名称', 'name']:
                            if col in df.columns:
                                name_col = col
                                break
                        
                        if code_col:
                            match = df[df[code_col].astype(str) == symbol]
                            if not match.empty:
                                name = match[name_col].iloc[0] if name_col else "未知"
                                # For date range, fetch minimal data (just first and last few rows)
                                try:
                                    df_hist = self._fetch_with_retry(
                                        ak.fund_etf_hist_em,
                                        symbol=symbol,
                                        period="daily",
                                        start_date="19900101",
                                        end_date="20991231",
                                        adjust=adjust
                                    )
                                    if df_hist is not None and not df_hist.empty:
                                        date_col = '日期' if '日期' in df_hist.columns else 'date'
                                        dates = pd.to_datetime(df_hist[date_col])
                                        return {
                                            "available": True,
                                            "is_etf": True,
                                            "type": "ETF",
                                            "name": name,
                                            "start_date": dates.min().strftime("%Y-%m-%d"),
                                            "end_date": dates.max().strftime("%Y-%m-%d"),
                                            "rows": len(df_hist)
                                        }
                                except:
                                    pass
                                return {
                                    "available": True,
                                    "is_etf": True,
                                    "type": "ETF",
                                    "name": name,
                                    "start_date": "未知",
                                    "end_date": "未知",
                                    "rows": 0
                                }
                except Exception as e:
                    print(f"[CHECK] ETF spot check failed: {e}")
                
                return {"available": False, "is_etf": True, "error": f"未找到ETF {symbol}"}
            
            else:
                # Use lightweight stock info API
                print(f"[CHECK] Checking stock {symbol} using stock_individual_info_em...")
                try:
                    df = ak.stock_individual_info_em(symbol=symbol)
                    if df is not None and not df.empty:
                        # Parse the info table
                        info = {}
                        if 'item' in df.columns and 'value' in df.columns:
                            for _, row in df.iterrows():
                                info[row['item']] = row['value']
                        
                        name = info.get('股票简称', '未知')
                        listing_date = info.get('上市时间', '未知')
                        
                        # Get date range by fetching minimal historical data
                        try:
                            df_hist = self._fetch_with_retry(
                                ak.stock_zh_a_hist,
                                symbol=symbol,
                                period="daily",
                                start_date="19900101",
                                end_date="20991231",
                                adjust=adjust
                            )
                            if df_hist is not None and not df_hist.empty:
                                date_col = '日期' if '日期' in df_hist.columns else 'date'
                                dates = pd.to_datetime(df_hist[date_col])
                                return {
                                    "available": True,
                                    "is_etf": False,
                                    "type": "股票",
                                    "name": name,
                                    "start_date": dates.min().strftime("%Y-%m-%d"),
                                    "end_date": dates.max().strftime("%Y-%m-%d"),
                                    "rows": len(df_hist),
                                    "listing_date": listing_date
                                }
                        except:
                            pass
                        
                        return {
                            "available": True,
                            "is_etf": False,
                            "type": "股票",
                            "name": name,
                            "start_date": listing_date,
                            "end_date": "今天",
                            "rows": 0,
                            "listing_date": listing_date
                        }
                except Exception as e:
                    print(f"[CHECK] Stock info check failed: {e}")
                
                return {"available": False, "is_etf": False, "error": f"未找到股票 {symbol}"}
                
        except Exception as e:
            print(f"[CHECK] Error checking {symbol}: {e}")
            return {"available": False, "error": str(e)}
    
    def fetch_stock_data(
        self,
        symbol: str,
        start_date: str,
        end_date: str,
        period: str = "daily",
        adjust: str = "hfq"
    ) -> pd.DataFrame:
        """
        Fetch stock or ETF data using AKShare.
        
        Args:
            symbol: 6-digit stock/ETF code (e.g., '600019' or '510300')
            start_date: Start date YYYYMMDD
            end_date: End date YYYYMMDD
            period: 'daily', 'weekly', 'monthly'
            adjust: 'qfq' (forward), 'hfq' (backward), '' (none)
        
        Returns:
            DataFrame with data
        """
        if not AKSHARE_AVAILABLE:
            print("Error: akshare is not installed. Please install with: pip install akshare")
            return pd.DataFrame()
        
        try:
            is_etf = self._is_etf_code(symbol)
            print(f"Fetching {'ETF' if is_etf else 'stock'} data for {symbol} from {start_date} to {end_date}...")

            if is_etf:
                # 优先使用 akshare fund_etf_hist_em 获取真实OHLC和成交量数据
                try:
                    df = self._fetch_with_retry(
                        ak.fund_etf_hist_em,
                        symbol=symbol,
                        period=period,
                        start_date=start_date,
                        end_date=end_date,
                        adjust=adjust
                    )
                    if df is not None and not df.empty:
                        print(f"[ETF] akshare fund_etf_hist_em 成功获取 {len(df)} 条数据（含真实OHLC）")
                except Exception as e:
                    print(f"[ETF] akshare接口失败: {e}")
                    df = None

                # 第二fallback: 新浪ETF接口（含真实OHLC和成交量）
                if df is None or df.empty:
                    print(f"[ETF] 回退到新浪ETF接口...")
                    try:
                        df = self._fetch_sina_etf(symbol, start_date, end_date)
                        if df is not None and not df.empty:
                            print(f"[ETF] 新浪接口获取 {len(df)} 条数据（含真实成交量）")
                    except Exception as e:
                        print(f"[ETF] 新浪接口失败: {e}")
                        df = None

                # 最终fallback: 东方财富净值接口（无真实成交量）
                if df is None or df.empty:
                    print(f"[ETF] 回退到东方财富净值接口...")
                    try:
                        df = self.fetch_etf_nav_direct(symbol, start_date, end_date)
                        if df is not None and not df.empty:
                            print(f"[ETF] 净值接口获取 {len(df)} 条数据（注意：无真实成交量）")
                    except Exception as e:
                        print(f"[ETF] 净值接口也失败: {e}")
                        df = None
            else:
                # Use stock API with retry
                df = self._fetch_with_retry(
                    ak.stock_zh_a_hist,
                    symbol=symbol,
                    period=period,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust
                )

            if df is not None and not df.empty:
                df = self._standardize_columns(df, symbol)
                print(f"Successfully fetched {len(df)} rows")
                print(f"Columns: {df.columns.tolist()}")
                return df
            else:
                print(f"No data returned for {symbol}")
                return pd.DataFrame()

        except (ConnectionError, Timeout, RuntimeError, Exception) as e:
            error_msg = f"下载失败: {type(e).__name__}: {e}"
            print(f"[ERROR] {error_msg}")

            # Fallback to Sina Finance API
            print(f"[FALLBACK] 尝试使用新浪财经数据源...")
            try:
                from data_sources.sina_source import get_sina_source
                sina = get_sina_source()
                df = sina.fetch_stock_data(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=adjust,
                )
                if df is not None and not df.empty:
                    df = self._standardize_columns(df, symbol)
                    print(f"[FALLBACK] 新浪财经获取成功: {len(df)} 条")
                    return df
                else:
                    print(f"[FALLBACK] 新浪财经也未返回数据")
            except Exception as sina_e:
                print(f"[FALLBACK] 新浪财经也失败: {sina_e}")

            raise RuntimeError(error_msg) from e
    
    def normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Keep original Chinese column names for compatibility."""
        return df.copy()
    
    # Class-level cache for stock list (avoid repeated API calls)
    _stock_cache = None
    _etf_cache = None
    _cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'database')
    
    def _get_cache_path(self, cache_type: str) -> str:
        """Get path for cache file."""
        os.makedirs(self._cache_dir, exist_ok=True)
        return os.path.join(self._cache_dir, f'{cache_type}_cache.json')
    
    def _load_disk_cache(self, cache_type: str, max_age_hours: int = 24, ignore_expiry: bool = False) -> Optional[list]:
        """Load cache from disk if not expired.

        Args:
            cache_type: Type of cache ('stocks' or 'etfs')
            max_age_hours: Maximum age in hours before cache is considered expired
            ignore_expiry: If True, return cached data even if expired (for fallback)
        """
        import json
        from datetime import datetime, timedelta

        cache_path = self._get_cache_path(cache_type)
        if not os.path.exists(cache_path):
            return None

        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Check if cache is expired
            cached_time = datetime.fromisoformat(data.get('cached_at', '2000-01-01'))
            if datetime.now() - cached_time > timedelta(hours=max_age_hours):
                if ignore_expiry:
                    print(f"[CACHE] Using expired {cache_type} cache as fallback ({len(data.get('items', []))} items)")
                    return data.get('items', [])
                print(f"[CACHE] {cache_type} cache expired, will refresh")
                return None

            print(f"[CACHE] Loaded {cache_type} from disk ({len(data.get('items', []))} items)")
            return data.get('items', [])
        except Exception as e:
            print(f"[CACHE] Failed to load {cache_type} cache: {e}")
            return None
    
    def _save_disk_cache(self, cache_type: str, items: list) -> None:
        """Save cache to disk."""
        import json
        from datetime import datetime
        
        cache_path = self._get_cache_path(cache_type)
        try:
            data = {
                'cached_at': datetime.now().isoformat(),
                'items': items
            }
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"[CACHE] Saved {cache_type} to disk ({len(items)} items)")
        except Exception as e:
            print(f"[CACHE] Failed to save {cache_type} cache: {e}")
    
    def list_available_stocks(self, market: Optional[str] = None) -> List[Dict[str, str]]:
        """
        List all available A-share stocks using lightweight API.
        Uses disk cache to persist between server restarts.
        
        Args:
            market: 'sh' (Shanghai), 'sz' (Shenzhen), or None for all
            
        Returns:
            List of dicts with 'code' and 'name' keys
        """
        if not AKSHARE_AVAILABLE:
            return []
        
        try:
            # Priority: memory cache -> disk cache -> API
            if AKShareDataSource._stock_cache is not None:
                stocks = AKShareDataSource._stock_cache
            else:
                # Try disk cache first
                stocks = self._load_disk_cache('stocks')
                if stocks is None:
                    # Fetch from API
                    print("[SEARCH] Loading stock list using stock_info_a_code_name (lightweight)...")
                    df = ak.stock_info_a_code_name()
                    
                    if df is None or df.empty:
                        print("No stock data returned from stock_info_a_code_name")
                        return []
                    
                    print(f"[SEARCH] Loaded {len(df)} stocks from API")
                    
                    # Find column names
                    code_col = 'code' if 'code' in df.columns else '代码'
                    name_col = 'name' if 'name' in df.columns else '名称'
                    
                    stocks = [
                        {'code': str(row[code_col]), 'name': str(row[name_col])}
                        for _, row in df.iterrows()
                    ]
                    
                    # Save to disk cache
                    self._save_disk_cache('stocks', stocks)
                
                # Store in memory cache
                AKShareDataSource._stock_cache = stocks
            
            # Filter by market if specified
            if market:
                if market.lower() == 'sh':
                    stocks = [s for s in stocks if s['code'].startswith(('60', '68'))]
                elif market.lower() == 'sz':
                    stocks = [s for s in stocks if s['code'].startswith(('00', '30'))]
            
            return stocks
            
        except Exception as e:
            print(f"Error listing stocks: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            return []
    
    def list_available_etfs(self) -> List[Dict[str, str]]:
        """List all available ETFs using disk cache."""
        if not AKSHARE_AVAILABLE:
            return []
        
        try:
            # Priority: memory cache -> disk cache -> API
            if AKShareDataSource._etf_cache is not None:
                return AKShareDataSource._etf_cache
            
            # Try disk cache first
            etfs = self._load_disk_cache('etfs')
            if etfs is None:
                print("[SEARCH] Loading ETF list using fund_etf_spot_em...")
                df = ak.fund_etf_spot_em()
                
                if df is None or df.empty:
                    return []
                
                # Find column names
                code_col = None
                name_col = None
                for col in ['代码', 'symbol', 'code']:
                    if col in df.columns:
                        code_col = col
                        break
                for col in ['名称', 'name']:
                    if col in df.columns:
                        name_col = col
                        break
                
                if not code_col or not name_col:
                    return []
                
                etfs = [
                    {'code': str(row[code_col]), 'name': str(row[name_col]), 'type': 'ETF'}
                    for _, row in df.iterrows()
                ]
                
                print(f"[SEARCH] Loaded {len(etfs)} ETFs from API")
                # Save to disk cache
                self._save_disk_cache('etfs', etfs)
            
            # Store in memory cache
            AKShareDataSource._etf_cache = etfs
            return etfs
            
        except Exception as e:
            print(f"Error listing ETFs: {e}")
            # Fallback: try to use expired cache when API fails
            expired_cache = self._load_disk_cache('etfs', ignore_expiry=True)
            if expired_cache:
                print(f"[CACHE] Using expired ETF cache as fallback ({len(expired_cache)} items)")
                AKShareDataSource._etf_cache = expired_cache
                return expired_cache
            return []
    
    def search_stocks(self, keyword: str) -> List[Dict[str, str]]:
        """
        Search stocks and ETFs by code or name.
        Uses cached data for fast search.
        
        Args:
            keyword: Search keyword
            
        Returns:
            List of matching stocks/ETFs
        """
        try:
            keyword = keyword.lower().strip()
            if not keyword:
                return []
            
            matches = []
            
            # Search stocks
            all_stocks = self.list_available_stocks()
            for stock in all_stocks:
                if keyword in stock['code'].lower() or keyword in stock['name'].lower():
                    stock['type'] = '股票'
                    matches.append(stock)
            
            # Search ETFs
            all_etfs = self.list_available_etfs()
            for etf in all_etfs:
                if keyword in etf['code'].lower() or keyword in etf['name'].lower():
                    etf['type'] = 'ETF'
                    matches.append(etf)
            
            # Sort by relevance (exact code match first)
            matches.sort(key=lambda x: (
                0 if x['code'].lower() == keyword else 
                1 if x['code'].lower().startswith(keyword) else 
                2
            ))
            
            return matches[:50]  # Limit results
            
        except Exception as e:
            print(f"Error searching stocks: {e}")
            return []
    
    def save_stock_data(
        self,
        symbol: str,
        save_path: str,
        start_date: str = "20000101",
        end_date: Optional[str] = None,
        adjust: str = "hfq"
    ) -> bool:
        """
        Fetch and save stock data to CSV.
        
        Args:
            symbol: Stock code
            save_path: Directory to save the CSV file
            start_date: Start date
            end_date: End date (defaults to today)
            adjust: Price adjustment type
            
        Returns:
            True if successful, False otherwise
        """
        if not end_date:  # Handle both None and empty string
            end_date = datetime.now().strftime("%Y%m%d")
        
        df = self.fetch_stock_data(symbol, start_date, end_date, adjust=adjust)
        
        if df.empty:
            print(f"Failed to fetch data for {symbol}")
            return False
        
        os.makedirs(save_path, exist_ok=True)
        file_path = os.path.join(save_path, f"{symbol}.csv")
        df.to_csv(file_path, index=False, encoding='utf-8-sig')
        print(f"Data saved to {file_path} ({len(df)} rows)")
        return True
    
    def is_available(self) -> bool:
        """Check if AKShare is accessible (with caching)."""
        import time

        if not AKSHARE_AVAILABLE:
            return False

        # 检查缓存是否有效
        now = time.time()
        if (AKShareDataSource._availability_cache is not None and
            AKShareDataSource._availability_cache_time is not None and
            now - AKShareDataSource._availability_cache_time < AKShareDataSource._availability_cache_ttl):
            return AKShareDataSource._availability_cache

        # 缓存过期或不存在，发起网络请求
        try:
            df = ak.stock_info_a_code_name()
            result = df is not None and not df.empty
        except Exception as e:
            print(f"AKShare availability check failed: {e}")
            result = False

        # 更新缓存
        AKShareDataSource._availability_cache = result
        AKShareDataSource._availability_cache_time = now
        return result


if __name__ == "__main__":
    # Test the data source
    source = AKShareDataSource()
    print(f"Source: {source.get_source_name()}")
    print(f"Available: {source.is_available()}")
    
    # Test fetching data
    print("\n--- Testing fetch_stock_data ---")
    df = source.fetch_stock_data("600019", "20240101", "20240630")
    print(f"Fetched {len(df)} rows for 600019")
    if not df.empty:
        print(df.head())
        print(f"\nColumns: {df.columns.tolist()}")
    
    # Test search
    print("\n--- Testing search_stocks ---")
    results = source.search_stocks("宝钢")
    print(f"Search results for '宝钢': {results[:5]}")
