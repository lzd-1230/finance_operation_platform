"""
基本面数据提供者模块

支持静态/动态基本面数据分离缓存：
- 静态基本面：季度更新（ROE、毛利率、营收增长等）
- 动态基本面：每日更新（PE、PB、市值等）

基于段永平价值投资理念设计，强调：
- 数据时效性透明
- 护城河指标（毛利率、ROE）
- 安全边际评估（PE分位、PB分位）
"""

import os
import json
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from dataclasses import dataclass, field, asdict
from typing import Dict, Optional, Any, List, Tuple
from pathlib import Path
from abc import ABC, abstractmethod
import logging

logger = logging.getLogger(__name__)


# ==================== 数据结构定义 ====================

@dataclass
class StaticFundamentalData:
    """静态基本面数据（季度更新）"""
    # ROE相关
    roe: Optional[Dict[str, Any]] = None  # {'value': float, 'period': str, 'publish_date': str}
    roe_avg_5y: Optional[float] = None

    # 盈利能力
    gross_margin: Optional[Dict[str, Any]] = None  # {'value': float, 'period': str}
    net_margin: Optional[Dict[str, Any]] = None    # {'value': float, 'period': str}

    # 成长性
    revenue_growth: Optional[Dict[str, Any]] = None  # {'value': float, 'period': str, 'yoy': bool}
    profit_growth: Optional[Dict[str, Any]] = None    # {'value': float, 'period': str, 'yoy': bool}

    # 财务健康
    debt_ratio: Optional[Dict[str, Any]] = None      # {'value': float, 'period': str}
    current_ratio: Optional[float] = None             # 流动比率
    interest_coverage: Optional[float] = None         # 利息保障倍数

    # 分红信息
    dividend_history: List[Dict] = field(default_factory=list)  # [{'year': int, 'dps': float, 'payout_ratio': float}]

    # 行业对比
    industry: Optional[Dict[str, Any]] = None  # {'name': str, 'pe': float, 'pb': float}

    # 元数据
    report_date: Optional[str] = None  # 最新报告期
    publish_date: Optional[str] = None  # 发布日
    data_source: str = "akshare"


@dataclass
class DynamicFundamentalData:
    """动态基本面数据（每日更新）"""
    # 估值指标
    pe_ttm: Optional[Dict[str, Any]] = None    # {'value': float, 'update_time': str}
    pe_ttm_percentile: Optional[Dict[str, Any]] = None  # {'value': float, 'period': str}
    pb: Optional[Dict[str, Any]] = None        # {'value': float, 'update_time': str}
    ps: Optional[Dict[str, Any]] = None        # {'value': float, 'update_time': str}

    # 股息率
    dividend_yield: Optional[Dict[str, Any]] = None  # {'value': float, 'update_time': str}

    # 市值
    total_mv: Optional[Dict[str, Any]] = None  # {'value': float, 'unit': str, 'update_time': str}

    # 交易数据
    daily_data: Optional[Dict[str, Any]] = None  # {'close': float, 'volume': float, 'date': str}

    # 元数据
    update_time: Optional[str] = None


@dataclass
class FundamentalSummary:
    """完整基本面汇总（用于LLM提示词）"""
    stock_code: str
    stock_name: Optional[str] = None

    # 静态数据
    static: Optional[StaticFundamentalData] = None

    # 动态数据
    dynamic: Optional[DynamicFundamentalData] = None

    # 数据时效性提示
    data_age_info: Dict[str, str] = field(default_factory=dict)

    def get_quality_summary(self) -> str:
        """生成企业质量摘要"""
        if not self.static:
            return "基本面数据不可用"

        lines = ["=== 企业质量锚点 ===", ""]

        # 护城河评估
        lines.append("【护城河评估】")
        if self.static.gross_margin:
            margin = self.static.gross_margin.get('value', 0) * 100
            if margin > 60:
                lines.append(f"  毛利率 > 60%: ✓ ({margin:.1f}%) - 强定价权")
            elif margin > 40:
                lines.append(f"  毛利率 > 40%: ✓ ({margin:.1f}%) - 有一定竞争优势")
            else:
                lines.append(f"  毛利率: {margin:.1f}% - 竞争较激烈")

        if self.static.roe:
            roe = self.static.roe.get('value', 0) * 100
            if roe > 20:
                lines.append(f"  ROE > 20%: ✓ ({roe:.1f}%) - 优秀资本效率")
            elif roe > 15:
                lines.append(f"  ROE: {roe:.1f}% - 良好")

        if self.static.dividend_history:
            years = [d['year'] for d in self.static.dividend_history]
            max_year = max(years) if years else 0
            if max_year >= 2020:
                lines.append(f"  连续分红: ✓ ({datetime.now().year - max_year}年)")
            else:
                lines.append(f"  分红历史: {years[-1] if years else 'N/A'}")

        # 评级
        quality_score = self._calc_quality_score()
        if quality_score >= 80:
            lines.append("  综合评级: AAA级护城河")
        elif quality_score >= 60:
            lines.append("  综合评级: AA级护城河")
        elif quality_score >= 40:
            lines.append("  综合评级: A级护城河")
        else:
            lines.append("  综合评级: 护城河待验证")

        # 最新财报
        lines.append("")
        lines.append("【最新财报】")
        if self.static.report_date:
            lines.append(f"  报告期: {self.static.report_date}")
        if self.static.publish_date:
            lines.append(f"  发布日: {self.static.publish_date}")
        if self.static.revenue_growth:
            rev = self.static.revenue_growth.get('value', 0) * 100
            lines.append(f"  营收增长: {rev:+.1f}% YoY")
        if self.static.profit_growth:
            profit = self.static.profit_growth.get('value', 0) * 100
            lines.append(f"  净利润增长: {profit:+.1f}% YoY")
        if self.static.debt_ratio:
            debt = self.static.debt_ratio.get('value', 0) * 100
            lines.append(f"  资产负债率: {debt:.1f}%")

        # 数据时效提示
        lines.append("")
        lines.append("【数据时效提示】")
        lines.append("  财务数据更新频率: 季度（约90天延迟）")
        lines.append("  下次财报预计: 财报季结束后约60-90天")

        return "\n".join(lines)

    def get_valuation_summary(self) -> str:
        """生成估值动态摘要"""
        if not self.dynamic:
            return "估值数据不可用"

        lines = ["=== 估值动态 ===", ""]

        # 当前估值
        lines.append("【当前估值】")
        if self.dynamic.pe_ttm:
            pe = self.dynamic.pe_ttm.get('value', 0)
            lines.append(f"  PE(TTM): {pe:.1f}倍")

        if self.dynamic.pe_ttm_percentile:
            pct = self.dynamic.pe_ttm_percentile.get('value', 0)
            period = self.dynamic.pe_ttm_percentile.get('period', '历史')
            lines.append(f"  PE历史分位: {pct:.0f}% ({period})")

        if self.dynamic.pb:
            pb = self.dynamic.pb.get('value', 0)
            lines.append(f"  PB: {pb:.2f}倍")

        # 相对估值
        if self.static and self.static.industry:
            ind_pe = self.static.industry.get('pe', 0)
            if ind_pe > 0 and self.dynamic.pe_ttm:
                stock_pe = self.dynamic.pe_ttm.get('value', 0)
                premium = ((stock_pe / ind_pe) - 1) * 100
                if premium > 0:
                    lines.append(f"  相对行业: 溢价 {premium:.1f}%")
                else:
                    lines.append(f"  相对行业: 折价 {abs(premium):.1f}%")

        # 股息率
        if self.dynamic.dividend_yield:
            dy = self.dynamic.dividend_yield.get('value', 0)
            lines.append(f"  股息率: {dy:.2f}%")

        # 市值
        if self.dynamic.total_mv:
            mv = self.dynamic.total_mv.get('value', 0)
            unit = self.dynamic.total_mv.get('unit', '亿')
            lines.append(f"  总市值: {mv:.0f}{unit}")

        # 安全边际评估
        lines.append("")
        lines.append("【安全边际评估】")

        if self.dynamic.pe_ttm_percentile:
            pct = self.dynamic.pe_ttm_percentile.get('value', 0)
            if pct < 20:
                lines.append("  买入区间: PE处于历史低位，安全边际充足")
                lines.append("  当前状态: 建议关注")
            elif pct < 40:
                lines.append("  买入区间: PE低于历史中位数")
                lines.append("  当前状态: 合理偏便宜")
            elif pct < 60:
                lines.append("  买入区间: PE接近历史中位数")
                lines.append("  当前状态: 合理区间")
            else:
                lines.append("  买入区间: PE高于历史中位数")
                lines.append("  当前状态: 估值偏贵，建议观望")

        return "\n".join(lines)

    def _calc_quality_score(self) -> float:
        """计算质量评分（0-100）"""
        score = 0

        if self.static:
            # ROE评分（30分）
            if self.static.roe:
                roe = self.static.roe.get('value', 0) * 100
                if roe >= 25:
                    score += 30
                elif roe >= 20:
                    score += 25
                elif roe >= 15:
                    score += 20
                elif roe >= 10:
                    score += 10

            # 毛利率评分（30分）
            if self.static.gross_margin:
                margin = self.static.gross_margin.get('value', 0) * 100
                if margin >= 60:
                    score += 30
                elif margin >= 40:
                    score += 20
                elif margin >= 30:
                    score += 10

            # 资产负债率评分（20分）
            if self.static.debt_ratio:
                debt = self.static.debt_ratio.get('value', 0) * 100
                if debt < 30:
                    score += 20
                elif debt < 50:
                    score += 15
                elif debt < 70:
                    score += 5

            # 分红历史评分（20分）
            if self.static.dividend_history:
                years = len(self.static.dividend_history)
                if years >= 5:
                    score += 20
                elif years >= 3:
                    score += 15
                elif years >= 1:
                    score += 5

        return min(score, 100)


# ==================== 数据提供者基类 ====================

class FundamentalDataProviderBase(ABC):
    """基本面数据提供者基类"""

    @abstractmethod
    def get_static_fundamentals(self, stock_code: str) -> Optional[StaticFundamentalData]:
        """获取静态基本面数据"""
        pass

    @abstractmethod
    def get_dynamic_fundamentals(self, stock_code: str) -> Optional[DynamicFundamentalData]:
        """获取动态基本面数据"""
        pass

    @abstractmethod
    def get_fundamental_summary(self, stock_code: str) -> Optional[FundamentalSummary]:
        """获取完整基本面汇总"""
        pass

    @abstractmethod
    def refresh_data(self, stock_code: str) -> bool:
        """刷新数据"""
        pass


# ==================== AKShare基本面数据提供者 ====================

class AKShareFundamentalProvider(FundamentalDataProviderBase):
    """
    基于AKShare的基本面数据提供者

    特性：
    - 支持静态/动态数据分离
    - 自动缓存管理
    - 数据时效性追踪
    - 错误恢复机制
    """

    def __init__(self, cache_dir: str = "database/fundamental_cache"):
        """
        初始化基本面数据提供者

        Args:
            cache_dir: 缓存目录路径
        """
        self.cache_dir = Path(cache_dir)
        self.static_cache_dir = self.cache_dir / "static"
        self.dynamic_cache_dir = self.cache_dir / "dynamic"

        # 创建目录
        self.static_cache_dir.mkdir(parents=True, exist_ok=True)
        self.dynamic_cache_dir.mkdir(parents=True, exist_ok=True)

        # 缓存设置
        self.static_cache_days = 7  # 静态数据7天过期
        self.dynamic_cache_hours = 24  # 动态数据24小时过期

    def _get_cache_path(self, stock_code: str, cache_type: str) -> Path:
        """获取缓存文件路径"""
        if cache_type == "static":
            return self.static_cache_dir / f"{stock_code}.json"
        else:
            return self.dynamic_cache_dir / f"{stock_code}.json"

    def _is_cache_valid(self, cache_path: Path, cache_type: str) -> bool:
        """检查缓存是否有效"""
        if not cache_path.exists():
            return False

        try:
            mtime = datetime.fromtimestamp(cache_path.stat().st_mtime)
            now = datetime.now()

            if cache_type == "static":
                max_age = timedelta(days=self.static_cache_days)
            else:
                max_age = timedelta(hours=self.dynamic_cache_hours)

            return (now - mtime) < max_age
        except Exception:
            return False

    def _load_cache(self, cache_path: Path) -> Optional[Dict]:
        """加载缓存数据"""
        if not cache_path.exists():
            return None

        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"加载缓存失败: {cache_path}, error: {e}")
            return None

    def _save_cache(self, cache_path: Path, data: Dict) -> bool:
        """保存缓存数据"""
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2, default=str)
            return True
        except Exception as e:
            logger.warning(f"保存缓存失败: {cache_path}, error: {e}")
            return False

    def _fetch_from_akshare(self, stock_code: str) -> Optional[Dict]:
        """从AKShare获取基本面数据"""
        try:
            import akshare as ak

            data = {}

            # 1. 获取股票信息
            try:
                stock_info = ak.stock_info_a_code_name_mapping()
                if stock_code in stock_info.index:
                    data['name'] = stock_info.loc[stock_code, 'name']
            except Exception as e:
                logger.warning(f"获取股票名称失败: {e}")

            # 2. 获取PE、PB数据
            try:
                df_pe = ak.stock_zh_a_hist(
                    symbol=stock_code,
                    period="daily",
                    start_date="20200101",
                    end_date=datetime.now().strftime("%Y%m%d"),
                    adjust="qfq"
                )
                if not df_pe.empty:
                    latest = df_pe.iloc[-1]
                    data['close'] = float(latest['收盘'])
                    data['pe'] = float(latest.get('市盈率', 0))
                    data['pb'] = float(latest.get('市净率', 0))
            except Exception as e:
                logger.warning(f"获取PE/PB数据失败: {e}")

            # 3. 获取财务数据
            try:
                df_fina = ak.stock_financial_analysis_indicator(symbol=stock_code)
                if not df_fina.empty:
                    latest = df_fina.iloc[0]
                    data['roe'] = float(latest.get('净资产收益率ROE', 0)) / 100
                    data['gross_margin'] = float(latest.get('毛利率', 0)) / 100
                    data['net_margin'] = float(latest.get('净利率', 0)) / 100
                    data['debt_ratio'] = float(latest.get('资产负债率', 0)) / 100
                    data['report_date'] = str(latest.get('报表日期', ''))
            except Exception as e:
                logger.warning(f"获取财务数据失败: {e}")

            # 4. 获取分红数据
            try:
                df_dividend = ak.stock_dividend_cninfo(symbol=stock_code)
                if not df_dividend.empty:
                    data['dividends'] = df_dividend.head(5).to_dict('records')
            except Exception as e:
                logger.warning(f"获取分红数据失败: {e}")

            return data if data else None

        except ImportError:
            logger.error("AKShare未安装")
            return None
        except Exception as e:
            logger.error(f"获取基本面数据失败: {e}")
            return None

    def get_static_fundamentals(self, stock_code: str) -> Optional[StaticFundamentalData]:
        """获取静态基本面数据"""
        cache_path = self._get_cache_path(stock_code, "static")

        # 检查缓存
        if self._is_cache_valid(cache_path, "static"):
            cache_data = self._load_cache(cache_path)
            if cache_data:
                return self._parse_static_data(cache_data)

        # 获取新数据
        raw_data = self._fetch_from_akshare(stock_code)
        if raw_data:
            static_data = self._parse_static_data(raw_data)
            self._save_cache(cache_path, raw_data)
            return static_data

        return None

    def get_dynamic_fundamentals(self, stock_code: str) -> Optional[DynamicFundamentalData]:
        """获取动态基本面数据"""
        cache_path = self._get_cache_path(stock_code, "dynamic")

        # 检查缓存
        if self._is_cache_valid(cache_path, "dynamic"):
            cache_data = self._load_cache(cache_path)
            if cache_data:
                return self._parse_dynamic_data(cache_data)

        # 获取新数据
        raw_data = self._fetch_from_akshare(stock_code)
        if raw_data:
            dynamic_data = self._parse_dynamic_data(raw_data)
            self._save_cache(cache_path, raw_data)
            return dynamic_data

        return None

    def get_fundamental_summary(self, stock_code: str) -> Optional[FundamentalSummary]:
        """获取完整基本面汇总"""
        static_data = self.get_static_fundamentals(stock_code)
        dynamic_data = self.get_dynamic_fundamentals(stock_code)

        if not static_data and not dynamic_data:
            return None

        # 数据时效信息
        data_age_info = {}
        if static_data and static_data.publish_date:
            data_age_info['static'] = f"财报数据: {static_data.publish_date}"
        if dynamic_data and dynamic_data.update_time:
            data_age_info['dynamic'] = f"估值数据: {dynamic_data.update_time}"

        return FundamentalSummary(
            stock_code=stock_code,
            static=static_data,
            dynamic=dynamic_data,
            data_age_info=data_age_info
        )

    def refresh_data(self, stock_code: str) -> bool:
        """强制刷新数据"""
        static_path = self._get_cache_path(stock_code, "static")
        dynamic_path = self._get_cache_path(stock_code, "dynamic")

        # 删除旧缓存
        if static_path.exists():
            static_path.unlink()
        if dynamic_path.exists():
            dynamic_path.unlink()

        # 重新获取
        static = self.get_static_fundamentals(stock_code)
        dynamic = self.get_dynamic_fundamentals(stock_code)

        return static is not None or dynamic is not None

    def _parse_static_data(self, raw_data: Dict) -> StaticFundamentalData:
        """解析静态基本面数据"""
        return StaticFundamentalData(
            roe={'value': raw_data.get('roe'), 'period': raw_data.get('report_date')},
            gross_margin={'value': raw_data.get('gross_margin')},
            net_margin={'value': raw_data.get('net_margin')},
            debt_ratio={'value': raw_data.get('debt_ratio')},
            dividend_history=raw_data.get('dividends', []),
            report_date=raw_data.get('report_date'),
            data_source='akshare'
        )

    def _parse_dynamic_data(self, raw_data: Dict) -> DynamicFundamentalData:
        """解析动态基本面数据"""
        return DynamicFundamentalData(
            pe_ttm={'value': raw_data.get('pe'), 'update_time': datetime.now().strftime("%Y-%m-%d %H:%M")},
            pb={'value': raw_data.get('pb'), 'update_time': datetime.now().strftime("%Y-%m-%d %H:%M")},
            daily_data={
                'close': raw_data.get('close'),
                'date': datetime.now().strftime("%Y-%m-%d")
            },
            update_time=datetime.now().strftime("%Y-%m-%d %H:%M")
        )


# ==================== 模拟数据提供者（用于测试）====================

class MockFundamentalProvider(FundamentalDataProviderBase):
    """模拟基本面数据提供者（用于开发和测试）"""

    def __init__(self):
        self.cache: Dict[str, FundamentalSummary] = {}

    def get_static_fundamentals(self, stock_code: str) -> Optional[StaticFundamentalData]:
        """获取静态基本面数据"""
        summary = self.cache.get(stock_code)
        return summary.static if summary else None

    def get_dynamic_fundamentals(self, stock_code: str) -> Optional[DynamicFundamentalData]:
        """获取动态基本面数据"""
        summary = self.cache.get(stock_code)
        return summary.dynamic if summary else None

    def get_fundamental_summary(self, stock_code: str) -> Optional[FundamentalSummary]:
        """获取完整基本面汇总"""
        if stock_code not in self.cache:
            # 自动创建模拟数据
            self._create_mock_data(stock_code)
        return self.cache.get(stock_code)

    def refresh_data(self, stock_code: str) -> bool:
        """刷新数据"""
        if stock_code in self.cache:
            del self.cache[stock_code]
        return self._create_mock_data(stock_code)

    def _create_mock_data(self, stock_code: str) -> bool:
        """创建模拟数据"""
        try:
            # 模拟不同类型的股票
            if stock_code in ['600519', '000858']:  # 茅台、五粮液
                self.cache[stock_code] = FundamentalSummary(
                    stock_code=stock_code,
                    stock_name="模拟白酒股",
                    static=StaticFundamentalData(
                        roe={'value': 0.335, 'period': '2023Q3', 'publish_date': '2023-11-20'},
                        roe_avg_5y=0.32,
                        gross_margin={'value': 0.915, 'period': '2023Q3'},
                        net_margin={'value': 0.512, 'period': '2023Q3'},
                        revenue_growth={'value': 0.185, 'period': '2023Q3', 'yoy': True},
                        profit_growth={'value': 0.152, 'period': '2023Q3', 'yoy': True},
                        debt_ratio={'value': 0.203, 'period': '2023Q3'},
                        current_ratio=2.5,
                        dividend_history=[
                            {'year': 2023, 'dps': 2.5, 'payout_ratio': 45.0},
                            {'year': 2022, 'dps': 2.2, 'payout_ratio': 43.0},
                            {'year': 2021, 'dps': 2.0, 'payout_ratio': 42.0},
                        ],
                        industry={'name': '白酒', 'pe': 32.1, 'pb': 6.5},
                        report_date='2023Q3',
                        publish_date='2023-11-20'
                    ),
                    dynamic=DynamicFundamentalData(
                        pe_ttm={'value': 28.5, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        pe_ttm_percentile={'value': 45.0, 'period': '5年'},
                        pb={'value': 8.2, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        ps={'value': 12.3, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        dividend_yield={'value': 0.015, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        total_mv={'value': 22000, 'unit': '亿', 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        update_time=datetime.now().strftime("%Y-%m-%d %H:%M")
                    ),
                    data_age_info={
                        'static': '财报数据: 2023-11-20',
                        'dynamic': '估值数据: ' + datetime.now().strftime("%Y-%m-%d 16:00")
                    }
                )
            elif stock_code in ['000001', '600000']:  # 银行股
                self.cache[stock_code] = FundamentalSummary(
                    stock_code=stock_code,
                    stock_name="模拟银行股",
                    static=StaticFundamentalData(
                        roe={'value': 0.12, 'period': '2023Q3', 'publish_date': '2023-11-25'},
                        gross_margin={'value': None, 'period': '2023Q3'},  # 银行股没有毛利率
                        net_margin={'value': 0.32, 'period': '2023Q3'},
                        revenue_growth={'value': 0.05, 'period': '2023Q3', 'yoy': True},
                        profit_growth={'value': 0.08, 'period': '2023Q3', 'yoy': True},
                        debt_ratio={'value': 0.92, 'period': '2023Q3'},  # 银行股杠杆高
                        dividend_history=[
                            {'year': 2023, 'dps': 0.35, 'payout_ratio': 30.0},
                            {'year': 2022, 'dps': 0.32, 'payout_ratio': 28.0},
                        ],
                        report_date='2023Q3',
                        publish_date='2023-11-25'
                    ),
                    dynamic=DynamicFundamentalData(
                        pe_ttm={'value': 5.2, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        pe_ttm_percentile={'value': 25.0, 'period': '5年'},
                        pb={'value': 0.6, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        dividend_yield={'value': 0.055, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        total_mv={'value': 15000, 'unit': '亿', 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        update_time=datetime.now().strftime("%Y-%m-%d %H:%M")
                    ),
                    data_age_info={
                        'static': '财报数据: 2023-11-25',
                        'dynamic': '估值数据: ' + datetime.now().strftime("%Y-%m-%d 16:00")
                    }
                )
            else:  # 默认普通股票
                self.cache[stock_code] = FundamentalSummary(
                    stock_code=stock_code,
                    stock_name="模拟普通股票",
                    static=StaticFundamentalData(
                        roe={'value': 0.15, 'period': '2023Q3', 'publish_date': '2023-11-15'},
                        gross_margin={'value': 0.35, 'period': '2023Q3'},
                        net_margin={'value': 0.12, 'period': '2023Q3'},
                        revenue_growth={'value': 0.10, 'period': '2023Q3', 'yoy': True},
                        profit_growth={'value': 0.08, 'period': '2023Q3', 'yoy': True},
                        debt_ratio={'value': 0.45, 'period': '2023Q3'},
                        dividend_history=[
                            {'year': 2023, 'dps': 0.2, 'payout_ratio': 25.0},
                        ],
                        report_date='2023Q3',
                        publish_date='2023-11-15'
                    ),
                    dynamic=DynamicFundamentalData(
                        pe_ttm={'value': 18.5, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        pe_ttm_percentile={'value': 50.0, 'period': '5年'},
                        pb={'value': 2.5, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        dividend_yield={'value': 0.025, 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        total_mv={'value': 800, 'unit': '亿', 'update_time': datetime.now().strftime("%Y-%m-%d 16:00")},
                        update_time=datetime.now().strftime("%Y-%m-%d %H:%M")
                    ),
                    data_age_info={
                        'static': '财报数据: 2023-11-15',
                        'dynamic': '估值数据: ' + datetime.now().strftime("%Y-%m-%d 16:00")
                    }
                )
            return True
        except Exception:
            return False


# ==================== 工厂函数 ====================

def get_fundamental_provider(provider_type: str = "mock") -> FundamentalDataProviderBase:
    """
    获取基本面数据提供者实例

    Args:
        provider_type: 提供者类型
            - "akshare": 使用AKShare真实数据
            - "mock": 使用模拟数据（开发和测试用）

    Returns:
        FundamentalDataProviderBase实例
    """
    if provider_type.lower() == "akshare":
        return AKShareFundamentalProvider()
    else:
        return MockFundamentalProvider()


# ==================== 单元测试 ====================

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("基本面数据提供者测试")
    print("=" * 60)

    # 测试模拟提供者
    print("\n1. 测试模拟基本面提供者")
    provider = get_fundamental_provider("mock")

    test_stocks = ['600519', '000001', '600000']
    for stock_code in test_stocks:
        print(f"\n--- {stock_code} ---")

        summary = provider.get_fundamental_summary(stock_code)
        if summary:
            print(f"股票代码: {summary.stock_code}")

            if summary.static:
                if summary.static.roe:
                    print(f"ROE: {summary.static.roe.get('value')*100:.1f}%")
                if summary.static.gross_margin:
                    print(f"毛利率: {summary.static.gross_margin.get('value')*100:.1f}%")

            if summary.dynamic:
                if summary.dynamic.pe_ttm:
                    print(f"PE: {summary.dynamic.pe_ttm.get('value'):.1f}")

            print("\n企业质量锚点:")
            print(summary.get_quality_summary())
            print("\n估值动态:")
            print(summary.get_valuation_summary())
        else:
            print(f"获取{stock_code}数据失败")

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)
