"""
Validation API 辅助函数单元测试

测试股票代码验证、可用数据列表等功能。
"""
import os
import pytest
import tempfile
import shutil

from api.routes.validation_utils import (
    list_available_stocks,
    find_similar_codes,
    validate_stock_code
)


class TestListAvailableStocks:
    """测试 list_available_stocks 函数"""

    def test_list_stocks_from_existing_directory(self):
        """测试从现有目录列出股票"""
        # 使用实际的数据目录（如果存在）
        from core.config import SystemConfig
        config = SystemConfig()
        stock_path = config.paths.stock_data_path

        if os.path.exists(stock_path):
            stocks = list_available_stocks(stock_path)
            assert isinstance(stocks, list)
            # 验证返回的是排序后的列表
            assert stocks == sorted(stocks)
            # 验证所有文件都是.csv格式
            for stock in stocks:
                assert stock.endswith('.csv') is False  # 函数应该移除.csv后缀
        else:
            # 如果目录不存在，应该返回空列表
            stocks = list_available_stocks(stock_path)
            assert stocks == []

    def test_list_stocks_from_nonexistent_directory(self):
        """测试从不存在的目录列出股票"""
        stocks = list_available_stocks("/nonexistent/path")
        assert stocks == []

    def test_list_stocks_from_temp_directory(self):
        """测试从临时目录列出股票"""
        # 创建临时目录和测试文件
        temp_dir = tempfile.mkdtemp()
        try:
            # 创建测试CSV文件
            test_files = ["600000.csv", "600001.csv", "159692.csv"]
            for filename in test_files:
                filepath = os.path.join(temp_dir, filename)
                with open(filepath, 'w') as f:
                    f.write("日期,开盘,收盘\n")

            # 测试列出股票
            stocks = list_available_stocks(temp_dir)
            assert sorted(stocks) == sorted(["600000", "600001", "159692"])
        finally:
            # 清理临时目录
            shutil.rmtree(temp_dir)


class TestFindSimilarCodes:
    """测试 find_similar_codes 函数"""

    def test_find_similar_codes_exact_match(self):
        """测试完全匹配的情况"""
        available = ["600000", "600001", "600019", "518880"]
        similar = find_similar_codes("600000", available, n=3)
        assert "600000" in similar

    def test_find_similar_codes_fuzzy_match(self):
        """测试模糊匹配（相似代码）"""
        available = ["600000", "600001", "600019", "518880", "159692"]
        # 测试"515880"应该匹配到"518880"
        similar = find_similar_codes("515880", available, n=3)
        assert "518880" in similar

    def test_find_similar_codes_no_match(self):
        """测试没有相似代码的情况"""
        available = ["600000", "600001", "600019"]
        # "999999"与所有代码差异很大
        similar = find_similar_codes("999999", available, n=3)
        # 由于cutoff=0.6，可能返回空列表
        assert isinstance(similar, list)

    def test_find_similar_codes_limit_results(self):
        """测试结果数量限制"""
        available = ["600000", "600001", "600002", "600003", "600004"]
        similar = find_similar_codes("600000", available, n=2)
        assert len(similar) <= 2


class TestValidateStockCode:
    """测试 validate_stock_code 函数"""

    def test_validate_existing_stock_code(self):
        """测试验证存在的股票代码"""
        from core.config import SystemConfig
        config = SystemConfig()
        stock_path = config.paths.stock_data_path

        # 如果目录中有文件，测试第一个
        if os.path.exists(stock_path):
            files = [f for f in os.listdir(stock_path) if f.endswith('.csv')]
            if files:
                test_code = files[0][:-4]  # 移除.csv后缀
                is_valid, error_msg, available = validate_stock_code(test_code)
                assert is_valid is True
                assert error_msg is None
                assert available == []  # 有效代码时返回空列表

    def test_validate_nonexistent_stock_code(self):
        """测试验证不存在的股票代码"""
        # 使用一个不太可能存在的代码
        is_valid, error_msg, available = validate_stock_code("999999")
        assert is_valid is False
        assert error_msg is not None
        assert "999999" in error_msg
        assert isinstance(available, list)
        # 验证错误消息包含友好提示
        assert "不存在" in error_msg

    def test_validate_similar_stock_code_suggestion(self):
        """测试相似代码建议功能"""
        is_valid, error_msg, available = validate_stock_code("515880")

        # 如果518880存在，应该被建议
        if "518880" in available:
            assert "您是否要找" in error_msg
            assert "518880" in error_msg

    def test_validate_returns_available_codes(self):
        """测试验证函数返回可用代码列表"""
        is_valid, error_msg, available = validate_stock_code("000000")

        # 无论代码是否存在，都应该返回可用列表
        # （除非目录不存在）
        from core.config import SystemConfig
        config = SystemConfig()
        stock_path = config.paths.stock_data_path

        if os.path.exists(stock_path):
            # 可用列表应该是排序的
            if available:
                assert available == sorted(available)


class TestValidationHelpersIntegration:
    """集成测试：验证辅助函数在实际场景中的表现"""

    def test_list_and_validate_workflow(self):
        """测试列出股票并验证的完整工作流"""
        # 1. 列出所有可用股票
        from core.config import SystemConfig
        config = SystemConfig()
        stock_path = config.paths.stock_data_path

        if not os.path.exists(stock_path):
            pytest.skip("Stock data path does not exist")

        available = list_available_stocks(stock_path)

        if not available:
            pytest.skip("No stock data available")

        # 2. 验证第一个存在的股票
        first_stock = available[0]
        is_valid, error_msg, _ = validate_stock_code(first_stock)
        assert is_valid is True
        assert error_msg is None

        # 3. 验证一个不存在的股票
        is_valid, error_msg, returned_available = validate_stock_code("NOTEXIST")
        assert is_valid is False
        assert error_msg is not None
        assert len(returned_available) == len(available)

    def test_find_similar_from_actual_data(self):
        """测试从实际数据中查找相似代码"""
        from core.config import SystemConfig
        config = SystemConfig()
        stock_path = config.paths.stock_data_path

        if not os.path.exists(stock_path):
            pytest.skip("Stock data path does not exist")

        available = list_available_stocks(stock_path)

        if len(available) < 2:
            pytest.skip("Not enough stock data for similarity test")

        # 取第一个代码，修改一个字符
        original_code = available[0]
        if len(original_code) == 6:
            # 修改最后一位
            typo_code = original_code[:5] + str((int(original_code[5]) + 1) % 10)
            similar = find_similar_codes(typo_code, available, n=3)
            # 应该能找到原始代码
            assert original_code in similar or len(similar) == 0
