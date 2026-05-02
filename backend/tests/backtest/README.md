# Backtest 测试

测试回测功能的正确性，包括索引转换和数据处理。

## 测试文件

### test_backtest_index.py

**功能**: 测试LLM回测索引越界修复

**测试函数**:
- `read_and_verify_fix()` - 读取并验证修复后的代码
- `test_boundary_check_logic()` - 测试边界检查逻辑
- `test_window_construction()` - 测试窗口构建

**运行方式**:
```bash
python tests/backtest/test_backtest_index.py
```

---

### test_backtest_process.py

**功能**: 测试 `backtest_process.py` 数据一致性修复

**测试函数**:
- `test_date_conversion_with_list()` - 测试日期到索引的转换
- `test_data_length_consistency()` - 测试df和dates长度一致性
- `test_ohlcv_column_access()` - 测试OHLCV列的访问

**运行方式**:
```bash
python tests/backtest/test_backtest_process.py
```

---

### test_date_index.py

**功能**: 测试基于日期的索引功能

**测试类**:

`TestDateToIndexConversion`:
- `test_convert_dates_to_indices_basic()` - 基础日期到索引转换
- `test_convert_dates_to_indices_with_missing_dates()` - 处理缺失日期范围
- `test_convert_dates_to_indices_empty_dates()` - 处理空日期参数

`TestRangeBacktestRequest`:
- `test_date_based_request()` - 测试日期参数请求创建
- `test_index_based_request()` - 测试索引参数请求创建

**运行方式**:
```bash
python tests/backtest/test_date_index.py
```

## 修复的历史问题

1. **索引越界**: `max(0, i - seq_length)` 边界检查
2. **数据集使用**: `dataset="raw"` 统一数据加载
3. **日期格式**: 标准化日期字符串格式
