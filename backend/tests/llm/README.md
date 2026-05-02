# LLM 测试

测试LLM集成功能的正确性。

## 测试文件

### test_prompt_builder.py

**功能**: 测试PromptBuilder的prompt生成

**测试函数**:
- `test_prompt_builder()` - 测试完整的prompt生成
- `test_raw_sections_only()` - 测试原始数据部分

**验证内容**:
- 账户状态部分存在
- 市场数据部分存在
- prompt可以正确生成

**运行方式**:
```bash
python tests/llm/test_prompt_builder.py
```

---

### test_market_overview.py

**功能**: 测试大盘概览prompt功能

**测试函数**:
- `test_market_overview_section()` - 测试大盘概览部分格式
- `test_relative_strength_calculation()` - 测试相对强弱计算
- `test_index_market_data_class()` - 测试IndexMarketData类

**测试的指数**:
- 上证指数 (000001)
- 创业板指 (399006)
- 沪深300 (000300)

**运行方式**:
```bash
python tests/llm/test_market_overview.py
```

---

### test_llm_backtest.py

**功能**: 测试LLM回测索引越界问题

**测试函数**:
- `test_index_alignment()` - 测试df和raw_df的索引对齐
- `test_proposed_fix()` - 测试修复方案

**问题诊断**:
- `raw_df` 按dataset类型切分后调用 `reset_index(drop=True)`
- `start_idx`/`end_idx` 仍基于原始df的索引范围
- 导致索引越界

**修复建议**:
- 使用 `dataset="raw"` 统一数据加载
- 或让 `raw_df` 和 `df` 使用相同的切分逻辑

**运行方式**:
```bash
python tests/llm/test_llm_backtest.py
```

## 测试覆盖场景

| 场景 | 描述 |
|------|------|
| 无指数数据 | 测试向后兼容性 |
| 单指数数据 | 测试单个大盘指数 |
| 多指数数据 | 测试多个大盘指数 |
| 相对强弱 | 测试强弱评级计算 |
