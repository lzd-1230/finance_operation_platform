# Data Sources 测试

测试数据获取和处理的正确性。

## 测试文件

### test_akshare_index.py

**功能**: 测试AKShare获取主要中国指数数据

**测试函数**:
- `test_akshare_index_data()` - 测试获取上证指数、创业板指、沪深300数据
- `test_akshare_index_indicators()` - 测试指数技术指标计算
- `test_relative_strength_calculation()` - 测试相对强弱计算

**测试的指数**:
- 上证指数 (000001)
- 创业板指 (399006)
- 沪深300 (000300)

**运行方式**:
```bash
python tests/data_sources/test_akshare_index.py
```

**依赖**: `akshare` 库

---

### test_indicators.py

**功能**: 测试技术指标计算和状态归一化

**测试函数**:
- `test_preprocessor_indicators()` - 测试DataPreprocessor指标计算
  - RSI-14/30范围验证
  - KDJ指标范围验证
  - WR指标范围验证
  - ATR正值验证
- `test_state_normalizer()` - 测试状态归一化器
  - ATR缩放比例
  - 新列的归一化处理
- `test_ppo_weight_loading()` - 测试PPO权重加载
- `test_feature_dimension_calculation()` - 分析特征维度

**运行方式**:
```bash
python tests/data_sources/test_indicators.py
```

## 覆盖的技术指标

| 指标 | 说明 | 验证内容 |
|------|------|----------|
| RSI-14/30 | 相对强弱指数 | 0-100范围 |
| KDJ | 随机指标 | 0-100范围 |
| WR | 威廉指标 | -100到0范围 |
| ATR | 平均真实波幅 | 正值 |
| MACD | 移动平均收敛发散 | 计算正确性 |
| Bollinger Bands | 布林带 | 上下轨计算 |

## 依赖

- `pandas`
- `numpy`
- `torch` (PPO权重加载测试)
