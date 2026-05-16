# 当前开发状态

## RL 收敛工作

- 单股票 PPO 和组合 PPO 已经实现 critic target 的 return normalization。
- 后续事项：observation normalization、linear learning-rate annealing，以及
  变更后的指标复查。

## 最近验证快照

```bash
PYTHONPATH=backend python3 -m py_compile backend/train_process.py backend/portfolio_train_process.py backend/agents/ppo.py backend/training/normalization.py
PYTHONPATH=backend pytest backend/tests/training/test_return_normalization.py backend/tests/portfolio/test_portfolio_return_normalization.py backend/tests/portfolio/test_portfolio_train_hyperparams.py backend/tests/training/test_best_checkpoint.py -q
```

上一份流程状态记录的结果：9 个聚焦测试通过。
