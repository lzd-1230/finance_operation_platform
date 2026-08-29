#!/bin/bash
# 检查每日交易任务状态

LOG_FILE="/home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation/logs/daily_trading.log"
TODAY=$(date +%Y-%m-%d)

# 检查今天的日志
if grep -q "$TODAY" "$LOG_FILE" 2>/dev/null; then
    echo "每日交易任务已运行"
else
    echo "每日交易任务未运行，请检查" >&2
    # 发送通知（可选）
    # curl -X POST https://your-webhook-url -d "message=每日交易任务未运行"
fi

exit 0