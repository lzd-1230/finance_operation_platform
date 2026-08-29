#!/bin/bash
# 健壮的每日交易任务cron脚本
# 交易日早上8点和中午12点运行

# 设置环境变量
export PYTHONPATH="/home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation"

# 运行Python脚本
python3 /home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation/robust_daily_trading.py

# 检查退出码
if [ $? -ne 0 ]; then
    echo "每日交易任务失败，请检查日志" >&2
    exit 1
fi

exit 0