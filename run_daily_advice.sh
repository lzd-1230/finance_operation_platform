#!/bin/bash
# 每日投资建议定时任务
# 由 crontab 调用：0 18 * * 1-5

set -e

PROJECT="/home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation"
LOG="${PROJECT}/logs/daily_advice_cron.log"

mkdir -p "$(dirname "$LOG")"

cd "$PROJECT"

# 确保后端运行
if ! curl -sf http://localhost:8000/api/health > /dev/null 2>&1; then
    echo "[$(date)] 启动后端..." >> "$LOG"
    cd "${PROJECT}/backend"
    nohup python3 run.py > /dev/null 2>&1 &
    sleep 10
fi

# 运行投资建议
cd "$PROJECT"
echo "[$(date)] 开始执行 daily_advice.py" >> "$LOG"
python3 -u daily_advice.py >> "$LOG" 2>&1
echo "[$(date)] 完成" >> "$LOG"
