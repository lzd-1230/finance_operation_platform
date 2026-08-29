#!/bin/bash
# 设置生产级cron任务

# 确保脚本有执行权限
chmod +x /home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation/production_daily_trading_cron.sh
chmod +x /home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation/check_task_status.sh

# 添加cron任务
crontab /home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation/production_crontab_entry.txt

echo "生产级cron任务已设置:"
crontab -l | grep daily_trading

echo "请确保后端服务在8000端口运行"