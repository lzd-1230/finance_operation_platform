#!/bin/bash
# 简化版定时任务 - 直接调用后端API生成投资建议

set -e

PROJECT_ROOT="/home/lzd-wsl/Reinforcement-Learning-in-Finance_Minimal-implementation"
BACKEND_URL="http://localhost:8000"
LOG_FILE="${PROJECT_ROOT}/logs/daily_trading.log"
RESULTS_DIR="${PROJECT_ROOT}/results"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# 创建日志和结果目录
mkdir -p "$(dirname "$LOG_FILE")" "$RESULTS_DIR"

# 日志函数
log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $1" | tee -a "$LOG_FILE"
}

log "=========================================="
log "开始执行定时任务"
log "时间戳: $TIMESTAMP"

# 1. 检查后端服务是否运行
log "检查后端服务..."
if ! curl -sf "${BACKEND_URL}/api/health" > /dev/null 2>&1; then
    log "错误: 后端服务未运行"
    exit 1
fi
log "后端服务正常"

# 2. 获取股票数据并生成投资建议
log "生成投资建议..."
MODEL_PATH="${PROJECT_ROOT}/backend/model/PPO_60d600019L5F5R2H256U100K20DP0.2_unfixed_ex_1_compatible.pth"
RESULT_FILE="${RESULTS_DIR}/trading_advice_${TIMESTAMP}.json"

# 使用curl调用portfolio/score API
curl -s -X POST "${BACKEND_URL}/api/portfolio/score" \
  -H "Content-Type: application/json" \
  -d "{\"stock_codes\":[\"600050\"],\"model_path\":\"${MODEL_PATH}\"}" \
  -o "$RESULT_FILE"

if [ $? -eq 0 ]; then
    log "投资建议已生成: $RESULT_FILE"
    # 打印结果摘要
    if command -v jq &> /dev/null; then
        log "结果摘要: $(jq -r '.stock_scores[0] // "无数据"' "$RESULT_FILE")"
    else
        log "结果: $(cat "$RESULT_FILE")"
    fi
else
    log "错误: 生成投资建议失败"
    exit 1
fi

log "定时任务执行完成"
log "=========================================="
