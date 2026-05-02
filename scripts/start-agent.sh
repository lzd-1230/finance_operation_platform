#!/bin/bash
# 长运行 Agent 自动化脚本 - Linux/macOS/Git Bash
# 用于读取 feature_list.json 并显示任务信息

set -e

# 获取脚本所在目录
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
FEATURE_LIST="$PROJECT_ROOT/.claude/long-running/feature_list.json"
FEATURE_MANAGER="$PROJECT_ROOT/.claude/long-running/feature_manager.py"
INIT_SCRIPT="$PROJECT_ROOT/.claude/long-running/init.sh"
SESSION_HISTORY="$PROJECT_ROOT/.claude/long-running/session_history"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 显示帮助
show_help() {
    echo "用法: $0 [选项]"
    echo ""
    echo "选项:"
    echo "  --list              列出所有任务"
    echo "  --skip-init         跳过初始化脚本"
    echo "  --continue          完成初始化后启动 Claude Code"
    echo "  --complete=ID       标记指定任务完成"
    echo "  --task-count=N      设置循环处理的任务数量"
    echo "  -h, --help          显示帮助"
    echo ""
    echo "示例:"
    echo "  $0                  显示下一个任务并运行初始化"
    echo "  $0 --list           列出所有任务"
    echo "  $0 --complete=test-001  标记任务 test-001 完成"
}

# 打印分隔线
print_separator() {
    echo "========================================"
}

# 打印标题
print_header() {
    echo ""
    print_separator
    echo -e "${BLUE}  长运行 Agent 自动化工作流${NC}"
    print_separator
    echo ""
}

# 读取 JSON 文件
read_json() {
    if [[ ! -f "$FEATURE_LIST" ]]; then
        echo -e "${RED}❌ 特性列表文件不存在: $FEATURE_LIST${NC}"
        exit 1
    fi
    cat "$FEATURE_LIST"
}

# 显示任务详情
show_task_detail() {
    local task_id="$1"
    local json_data
    json_data=$(read_json)

    # 使用 Python 来解析 JSON
    python3 -c "
import json
import sys

with open('$FEATURE_LIST', 'r', encoding='utf-8') as f:
    data = json.load(f)

task_id = '$task_id'
found = False

for category in data['categories']:
    for feature in category['features']:
        if feature['id'] == task_id:
            found = True
            print('')
            print('🎯 任务详情')
            print('')
            print(f'  ID: {feature[\"id\"]}')
            print(f'  标题: {feature[\"title\"]}')
            print(f'  优先级: {feature[\"priority\"]}')
            print(f'  状态: {feature[\"status\"]}')
            print(f'  预计会话: {feature.get(\"estimated_sessions\", 1)} 个')
            print('')
            print('📝 描述')
            print(f'  {feature[\"description\"]}')
            print('')
            print('✅ 验收标准')
            for criteria in feature.get('acceptance_criteria', []):
                print(f'  - {criteria}')
            print('')
            print('🧪 验证步骤')
            for step in feature.get('verification_steps', []):
                print(f'  - {step}')
            print('')
            if feature.get('files_to_modify'):
                print('📁 相关文件')
                for file in feature['files_to_modify']:
                    print(f'  - {file}')
                print('')
            break
    if found:
        break

if not found:
    print(f'❌ 未找到任务: {task_id}')
    sys.exit(1)
"
}

# 显示下一个任务
show_next_task() {
    if [[ -f "$FEATURE_MANAGER" ]]; then
        python3 "$FEATURE_MANAGER" status
    else
        echo -e "${RED}❌ feature_manager.py 不存在${NC}"
        exit 1
    fi
}

# 列出所有任务
list_all_tasks() {
    print_header

    python3 -c "
import json

with open('$FEATURE_LIST', 'r', encoding='utf-8') as f:
    data = json.load(f)

# 统计
metadata = data['metadata']
total = metadata['total_features']
completed = metadata['completed_features']
in_progress = metadata['in_progress_features']
blocked = metadata['blocked_features']
pending = total - completed - in_progress - blocked

print('📊 特性统计')
print(f'  总计: {total}')
print(f'  ✅ 已完成: {completed}')
print(f'  🔄 进行中: {in_progress}')
print(f'  ⏸️  待办: {pending}')
print(f'  🚫 被阻塞: {blocked}')

if total > 0:
    completion_rate = (completed / total) * 100
    print(f'  📈 完成率: {completion_rate:.1f}%')
print('')

# 按分类显示
for category in data['categories']:
    if category['features']:
        print(f'📁 {category[\"name\"]}')
        for feature in category['features']:
            status_icon = {
                'pending': '⏸️ ',
                'in_progress': '🔄',
                'completed': '✅',
                'blocked': '🚫'
            }.get(feature['status'], '❓')

            priority_marker = {
                'critical': '[critical]',
                'high': '[high]',
                'medium': '[medium]',
                'low': '[low]'
            }.get(feature['priority'], '')

            print(f'  {status_icon} {feature[\"id\"]}: {feature[\"title\"]} {priority_marker}')
        print('')
"
}

# 标记任务完成
complete_task() {
    local task_id="$1"

    if [[ -z "$task_id" ]]; then
        echo -e "${RED}❌ 请指定任务 ID${NC}"
        exit 1
    fi

    python3 -c "
import json
from datetime import datetime

with open('$FEATURE_LIST', 'r', encoding='utf-8') as f:
    data = json.load(f)

task_id = '$task_id'
found = False

for category in data['categories']:
    for feature in category['features']:
        if feature['id'] == task_id:
            found = True
            feature['status'] = 'completed'
            break
    if found:
        break

if not found:
    print(f'❌ 未找到任务: {task_id}')
    exit(1)

# 更新元数据
all_features = []
for cat in data['categories']:
    all_features.extend(cat['features'])

data['metadata']['total_features'] = len(all_features)
data['metadata']['completed_features'] = len([f for f in all_features if f['status'] == 'completed'])
data['metadata']['in_progress_features'] = len([f for f in all_features if f['status'] == 'in_progress'])
data['metadata']['blocked_features'] = len([f for f in all_features if f['status'] == 'blocked'])
data['metadata']['last_updated'] = datetime.now().isoformat()

with open('$FEATURE_LIST', 'w', encoding='utf-8') as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f'✅ 任务 {task_id} 已标记为完成')
"

    # 记录会话日志
    log_session "$task_id" "completed"
}

# 记录会话日志
log_session() {
    local task_id="$1"
    local action="$2"

    mkdir -p "$SESSION_HISTORY"

    local today=$(date +%Y%m%d)
    local log_file="$SESSION_HISTORY/session_$today.md"
    local timestamp=$(date +%H:%M:%S)

    if [[ ! -f "$log_file" ]]; then
        echo "### Session $(date +%Y-%m-%d) - 会话记录" > "$log_file"
        echo "" >> "$log_file"
    fi

    echo "**[$timestamp]** 任务 $task_id 状态: $action" >> "$log_file"
    echo "" >> "$log_file"
}

# 运行初始化脚本
run_init() {
    if [[ -f "$INIT_SCRIPT" ]]; then
        echo -e "${YELLOW}🚀 运行初始化脚本...${NC}"
        bash "$INIT_SCRIPT"
    else
        echo -e "${YELLOW}⚠️  初始化脚本不存在，跳过${NC}"
    fi
}

# 解析参数
LIST_MODE=false
SKIP_INIT=false
CONTINUE_MODE=false
COMPLETE_TASK=""
TASK_COUNT=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --list)
            LIST_MODE=true
            shift
            ;;
        --skip-init)
            SKIP_INIT=true
            shift
            ;;
        --continue)
            CONTINUE_MODE=true
            shift
            ;;
        --complete=*)
            COMPLETE_TASK="${1#*=}"
            shift
            ;;
        --task-count=*)
            TASK_COUNT="${1#*=}"
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo -e "${RED}未知选项: $1${NC}"
            show_help
            exit 1
            ;;
    esac
done

# 主逻辑
if [[ "$LIST_MODE" == "true" ]]; then
    list_all_tasks
elif [[ -n "$COMPLETE_TASK" ]]; then
    complete_task "$COMPLETE_TASK"
else
    print_header
    show_next_task

    if [[ "$SKIP_INIT" != "true" ]]; then
        echo ""
        run_init
    fi

    echo ""
    echo "📋 下一步操作:"
    echo ""
    echo "1. 在 Claude Code 中完成当前任务"
    echo "2. 运行测试验证:"
    echo "   cd backend && pytest tests/<模块>/ -v"
    echo "   cd frontend && npm run lint"
    echo "3. 提交代码:"
    echo "   git add ."
    echo "   git commit -m 'feat(scope): description'"
    echo "4. 标记任务完成:"
    echo "   ./scripts/start-agent.sh --complete=<task-id>"
    echo ""

    if [[ "$CONTINUE_MODE" == "true" ]]; then
        if command -v claude &> /dev/null; then
            echo "🚀 启动 Claude Code..."
            claude
        else
            echo -e "${YELLOW}⚠️  claude 命令不可用，请手动启动 Claude Code${NC}"
        fi
    fi
fi
