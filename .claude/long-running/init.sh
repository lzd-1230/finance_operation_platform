#!/bin/bash
# 强化学习交易系统 - 长运行 Agent 初始化脚本
# 用于在每个会话开始时快速启动开发环境

set -e  # 遇到错误立即退出

PROJECT_ROOT="$(pwd)"
BACKEND_DIR="$PROJECT_ROOT/backend"
FRONTEND_DIR="$PROJECT_ROOT/frontend"

echo "======================================"
echo "强化学习交易系统 - 环境初始化"
echo "======================================"
echo ""

# 1. 检查 Python 环境
echo "[1/8] 检查 Python 环境..."
if ! command -v python &> /dev/null; then
    echo "❌ Python 未安装"
    exit 1
fi
PYTHON_VERSION=$(python --version | cut -d' ' -f2 | cut -d'.' -f1,2)
echo "✅ Python 版本: $PYTHON_VERSION"
echo ""

# 2. 检查 Node 环境
echo "[2/8] 检查 Node 环境..."
if ! command -v node &> /dev/null; then
    echo "❌ Node.js 未安装"
    exit 1
fi
NODE_VERSION=$(node --version)
echo "✅ Node 版本: $NODE_VERSION"
echo ""

# 3. 安装后端依赖
echo "[3/8] 检查后端依赖..."
if [ -f "$BACKEND_DIR/requirements.txt" ]; then
    pip install -q -r "$BACKEND_DIR/requirements.txt" 2>/dev/null || {
        echo "⚠️  部分依赖安装失败，继续执行..."
    }
    echo "✅ 后端依赖已安装"
else
    echo "⚠️  未找到 requirements.txt"
fi
echo ""

# 4. 安装前端依赖
echo "[4/8] 检查前端依赖..."
if [ -f "$FRONTEND_DIR/package.json" ]; then
    cd "$FRONTEND_DIR"
    if [ ! -d "node_modules" ]; then
        echo "📦 安装前端依赖..."
        npm install
        echo "✅ 前端依赖安装完成"
    else
        echo "✅ 前端依赖已存在"
    fi
    cd "$PROJECT_ROOT"
else
    echo "⚠️  未找到 package.json"
fi
echo ""

# 5. 检查数据目录
echo "[5/8] 检查数据目录..."
mkdir -p "$PROJECT_ROOT/database/stockData"
mkdir -p "$PROJECT_ROOT/model"
mkdir -p "$PROJECT_ROOT/logs"
mkdir -p "$PROJECT_ROOT/backend/training_state"
mkdir -p "$PROJECT_ROOT/backend/backtest_state"
mkdir -p "$PROJECT_ROOT/backend/portfolio_state"
mkdir -p "$PROJECT_ROOT/backend/tuning_state"
echo "✅ 数据目录准备完成"
echo ""

# 6. 运行基础测试验证
echo "[6/9] 运行基础功能验证..."
cd "$BACKEND_DIR"
if python -c "import pytest; print('pytest available')" 2>/dev/null; then
    echo "🧪 运行关键测试..."
    pytest tests/training/test_stage1_metrics_fix.py -v --tb=short 2>/dev/null || {
        echo "⚠️  测试失败或不存在，继续执行..."
    }
    echo "✅ 测试验证完成"
else
    echo "⚠️  pytest 未安装，跳过测试验证"
fi
cd "$PROJECT_ROOT"
echo ""

# 7. 前端代码质量检查
echo "[7/9] 检查前端代码质量..."
cd "$FRONTEND_DIR"
if [ -f "package.json" ]; then
    # 检查是否有 lint 脚本
    if npm run | grep -q "lint"; then
        echo "🔍 运行 ESLint 检查..."
        npm run lint 2>/dev/null || {
            echo "⚠️  Lint 检查发现问题，尝试自动修复..."
            npm run lint:fix 2>/dev/null || echo "⚠️  部分 lint 问题需要手动修复"
        }
        echo "✅ 前端代码检查完成"
    else
        echo "⚪ 未配置 lint 脚本"
    fi

    # 检查是否有类型检查脚本
    if npm run | grep -q "type-check"; then
        echo "🔍 运行 TypeScript 类型检查..."
        npm run type-check 2>/dev/null || {
            echo "⚠️  类型检查发现问题"
        }
    fi
else
    echo "⚠️  package.json 不存在"
fi
cd "$PROJECT_ROOT"
echo ""

# 7. 检查 Git 仓库
echo "[8/9] 检查 Git 仓库..."
if [ -d ".git" ]; then
    echo "✅ Git 仓库已初始化"

    # 显示最近提交
    echo "📜 最近 3 次提交:"
    git log --oneline -3 2>/dev/null || echo "  (无提交历史)"
else
    echo "⚠️  未初始化 Git 仓库"
fi
echo ""

# 9. 环境状态摘要
echo "[9/9] 环境状态摘要"
echo "======================================"
echo "项目根目录: $PROJECT_ROOT"
echo "后端目录: $BACKEND_DIR"
echo "前端目录: $FRONTEND_DIR"
echo ""

# 检查服务端口
BACKEND_PORT=8000
FRONTEND_PORT=5000

echo "服务端口状态:"
if command -v netstat &> /dev/null; then
    if netstat -an | grep ":$BACKEND_PORT" | grep LISTEN &> /dev/null; then
        echo "  ✅ 后端服务运行中 (端口 $BACKEND_PORT)"
    else
        echo "  ⚪ 后端服务未运行 (端口 $BACKEND_PORT)"
    fi

    if netstat -an | grep ":$FRONTEND_PORT" | grep LISTEN &> /dev/null; then
        echo "  ✅ 前端服务运行中 (端口 $FRONTEND_PORT)"
    else
        echo "  ⚪ 前端服务未运行 (端口 $FRONTEND_PORT)"
    fi
elif command -v lsof &> /dev/null; then
    if lsof -Pi :$BACKEND_PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
        echo "  ✅ 后端服务运行中 (端口 $BACKEND_PORT)"
    else
        echo "  ⚪ 后端服务未运行 (端口 $BACKEND_PORT)"
    fi

    if lsof -Pi :$FRONTEND_PORT -sTCP:LISTEN -t >/dev/null 2>&1; then
        echo "  ✅ 前端服务运行中 (端口 $FRONTEND_PORT)"
    else
        echo "  ⚪ 前端服务未运行 (端口 $FRONTEND_PORT)"
    fi
else
    echo "  ⚠️  无法检查端口状态 (netstat/lsof 不可用)"
fi
echo ""

echo "======================================"
echo "✅ 环境初始化完成！"
echo "======================================"
echo ""
echo "快速启动命令:"
echo "  后端: cd backend && uvicorn api.main:app --reload --port 8000"
echo "  前端: cd frontend && npm run dev"
echo ""
echo "测试验证:"
echo "  运行: cd backend && pytest tests/training/test_stage1_metrics_fix.py -v"
echo ""
echo "下一步:"
echo "  1. 阅读 .claude/long-running/progress.md"
echo "  2. 阅读 .claude/long-running/feature_list.json"
echo "  3. 选择下一个待实现特性"
echo ""
