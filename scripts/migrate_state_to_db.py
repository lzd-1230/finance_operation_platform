#!/usr/bin/env python3
"""
历史状态迁移脚本 - 将 JSON 状态文件迁移到 MySQL 数据库

用法:
    python scripts/migrate_state_to_db.py --module all
    python scripts/migrate_state_to_db.py --module prompt_tuning
    python scripts/migrate_state_to_db.py --module portfolio
    python scripts/migrate_state_to_db.py --module training
    python scripts/migrate_state_to_db.py --module backtest
    python scripts/migrate_state_to_db.py --module validation

环境变量:
    ENABLE_JSON_STATE_FALLBACK=true  # 启用 JSON 回退读取
    DB_HOST, DB_PORT, DB_USER, DB_PASSWORD, DB_NAME  # 数据库连接信息
"""

import argparse
import os
import sys
import logging
from pathlib import Path
from typing import Optional

# 添加项目根目录到 sys.path
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "backend"))

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def check_database_connection() -> bool:
    """检查数据库连接是否可用"""
    try:
        from backend.core.db_pool import get_db_pool
        pool = get_db_pool()
        result = pool.health_check()
        if result.get("healthy"):
            logger.info("✅ 数据库连接正常")
            return True
        else:
            logger.error(f"❌ 数据库健康检查失败: {result.get('error')}")
            return False
    except Exception as e:
        logger.error(f"❌ 数据库连接失败: {e}")
        return False


def migrate_prompt_tuning(dry_run: bool = False) -> int:
    """迁移 Prompt Tuning 状态"""
    logger.info("=" * 60)
    logger.info("开始迁移 Prompt Tuning 状态")
    logger.info("=" * 60)

    try:
        from backend.prompt_tuning.db_state_manager import get_db_tuning_state_manager

        # 使用 fallback_to_json=True 以便读取旧文件
        state_mgr = get_db_tuning_state_manager()
        # 临时启用回退以读取旧文件
        state_mgr.fallback_to_json = True

        imported_count = state_mgr.import_from_json()

        if dry_run:
            logger.info(f"[DRY RUN] 将导入 {imported_count} 个 Prompt Tuning 会话")
        else:
            logger.info(f"✅ 成功导入 {imported_count} 个 Prompt Tuning 会话到数据库")

        return imported_count

    except Exception as e:
        logger.error(f"❌ Prompt Tuning 迁移失败: {e}")
        import traceback
        traceback.print_exc()
        return 0


def migrate_portfolio(dry_run: bool = False) -> int:
    """迁移 Portfolio 状态"""
    logger.info("=" * 60)
    logger.info("开始迁移 Portfolio 状态")
    logger.info("=" * 60)

    try:
        from backend.portfolio.db_state_manager import get_db_portfolio_state_manager

        state_mgr = get_db_portfolio_state_manager()
        state_mgr.fallback_to_json = True

        imported_count = state_mgr.import_from_json()

        if dry_run:
            logger.info(f"[DRY RUN] 将导入 {imported_count} 个 Portfolio 会话")
        else:
            logger.info(f"✅ 成功导入 {imported_count} 个 Portfolio 会话到数据库")

        return imported_count

    except Exception as e:
        logger.error(f"❌ Portfolio 迁移失败: {e}")
        import traceback
        traceback.print_exc()
        return 0


def migrate_training(dry_run: bool = False) -> int:
    """迁移 Training 状态"""
    logger.info("=" * 60)
    logger.info("开始迁移 Training 状态")
    logger.info("=" * 60)

    try:
        from backend.training.db_state_manager import get_db_training_state_manager
        from pathlib import Path
        import json

        state_mgr = get_db_training_state_manager()
        state_mgr.fallback_to_json = True

        # 读取 training_state 目录中的所有 JSON 文件
        state_dir = project_root / "backend" / "training_state"
        if not state_dir.exists():
            logger.info("ℹ️  training_state 目录不存在，跳过迁移")
            return 0

        imported_count = 0
        for json_file in state_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    state_data = json.load(f)

                session_id = json_file.stem
                if dry_run:
                    logger.info(f"[DRY RUN] 将导入 Training 会话: {session_id}")
                    imported_count += 1
                else:
                    if state_mgr.save_state(session_id, state_data):
                        logger.info(f"  ✅ 导入: {session_id}")
                        imported_count += 1
                    else:
                        logger.warning(f"  ⚠️  跳过: {session_id} (保存失败)")
            except Exception as e:
                logger.warning(f"  ⚠️  跳过: {json_file.name} ({e})")

        if not dry_run:
            logger.info(f"✅ 成功导入 {imported_count} 个 Training 会话到数据库")

        return imported_count

    except Exception as e:
        logger.error(f"❌ Training 迁移失败: {e}")
        import traceback
        traceback.print_exc()
        return 0


def migrate_backtest(dry_run: bool = False) -> int:
    """迁移 Backtest 状态"""
    logger.info("=" * 60)
    logger.info("开始迁移 Backtest 状态")
    logger.info("=" * 60)

    try:
        from backend.backtest.db_state_manager import get_db_backtest_state_manager
        from pathlib import Path
        import json

        state_mgr = get_db_backtest_state_manager()
        state_mgr.fallback_to_json = True

        # 读取 backtest_state 目录中的所有 JSON 文件
        state_dir = project_root / "backend" / "backtest_state"
        if not state_dir.exists():
            logger.info("ℹ️  backtest_state 目录不存在，跳过迁移")
            return 0

        imported_count = 0
        for json_file in state_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    state_data = json.load(f)

                session_id = json_file.stem
                if dry_run:
                    logger.info(f"[DRY RUN] 将导入 Backtest 会话: {session_id}")
                    imported_count += 1
                else:
                    if state_mgr.save_state(session_id, state_data):
                        logger.info(f"  ✅ 导入: {session_id}")
                        imported_count += 1
                    else:
                        logger.warning(f"  ⚠️  跳过: {session_id} (保存失败)")
            except Exception as e:
                logger.warning(f"  ⚠️  跳过: {json_file.name} ({e})")

        if not dry_run:
            logger.info(f"✅ 成功导入 {imported_count} 个 Backtest 会话到数据库")

        return imported_count

    except Exception as e:
        logger.error(f"❌ Backtest 迁移失败: {e}")
        import traceback
        traceback.print_exc()
        return 0


def migrate_validation(dry_run: bool = False) -> int:
    """迁移 Validation 状态"""
    logger.info("=" * 60)
    logger.info("开始迁移 Validation 状态")
    logger.info("=" * 60)

    try:
        from backend.validation.db_state_manager import get_db_validation_state_manager
        from pathlib import Path
        import json

        state_mgr = get_db_validation_state_manager()
        state_mgr.fallback_to_json = True

        # 读取 validation_state 目录中的所有 JSON 文件
        state_dir = project_root / "backend" / "validation_state"
        if not state_dir.exists():
            logger.info("ℹ️  validation_state 目录不存在，跳过迁移")
            return 0

        imported_count = 0
        for json_file in state_dir.glob("*.json"):
            try:
                with open(json_file, 'r', encoding='utf-8') as f:
                    state_data = json.load(f)

                session_id = json_file.stem
                if dry_run:
                    logger.info(f"[DRY RUN] 将导入 Validation 会话: {session_id}")
                    imported_count += 1
                else:
                    if state_mgr.save_state(session_id, state_data):
                        logger.info(f"  ✅ 导入: {session_id}")
                        imported_count += 1
                    else:
                        logger.warning(f"  ⚠️  跳过: {session_id} (保存失败)")
            except Exception as e:
                logger.warning(f"  ⚠️  跳过: {json_file.name} ({e})")

        if not dry_run:
            logger.info(f"✅ 成功导入 {imported_count} 个 Validation 会话到数据库")

        return imported_count

    except Exception as e:
        logger.error(f"❌ Validation 迁移失败: {e}")
        import traceback
        traceback.print_exc()
        return 0


def main():
    parser = argparse.ArgumentParser(
        description="将历史 JSON 状态文件迁移到 MySQL 数据库",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
    # 迁移所有模块
    python scripts/migrate_state_to_db.py --module all

    # 仅迁移 Prompt Tuning
    python scripts/migrate_state_to_db.py --module prompt_tuning

    # 预览模式（不实际导入）
    python scripts/migrate_state_to_db.py --module all --dry-run
        """
    )

    parser.add_argument(
        "--module",
        choices=["all", "prompt_tuning", "portfolio", "training", "backtest", "validation"],
        default="all",
        help="要迁移的模块 (默认: all)"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅预览，不实际导入数据"
    )

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("历史状态迁移脚本")
    logger.info("=" * 60)
    logger.info(f"模块: {args.module}")
    logger.info(f"模式: {'预览' if args.dry_run else '实际导入'}")
    logger.info("")

    # 检查数据库连接
    if not args.dry_run and not check_database_connection():
        logger.error("❌ 数据库连接失败，无法继续迁移")
        logger.info("提示: 请确保数据库服务正在运行，并检查环境变量配置")
        sys.exit(1)

    # 执行迁移
    total_imported = 0

    if args.module in ["all", "prompt_tuning"]:
        total_imported += migrate_prompt_tuning(dry_run=args.dry_run)

    if args.module in ["all", "portfolio"]:
        total_imported += migrate_portfolio(dry_run=args.dry_run)

    if args.module in ["all", "training"]:
        total_imported += migrate_training(dry_run=args.dry_run)

    if args.module in ["all", "backtest"]:
        total_imported += migrate_backtest(dry_run=args.dry_run)

    if args.module in ["all", "validation"]:
        total_imported += migrate_validation(dry_run=args.dry_run)

    # 总结
    logger.info("")
    logger.info("=" * 60)
    if args.dry_run:
        logger.info(f"预览完成: 将导入 {total_imported} 个会话")
    else:
        logger.info(f"迁移完成: 成功导入 {total_imported} 个会话")
    logger.info("=" * 60)

    # 后续步骤提示
    logger.info("")
    logger.info("后续步骤:")
    logger.info("1. 验证数据完整性: 检查数据库中的数据是否正确")
    logger.info("2. 备份 JSON 文件: mv backend/*_state backend/*_state.backup")
    logger.info("3. 清理旧文件 (可选): rm -rf backend/*_state.backup")
    logger.info("4. 禁用 JSON 回退: export ENABLE_JSON_STATE_FALLBACK=false")


if __name__ == "__main__":
    main()
