#!/usr/bin/env python3
"""
PPT Master Skill 同步脚本

自动将 skill 目录同步到多个目标目录，实现一键更新。

用法:
    python sync_skill.py          # 执行同步
    python sync_skill.py --dry-run # 预览模式（不实际执行）
    python sync_skill.py --force   # 强制覆盖所有文件
"""

import os
import shutil
from pathlib import Path


# =============================================================================
# 配置 - 源目录和目标目录列表
# =============================================================================

# PPT Master Skill 源目录
SOURCE_DIR = Path(r"C:\Users\57626\.claude\skills\ppt-master")

# 目标目录列表（需要同步到的位置）
TARGET_DIRS = [
    Path(r"F:\file_sum\python\Reinforcement-Learning-in-Finance_Minimal-implementation\.agent\skills\ppt-master")
]


# =============================================================================
# 同步逻辑
# =============================================================================

def get_all_files(source_dir: Path) -> list:
    """获取源目录所有文件（相对路径）"""
    files = []
    for f in source_dir.rglob("*"):
        if f.is_file():
            files.append(f.relative_to(source_dir))
    return files


def sync_to_target(source_dir: Path, target_dir: Path, force: bool = False, dry_run: bool = False) -> dict:
    """同步到单个目标目录"""
    stats = {"created": 0, "updated": 0, "skipped": 0, "errors": 0}

    if not target_dir.exists():
        if dry_run:
            print(f"  [DRY-RUN] 将创建目录: {target_dir}")
        else:
            print(f"  创建目录: {target_dir}")
            target_dir.mkdir(parents=True, exist_ok=True)

    files = get_all_files(source_dir)

    for rel_path in files:
        src_file = source_dir / rel_path
        tgt_file = target_dir / rel_path

        # 检查是否需要复制
        need_copy = False
        if not tgt_file.exists():
            need_copy = True
            action = "创建"
        elif src_file.stat().st_mtime > tgt_file.stat().st_mtime:
            need_copy = True
            action = "更新"
        else:
            stats["skipped"] += 1
            continue

        if need_copy:
            if dry_run:
                print(f"  [DRY-RUN] {action}: {rel_path}")
            else:
                try:
                    tgt_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_file, tgt_file)
                    stats["updated" if tgt_file.exists() else "created"] += 1
                except Exception as e:
                    print(f"  错误: {rel_path} - {e}")
                    stats["errors"] += 1

    return stats


def main():
    import argparse

    parser = argparse.ArgumentParser(description="同步 PPT Master Skill 到多个目录")
    parser.add_argument("--dry-run", action="store_true", help="预览模式，不实际执行")
    parser.add_argument("--force", action="store_true", help="强制覆盖所有文件")
    parser.add_argument("--list", action="store_true", help="仅列出目标目录")
    args = parser.parse_args()

    print("=" * 60)
    print("PPT Master Skill 同步工具")
    print("=" * 60)

    # 检查源目录
    if not SOURCE_DIR.exists():
        print(f"错误: 源目录不存在: {SOURCE_DIR}")
        return 1

    print(f"源目录: {SOURCE_DIR}")
    print(f"目标目录数: {len(TARGET_DIRS)}")
    print()

    # 列出目标目录
    if args.list:
        print("目标目录列表:")
        for i, target in enumerate(TARGET_DIRS, 1):
            status = "存在" if target.exists() else "不存在"
            print(f"  {i}. {target} [{status}]")
        return 0

    if args.dry_run:
        print("模式: 预览（不实际执行）")
        print()

    # 执行同步
    total_stats = {"created": 0, "updated": 0, "skipped": 0, "errors": 0}

    for target in TARGET_DIRS:
        print(f"同步到: {target}")
        stats = sync_to_target(SOURCE_DIR, target, force=args.force, dry_run=args.dry_run)
        total_stats["created"] += stats["created"]
        total_stats["updated"] += stats["updated"]
        total_stats["skipped"] += stats["skipped"]
        total_stats["errors"] += stats["errors"]
        print(f"  统计: 创建={stats['created']}, 更新={stats['updated']}, 跳过={stats['skipped']}, 错误={stats['errors']}")
        print()

    # 总统计
    print("-" * 60)
    print("总统计:")
    print(f"  创建文件: {total_stats['created']}")
    print(f"  更新文件: {total_stats['updated']}")
    print(f"  跳过文件: {total_stats['skipped']}")
    print(f"  错误数:   {total_stats['errors']}")
    print("-" * 60)

    if args.dry_run:
        print("以上是预览结果，实际执行请运行: python sync_skill.py")

    return 0


if __name__ == "__main__":
    exit(main())
