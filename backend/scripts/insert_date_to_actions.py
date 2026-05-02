"""
为 actions.jsonl 文件插入日期字段
基于起始日期和 step 字段（交易日偏移量）计算每条记录的日期
"""
import json
import argparse
import shutil
from pathlib import Path
from collections import OrderedDict
from typing import Optional
from trading_day_calendar import TradingDayCalendar


class ActionDateInserter:
    """JSONL 文件日期字段插入器"""

    def __init__(
        self,
        calendar: TradingDayCalendar,
        start_date: str,
        input_file: str,
        output_file: Optional[str] = None,
        backup: bool = True
    ):
        """
        初始化插入器

        Args:
            calendar: 交易日日历对象
            start_date: 起始日期（YYYY-MM-DD）
            input_file: 输入 JSONL 文件路径
            output_file: 输出文件路径（默认覆盖原文件）
            backup: 是否备份原文件
        """
        self.calendar = calendar
        self.start_date = start_date
        self.input_file = Path(input_file)
        self.output_file = Path(output_file) if output_file else self.input_file
        self.backup = backup

        # 统计信息
        self.total_processed = 0
        self.total_errors = 0
        self.skipped_records = []

    def validate_start_date(self):
        """验证起始日期是否有效"""
        if not self.calendar.validate_start_date(self.start_date):
            nearest = self.calendar.find_nearest_trading_day(self.start_date)
            raise ValueError(
                f"起始日期 {self.start_date} 不是交易日，最近的交易日为: {nearest}"
            )
        print(f"[INFO] 起始日期 {self.start_date} 已验证")

    def create_backup(self):
        """创建备份文件"""
        if not self.backup:
            return

        backup_path = self.input_file.with_suffix('.jsonl.backup')
        print(f"[INFO] 备份原文件至: {backup_path}")
        shutil.copy2(self.input_file, backup_path)

    def process_line(self, line: str, line_num: int) -> Optional[str]:
        """
        处理单行 JSON 记录

        Args:
            line: JSON 字符串
            line_num: 行号（用于错误报告）

        Returns:
            处理后的 JSON 字符串，失败返回 None
        """
        try:
            # 解析 JSON，保持字段顺序
            data = json.loads(line.strip(), object_pairs_hook=OrderedDict)

            # 检查是否有 step 字段
            if 'step' not in data:
                print(f"[WARNING] 第 {line_num} 行缺少 step 字段，跳过")
                self.skipped_records.append({
                    'line': line_num,
                    'reason': '缺少 step 字段'
                })
                return None

            step = data['step']

            # 计算日期
            try:
                date = self.calendar.get_date_by_offset(self.start_date, step)
            except IndexError as e:
                print(f"[WARNING] 第 {line_num} 行 step={step} 超出范围: {e}")
                self.skipped_records.append({
                    'line': line_num,
                    'step': step,
                    'reason': str(e)
                })
                return None

            # 创建新的 OrderedDict，date 字段在最前面
            new_data = OrderedDict()
            new_data['date'] = date
            new_data.update(data)

            # 转换为 JSON 字符串
            return json.dumps(new_data, ensure_ascii=False)

        except json.JSONDecodeError as e:
            print(f"[ERROR] 第 {line_num} 行 JSON 解析失败: {e}")
            self.total_errors += 1
            return None
        except Exception as e:
            print(f"[ERROR] 第 {line_num} 行处理失败: {e}")
            self.total_errors += 1
            return None

    def process(self):
        """处理整个文件"""
        print("[INFO] 开始处理...")

        # 检查输入文件是否存在
        if not self.input_file.exists():
            raise FileNotFoundError(f"输入文件不存在: {self.input_file}")

        # 如果输出文件与输入文件相同，使用临时文件
        use_temp = (self.output_file == self.input_file)
        temp_output = self.output_file.with_suffix('.jsonl.tmp') if use_temp else self.output_file

        try:
            with open(self.input_file, 'r', encoding='utf-8') as fin, \
                 open(temp_output, 'w', encoding='utf-8') as fout:

                for line_num, line in enumerate(fin, 1):
                    # 跳过空行
                    if not line.strip():
                        continue

                    # 处理行
                    processed = self.process_line(line, line_num)

                    if processed:
                        fout.write(processed + '\n')
                        self.total_processed += 1

                    # 进度显示
                    if line_num % 1000 == 0:
                        print(f"[INFO] 已处理 {line_num} 行")

            # 如果使用临时文件，替换原文件
            if use_temp:
                temp_output.replace(self.output_file)

            print(f"\n[SUCCESS] 完成! 共处理 {self.total_processed} 条记录")

            if self.total_errors > 0:
                print(f"[WARNING] {self.total_errors} 条记录处理失败")

            if self.skipped_records:
                print(f"[WARNING] {len(self.skipped_records)} 条记录被跳过")
                # 显示前 5 条跳过记录
                for record in self.skipped_records[:5]:
                    print(f"  - 第 {record['line']} 行: {record['reason']}")
                if len(self.skipped_records) > 5:
                    print(f"  ... 还有 {len(self.skipped_records) - 5} 条")

        except Exception as e:
            # 清理临时文件
            if use_temp and temp_output.exists():
                temp_output.unlink()
            raise e

    def verify(self):
        """验证处理结果"""
        print("\n[INFO] 验证处理结果...")

        # 统计记录数
        with open(self.output_file, 'r', encoding='utf-8') as f:
            output_lines = sum(1 for line in f if line.strip())

        print(f"[INFO] 输出文件包含 {output_lines} 条记录")

        # 随机抽样验证（前5条和最后5条）
        print("[INFO] 抽样验证（前3条）:")
        with open(self.output_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 3:
                    break
                data = json.loads(line.strip())
                print(f"  Step {data.get('step')}: {data.get('date')}")

        print("[INFO] 验证完成!")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='为 actions.jsonl 文件插入日期字段'
    )
    parser.add_argument(
        '--start-date',
        required=True,
        help='起始日期（YYYY-MM-DD）'
    )
    parser.add_argument(
        '--input',
        required=True,
        help='输入 JSONL 文件路径'
    )
    parser.add_argument(
        '--output',
        default=None,
        help='输出文件路径（默认覆盖原文件）'
    )
    parser.add_argument(
        '--calendar',
        required=True,
        help='交易日日历 CSV 文件路径'
    )
    parser.add_argument(
        '--no-backup',
        action='store_true',
        help='不创建备份文件'
    )

    args = parser.parse_args()

    try:
        # 加载交易日日历
        calendar = TradingDayCalendar(args.calendar)

        # 创建插入器
        inserter = ActionDateInserter(
            calendar=calendar,
            start_date=args.start_date,
            input_file=args.input,
            output_file=args.output,
            backup=not args.no_backup
        )

        # 验证起始日期
        inserter.validate_start_date()

        # 检查最大偏移量（可选，用于提前警告）
        max_offset = calendar.get_max_offset(args.start_date)
        print(f"[INFO] 从 {args.start_date} 开始，最大可用偏移量: {max_offset}")

        # 创建备份
        inserter.create_backup()

        # 处理文件
        inserter.process()

        # 验证结果
        inserter.verify()

    except Exception as e:
        print(f"\n[ERROR] 处理失败: {e}")
        import traceback
        traceback.print_exc()
        exit(1)


if __name__ == '__main__':
    main()
