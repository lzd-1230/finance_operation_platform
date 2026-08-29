#!/usr/bin/env python3
"""
健壮的每日交易任务 - 包含错误处理和自动修复
"""

import os
import sys
import json
import time
import logging
import requests
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Dict, Optional

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(Path(__file__).parent / "logs" / "robust_daily_trading.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class RobustDailyTradingTask:
    def __init__(self):
        self.backend_url = "http://localhost:8000"
        self.project_root = Path(__file__).parent
        self.models_dir = self.project_root / "backend" / "model"
        self.results_dir = self.project_root / "results"
        self.results_dir.mkdir(exist_ok=True)
        
    def is_trading_day(self) -> bool:
        """检查是否为交易日（周一到周五）"""
        today = datetime.now().weekday()
        return today < 5  # 0-4 是周一到周五
    
    def check_backend_health(self) -> bool:
        """检查后端服务健康状态"""
        try:
            response = requests.get(f"{self.backend_url}/api/health", timeout=10)
            return response.status_code == 200
        except Exception:
            return False
    
    def get_latest_model(self) -> Optional[str]:
        """获取最新的RL模型"""
        try:
            models = list(self.models_dir.glob("*.pth"))
            if not models:
                logger.warning("没有找到模型文件")
                return None
            
            # 按修改时间排序，取最新的
            models.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            latest_model = models[0]
            logger.info(f"使用最新模型: {latest_model.name}")
            return str(latest_model)
        except Exception as e:
            logger.error(f"获取最新模型失败: {e}")
            return None
    
    def fix_model_loading_issues(self):
        """修复模型加载问题"""
        try:
            # 检查并安装AKShare
            try:
                import akshare
                logger.info("AKShare已安装")
            except ImportError:
                logger.warning("AKShare未安装，正在安装...")
                subprocess.run(["pip", "install", "akshare"], check=True)
                logger.info("AKShare安装成功")
            
            # 检查模型文件
            latest_model = self.get_latest_model()
            if latest_model:
                try:
                    import torch
                    checkpoint = torch.load(latest_model, map_location='cpu')
                    logger.info(f"模型加载成功，包含 {len(checkpoint.keys())} 个键")
                    
                    # 检查是否有actor_state_dict而不是policy_state_dict
                    if 'policy_state_dict' not in checkpoint and 'actor_state_dict' in checkpoint:
                        logger.warning("发现模型格式问题，需要修复")
                        # 这里可以添加自动修复逻辑
                        # 例如：创建一个兼容的检查点文件
                        self.create_compatible_checkpoint(latest_model)
                        
                except Exception as e:
                    logger.error(f"模型检查失败: {e}")
                    
        except Exception as e:
            logger.error(f"修复模型问题失败: {e}")
    
    def create_compatible_checkpoint(self, model_path: str):
        """创建兼容的检查点文件"""
        try:
            import torch
            checkpoint = torch.load(model_path, map_location='cpu')
            
            # 如果有actor_state_dict，创建policy_state_dict
            if 'actor_state_dict' in checkpoint and 'policy_state_dict' not in checkpoint:
                checkpoint['policy_state_dict'] = checkpoint['actor_state_dict']
                compatible_path = model_path.replace(".pth", "_compatible.pth")
                torch.save(checkpoint, compatible_path)
                logger.info(f"创建了兼容模型: {compatible_path}")
                return compatible_path
        except Exception as e:
            logger.error(f"创建兼容模型失败: {e}")
            return None
    
    def run_llm_backtest(self, stock_code: str, start_date: str, end_date: str) -> Dict:
        """运行LLM回测"""
        try:
            url = f"{self.backend_url}/api/validation/run"
            payload = {
                "stock_code": stock_code,
                "start_date": start_date,
                "end_date": end_date,
                "model_path": None  # LLM不需要模型路径
            }
            
            response = requests.post(url, json=payload, timeout=300)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"LLM回测失败: {e}")
            return {"status": "failed", "error": str(e)}
    
    def run_rl_backtest(self, stock_code: str, model_path: str, start_date: str, end_date: str) -> Dict:
        """运行RL回测"""
        try:
            url = f"{self.backend_url}/api/backtest/run"
            payload = {
                "stock_pool": [{"code": stock_code, "dataset": "raw"}],
                "model_path": model_path,
                "start_date": start_date,
                "end_date": end_date,
                "initial_cash": 1000000.0
            }
            
            response = requests.post(url, json=payload, timeout=600)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"RL回测失败: {e}")
            return {"status": "failed", "error": str(e)}
    
    def get_trading_recommendations(self, stock_codes: List[str], model_path: str) -> Dict:
        """获取交易建议"""
        try:
            # 先获取股票评分
            score_url = f"{self.backend_url}/api/portfolio/score"
            score_payload = {
                "stock_codes": stock_codes,
                "model_path": model_path,
                "seq_length": 10
            }
            
            response = requests.post(score_url, json=score_payload, timeout=60)
            response.raise_for_status()
            scores = response.json()
            
            # 基于评分生成建议
            recommendations = {
                "top_picks": [],
                "weights": {},
                "confidence": 0.0,
                "reasoning": ""
            }
            
            if scores and "detail" not in scores:
                # 按评分排序
                sorted_scores = sorted(scores, key=lambda x: x.get("composite_score", 0), reverse=True)
                recommendations["top_picks"] = [s["stock_code"] for s in sorted_scores[:3]]
                
                # 计算权重（基于评分）
                total_score = sum(s.get("composite_score", 0) for s in sorted_scores)
                if total_score > 0:
                    recommendations["weights"] = {
                        s["stock_code"]: s.get("composite_score", 0) / total_score 
                        for s in sorted_scores
                    }
                
                # 计算信心度
                if sorted_scores:
                    recommendations["confidence"] = sorted_scores[0].get("composite_score", 0)
                
                recommendations["reasoning"] = f"基于最新模型 {model_path} 的评分结果，建议关注前3只股票: {', '.join(recommendations['top_picks'])}"
            
            return recommendations
        except Exception as e:
            logger.error(f"获取交易建议失败: {e}")
            return {"status": "failed", "error": str(e)}
    
    def run_daily_task(self):
        """运行每日任务"""
        if not self.is_trading_day():
            logger.info("今天是周末，不执行交易任务")
            return
        
        logger.info(f"开始每日交易任务 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 检查后端服务
        if not self.check_backend_health():
            logger.error("后端服务不可用，跳过任务")
            return
        
        # 修复问题
        self.fix_model_loading_issues()
        
        # 获取最新模型
        latest_model = self.get_latest_model()
        if not latest_model:
            logger.error("没有找到可用的模型，跳过RL回测")
            return
        
        logger.info(f"使用最新模型: {latest_model}")
        
        # 定义股票池
        stock_pool = ["600019", "510300", "513130", "300750", "688213"]  # 工商银行、沪深300、中证1000、宁德时代、华大基因
        
        # 计算日期范围（最近30天）
        end_date = datetime.now().strftime("%Y-%m-%d")
        start_date = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
        
        # 运行LLM回测
        logger.info("开始LLM回测...")
        llm_result = self.run_llm_backtest(stock_pool[0], start_date, end_date)
        logger.info(f"LLM回测结果: {llm_result}")
        
        # 运行RL回测
        logger.info("开始RL回测...")
        rl_result = self.run_rl_backtest(stock_pool[0], latest_model, start_date, end_date)
        logger.info(f"RL回测结果: {rl_result}")
        
        # 获取交易建议
        logger.info("生成交易建议...")
        recommendations = self.get_trading_recommendations(stock_pool, latest_model)
        logger.info(f"交易建议: {recommendations}")
        
        # 保存结果
        results = {
            "timestamp": datetime.now().isoformat(),
            "llm_backtest": llm_result,
            "rl_backtest": rl_result,
            "recommendations": recommendations,
            "model_used": latest_model,
            "status": "completed"
        }
        
        output_file = self.results_dir / f"daily_results_{datetime.now().strftime('%Y%m%d')}.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"任务完成，结果已保存到: {output_file}")
    
    def test_backend(self):
        """测试后端功能"""
        logger.info("测试后端功能...")
        
        # 测试健康检查
        health = self.check_backend_health()
        logger.info(f"后端健康状态: {health}")
        
        # 测试模型列表
        try:
            response = requests.get(f"{self.backend_url}/api/models/", timeout=10)
            models = response.json()
            logger.info(f"模型列表: {len(models)} 个模型")
        except Exception as e:
            logger.error(f"模型列表测试失败: {e}")
        
        # 测试LLM回测
        try:
            llm_result = self.run_llm_backtest("600019", "2024-01-01", "2024-03-01")
            logger.info(f"LLM回测测试结果: {llm_result.get('status', 'unknown')}")
        except Exception as e:
            logger.error(f"LLM回测测试失败: {e}")

def main():
    task = RobustDailyTradingTask()
    
    # 测试后端
    task.test_backend()
    
    # 运行任务
    task.run_daily_task()

if __name__ == "__main__":
    main()