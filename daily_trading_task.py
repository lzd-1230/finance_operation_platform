#!/usr/bin/env python3
"""
每日交易任务 - 交易日早上8点和中午12点运行
功能：
1. LLM回测
2. RL回测（使用最新权重）
3. 生成交易建议
4. 错误处理和自动修复
"""

import os
import sys
import json
import time
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import requests
import subprocess
import traceback
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root / "backend"))

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(project_root / "logs" / "daily_trading.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class DailyTradingTask:
    def __init__(self):
        self.backend_url = "http://localhost:8000"
        self.frontend_url = "http://localhost:5000"
        self.project_root = project_root
        self.models_dir = project_root / "backend" / "model"
        
    def is_trading_day(self) -> bool:
        """检查是否为交易日（周一到周五）"""
        today = datetime.now().weekday()
        return today < 5  # 0-4 是周一到周五
    
    def get_latest_model(self) -> Optional[str]:
        """获取最新的RL模型"""
        try:
            # 查看模型目录
            models = list(self.models_dir.glob("*.pth"))
            if not models:
                return None
            
            # 按修改时间排序，取最新的
            models.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            return str(models[0])
        except Exception as e:
            logger.error(f"获取最新模型失败: {e}")
            return None
    
    def run_llm_backtest(self, stock_codes: List[str], start_date: str, end_date: str) -> Dict:
        """运行LLM回测"""
        try:
            url = f"{self.backend_url}/api/validation/run"
            payload = {
                "stock_code": stock_codes[0] if stock_codes else "600019",
                "start_date": start_date,
                "end_date": end_date,
                "model_path": None,  # LLM不需要模型路径
                "llm_profile_id": "default"
            }
            
            response = requests.post(url, json=payload, timeout=300)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"LLM回测失败: {e}")
            return {"status": "failed", "error": str(e)}
    
    def run_rl_backtest(self, stock_codes: List[str], model_path: str, start_date: str, end_date: str) -> Dict:
        """运行RL回测"""
        try:
            url = f"{self.backend_url}/api/backtest/run"
            payload = {
                "stock_pool": [{"code": code, "dataset": "raw"} for code in stock_codes],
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
            
            score_response = requests.post(score_url, json=score_payload, timeout=60)
            score_response.raise_for_status()
            scores = score_response.json()
            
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
    
    def check_and_fix_issues(self):
        """检查并修复项目问题"""
        try:
            # 检查AKShare安装
            import akshare
            logger.info("AKShare已安装")
        except ImportError:
            logger.warning("AKShare未安装，正在安装...")
            try:
                subprocess.run(["pip", "install", "akshare"], check=True)
                logger.info("AKShare安装成功")
            except Exception as e:
                logger.error(f"AKShare安装失败: {e}")
        
        # 检查模型加载问题
        model_path = self.get_latest_model()
        if model_path:
            try:
                import torch
                checkpoint = torch.load(model_path, map_location='cpu')
                if 'policy_state_dict' not in checkpoint and 'actor_state_dict' in checkpoint:
                    logger.warning("发现模型格式问题，需要修复")
                    # 这里可以添加自动修复逻辑
            except Exception as e:
                logger.error(f"模型检查失败: {e}")
    
    def run_daily_task(self):
        """运行每日任务"""
        if not self.is_trading_day():
            logger.info("今天是周末，不执行交易任务")
            return
        
        logger.info(f"开始每日交易任务 - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # 检查并修复问题
        self.check_and_fix_issues()
        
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
        llm_result = self.run_llm_backtest(stock_pool, start_date, end_date)
        logger.info(f"LLM回测结果: {llm_result}")
        
        # 运行RL回测
        logger.info("开始RL回测...")
        rl_result = self.run_rl_backtest(stock_pool, latest_model, start_date, end_date)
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
            "model_used": latest_model
        }
        
        output_file = self.project_root / "results" / f"daily_results_{datetime.now().strftime('%Y%m%d')}.json"
        output_file.parent.mkdir(exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"任务完成，结果已保存到: {output_file}")
    
    def test_backend_health(self) -> bool:
        """测试后端健康状态"""
        try:
            response = requests.get(f"{self.backend_url}/api/health", timeout=10)
            return response.status_code == 200
        except Exception:
            return False

def main():
    task = DailyTradingTask()
    
    # 测试后端健康
    if not task.test_backend_health():
        logger.error("后端服务不可用，跳过任务")
        return
    
    # 运行任务
    task.run_daily_task()

if __name__ == "__main__":
    main()