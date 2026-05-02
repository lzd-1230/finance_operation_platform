"""
Chart and visualization generation for trading analysis.
"""

import os
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import json


class ChartGenerator:
    """Generate chart data for frontend visualization."""
    
    def __init__(self, output_dir: str = "./charts"):
        """
        Initialize chart generator.
        
        Args:
            output_dir: Directory for saving chart outputs
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def generate_asset_chart_data(
        self,
        df: pd.DataFrame,
        asset_col: str = 'asset',
        date_col: str = 'date'
    ) -> Dict[str, Any]:
        """
        Generate asset curve chart data.
        
        Args:
            df: DataFrame with asset data
            asset_col: Asset column name
            date_col: Date column name
            
        Returns:
            Chart data dictionary for ECharts
        """
        # Handle missing date column
        if date_col not in df.columns:
            x_data = list(range(len(df)))
            x_label = "Step"
        else:
            x_data = df[date_col].tolist()
            x_label = "Date"
        
        y_data = df[asset_col].tolist()
        
        return {
            'type': 'line',
            'title': 'Asset Value Over Time',
            'xAxis': {
                'name': x_label,
                'data': x_data
            },
            'yAxis': {
                'name': 'Asset Value'
            },
            'series': [{
                'name': 'Asset',
                'type': 'line',
                'data': y_data,
                'smooth': True,
                'lineStyle': {'width': 2}
            }]
        }
    
    def generate_candlestick_chart_data(
        self,
        df: pd.DataFrame,
        date_col: str = 'date',
        open_col: str = '开盘',
        close_col: str = '收盘',
        high_col: str = '最高',
        low_col: str = '最低',
        action_col: str = 'action'
    ) -> Dict[str, Any]:
        """
        Generate candlestick chart data with action markers.
        
        Args:
            df: DataFrame with OHLC and action data
            
        Returns:
            Chart data dictionary for ECharts
        """
        # Handle date column
        if date_col in df.columns:
            dates = df[date_col].tolist()
        else:
            dates = list(range(len(df)))
        
        # OHLC data (format: [open, close, low, high])
        candlestick_data = []
        for _, row in df.iterrows():
            candlestick_data.append([
                row.get(open_col, 0),
                row.get(close_col, 0),
                row.get(low_col, 0),
                row.get(high_col, 0)
            ])
        
        # Action markers
        buy_markers = []
        sell_markers = []
        hold_markers = []
        
        for i, (_, row) in enumerate(df.iterrows()):
            action = row.get(action_col, 0)
            price = row.get(close_col, 0)
            
            if 1 <= action <= 10:  # Buy
                buy_markers.append({
                    'coord': [i, price],
                    'value': f'Buy {action * 10}%'
                })
            elif 11 <= action <= 20:  # Sell
                sell_markers.append({
                    'coord': [i, price],
                    'value': f'Sell {(action - 10) * 10}%'
                })
            elif action == 0:  # Hold
                hold_markers.append({
                    'coord': [i, price],
                    'value': 'Hold'
                })
        
        return {
            'type': 'candlestick',
            'title': 'Price & Actions',
            'xAxis': {
                'data': dates
            },
            'yAxis': {
                'name': 'Price'
            },
            'series': [
                {
                    'name': 'K-Line',
                    'type': 'candlestick',
                    'data': candlestick_data
                },
                {
                    'name': 'Buy',
                    'type': 'scatter',
                    'symbol': 'triangle',
                    'symbolSize': 10,
                    'itemStyle': {'color': '#00ff00'},
                    'data': [[m['coord'][0], m['coord'][1]] for m in buy_markers]
                },
                {
                    'name': 'Sell',
                    'type': 'scatter',
                    'symbol': 'triangle',
                    'symbolRotate': 180,
                    'symbolSize': 10,
                    'itemStyle': {'color': '#ff0000'},
                    'data': [[m['coord'][0], m['coord'][1]] for m in sell_markers]
                }
            ]
        }

    def generate_llm_candlestick_chart_data(
        self,
        dates: List[str],
        ohlc_data: List[List[float]],
        action_records: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Generate candlestick chart data for LLM backtest with action markers.

        Args:
            dates: List of date strings
            ohlc_data: List of [open, close, low, high] lists
            action_records: List of action records from session.action_records

        Returns:
            Chart data dictionary for ECharts
        """
        buy_markers = []
        sell_markers = []

        for record in action_records:
            step_idx = record.get("step", 0) - 1  # 转为0-indexed
            if step_idx < 0 or step_idx >= len(ohlc_data):
                continue

            price = record.get("price") or ohlc_data[step_idx][1]
            action_type = record.get("action_type", "hold")

            if action_type == "buy":
                buy_markers.append([step_idx, price])
            elif action_type == "sell":
                sell_markers.append([step_idx, price])

        return {
            'type': 'candlestick',
            'title': 'LLM Trading Decisions',
            'xAxis': {
                'data': dates
            },
            'yAxis': {
                'name': 'Price'
            },
            'series': [
                {
                    'name': 'K-Line',
                    'type': 'candlestick',
                    'data': ohlc_data
                },
                {
                    'name': 'Buy',
                    'type': 'scatter',
                    'symbol': 'triangle',
                    'symbolSize': 12,
                    'itemStyle': {'color': '#00ff00'},
                    'data': buy_markers
                },
                {
                    'name': 'Sell',
                    'type': 'scatter',
                    'symbol': 'triangle',
                    'symbolRotate': 180,
                    'symbolSize': 12,
                    'itemStyle': {'color': '#ff0000'},
                    'data': sell_markers
                }
            ]
        }
    
    def generate_reward_chart_data(
        self,
        df: pd.DataFrame,
        reward_col: str = 'reward'
    ) -> Dict[str, Any]:
        """
        Generate reward curve chart data.
        
        Args:
            df: DataFrame with reward data
            reward_col: Reward column name
            
        Returns:
            Chart data dictionary
        """
        rewards = df[reward_col].tolist()
        cumulative_rewards = df[reward_col].cumsum().tolist()
        
        return {
            'type': 'line',
            'title': 'Reward Analysis',
            'xAxis': {
                'name': 'Step',
                'data': list(range(len(rewards)))
            },
            'yAxis': {
                'name': 'Reward'
            },
            'series': [
                {
                    'name': 'Reward',
                    'type': 'line',
                    'data': rewards,
                    'lineStyle': {'width': 1, 'opacity': 0.5}
                },
                {
                    'name': 'Cumulative Reward',
                    'type': 'line',
                    'data': cumulative_rewards,
                    'lineStyle': {'width': 2}
                }
            ]
        }
    
    def generate_win_rate_chart_data(
        self,
        win_rate_df: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Generate win rate analysis chart data.
        
        Args:
            win_rate_df: DataFrame with win rate data by segment
            
        Returns:
            Chart data dictionary
        """
        segments = list(range(len(win_rate_df)))
        
        return {
            'type': 'line',
            'title': 'Win Rate Analysis',
            'xAxis': {
                'name': 'Segment',
                'data': segments
            },
            'yAxis': {
                'name': 'Win Rate (%)'
            },
            'series': [
                {
                    'name': 'Overall Win Rate',
                    'type': 'line',
                    'data': win_rate_df['winRate'].tolist(),
                    'lineStyle': {'color': '#3366cc', 'width': 2}
                },
                {
                    'name': 'Buy Win Rate',
                    'type': 'line',
                    'data': win_rate_df['buyWinRate'].tolist(),
                    'lineStyle': {'color': '#00cc00', 'width': 1, 'opacity': 0.6}
                },
                {
                    'name': 'Sell Win Rate',
                    'type': 'line',
                    'data': win_rate_df['sellWinRate'].tolist(),
                    'lineStyle': {'color': '#cc0000', 'width': 1, 'opacity': 0.6}
                }
            ]
        }
    
    def generate_training_loss_chart_data(
        self,
        metrics_history: List[Dict[str, float]]
    ) -> Dict[str, Any]:
        """
        Generate training loss chart data.
        
        Args:
            metrics_history: List of training metrics dictionaries
            
        Returns:
            Chart data dictionary
        """
        updates = list(range(len(metrics_history)))
        
        total_loss = [m.get('total_loss', 0) for m in metrics_history]
        policy_loss = [m.get('policy_loss', 0) for m in metrics_history]
        value_loss = [m.get('value_loss', 0) for m in metrics_history]
        
        return {
            'type': 'line',
            'title': 'Training Loss',
            'xAxis': {
                'name': 'Update',
                'data': updates
            },
            'yAxis': {
                'name': 'Loss'
            },
            'series': [
                {
                    'name': 'Total Loss',
                    'type': 'line',
                    'data': total_loss,
                    'lineStyle': {'width': 2}
                },
                {
                    'name': 'Policy Loss',
                    'type': 'line',
                    'data': policy_loss,
                    'lineStyle': {'width': 1, 'opacity': 0.7}
                },
                {
                    'name': 'Value Loss',
                    'type': 'line',
                    'data': value_loss,
                    'lineStyle': {'width': 1, 'opacity': 0.7}
                }
            ]
        }
    
    def generate_action_distribution_chart(
        self,
        df: pd.DataFrame,
        action_col: str = 'action'
    ) -> Dict[str, Any]:
        """
        Generate action distribution pie chart.
        
        Args:
            df: DataFrame with action data
            action_col: Action column name
            
        Returns:
            Chart data dictionary
        """
        actions = df[action_col]
        
        # Categorize actions
        hold_count = (actions == 0).sum()
        buy_count = ((actions >= 1) & (actions <= 10)).sum()
        sell_count = ((actions >= 11) & (actions <= 20)).sum()
        
        return {
            'type': 'pie',
            'title': 'Action Distribution',
            'series': [{
                'name': 'Actions',
                'type': 'pie',
                'data': [
                    {'name': 'Hold', 'value': int(hold_count)},
                    {'name': 'Buy', 'value': int(buy_count)},
                    {'name': 'Sell', 'value': int(sell_count)}
                ]
            }]
        }
    
    def save_chart_data(
        self,
        chart_data: Dict[str, Any],
        filename: str
    ) -> str:
        """
        Save chart data to JSON file.
        
        Args:
            chart_data: Chart data dictionary
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        filepath = os.path.join(self.output_dir, f"{filename}.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(chart_data, f, indent=2)
        return filepath


def generate_html_report(
    df: pd.DataFrame,
    output_path: str,
    title: str = "Trading Report"
) -> None:
    """
    Generate interactive HTML report using Plotly.
    
    Args:
        df: DataFrame with trading data
        output_path: Path to save HTML file
        title: Report title
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("Plotly not installed. Skipping HTML report generation.")
        return
    
    # Create subplots
    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=['Asset Value', 'K-Line with Actions', 'Reward'],
        row_heights=[0.3, 0.4, 0.3],
        vertical_spacing=0.1
    )
    
    # Asset chart
    if 'asset' in df.columns:
        fig.add_trace(
            go.Scatter(x=df.index, y=df['asset'], name='Asset', line=dict(color='blue')),
            row=1, col=1
        )
    
    # Candlestick chart
    ohlc_cols = ['开盘', '最高', '最低', '收盘']
    if all(col in df.columns for col in ohlc_cols):
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df['开盘'],
                high=df['最高'],
                low=df['最低'],
                close=df['收盘'],
                name='K-Line'
            ),
            row=2, col=1
        )
    
    # Reward chart
    if 'reward' in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df['reward'].cumsum(),
                name='Cumulative Reward',
                line=dict(color='green')
            ),
            row=3, col=1
        )
    
    fig.update_layout(
        title=title,
        height=900,
        showlegend=True
    )
    
    fig.write_html(output_path)
    print(f"Report saved to {output_path}")


if __name__ == "__main__":
    # Test chart generator
    generator = ChartGenerator("./test_charts")
    
    # Create sample data
    dates = pd.date_range('2024-01-01', periods=100)
    sample_df = pd.DataFrame({
        'date': dates,
        '开盘': np.random.randn(100).cumsum() + 100,
        '收盘': np.random.randn(100).cumsum() + 100,
        '最高': np.random.randn(100).cumsum() + 102,
        '最低': np.random.randn(100).cumsum() + 98,
        'asset': np.random.randn(100).cumsum() + 100000,
        'reward': np.random.randn(100) * 100,
        'action': np.random.randint(0, 21, 100)
    })
    
    # Generate charts
    asset_chart = generator.generate_asset_chart_data(sample_df)
    print(f"Asset chart: {asset_chart['title']}")
    
    candle_chart = generator.generate_candlestick_chart_data(sample_df)
    print(f"Candlestick chart: {candle_chart['title']}")
    
    action_dist = generator.generate_action_distribution_chart(sample_df)
    print(f"Action distribution: {action_dist['title']}")
