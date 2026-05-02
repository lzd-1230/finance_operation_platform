"""
Training callbacks for monitoring and logging.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Callable, Optional
import json
import os
from datetime import datetime


class TrainingCallback(ABC):
    """Abstract base class for training callbacks."""
    
    @abstractmethod
    def on_training_start(self, config: Dict[str, Any]) -> None:
        """Called when training starts."""
        pass
    
    @abstractmethod
    def on_step(self, step: int, episode: int, info: Dict[str, Any]) -> None:
        """Called after each environment step."""
        pass
    
    @abstractmethod
    def on_update(self, update_count: int, metrics: Dict[str, float]) -> None:
        """Called after each policy update."""
        pass
    
    @abstractmethod
    def on_episode_end(self, episode: int, stats: Dict[str, Any]) -> None:
        """Called at the end of each episode."""
        pass
    
    @abstractmethod
    def on_training_end(self, final_stats: Dict[str, Any]) -> None:
        """Called when training ends."""
        pass


class LoggingCallback(TrainingCallback):
    """Callback for logging training progress to console and file."""
    
    def __init__(
        self,
        log_dir: str,
        log_interval: int = 100,
        verbose: bool = True
    ):
        """
        Initialize logging callback.
        
        Args:
            log_dir: Directory for log files
            log_interval: Steps between console logs
            verbose: Whether to print to console
        """
        self.log_dir = log_dir
        self.log_interval = log_interval
        self.verbose = verbose
        self.log_file = None
        self.metrics_history: List[Dict[str, Any]] = []
        
        os.makedirs(log_dir, exist_ok=True)
    
    def on_training_start(self, config: Dict[str, Any]) -> None:
        """Initialize log file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(self.log_dir, f"training_{timestamp}.log")
        self.log_file = open(log_path, 'w', encoding='utf-8')
        
        self.log_file.write(f"Training started at {timestamp}\n")
        self.log_file.write(f"Configuration: {json.dumps(config, indent=2)}\n")
        self.log_file.write("=" * 50 + "\n")
        
        if self.verbose:
            print(f"Training started. Logging to {log_path}")
    
    def on_step(self, step: int, episode: int, info: Dict[str, Any]) -> None:
        """Log step information."""
        if step % self.log_interval == 0:
            if self.verbose:
                print(f"Episode {episode}, Step {step}: "
                      f"Asset={info.get('asset', 0):.2f}, "
                      f"Reward={info.get('reward', 0):.4f}")
    
    def on_update(self, update_count: int, metrics: Dict[str, float]) -> None:
        """Log update metrics."""
        self.metrics_history.append({
            'update': update_count,
            'timestamp': datetime.now().isoformat(),
            **metrics
        })
        
        if self.log_file:
            self.log_file.write(
                f"Update {update_count}: "
                f"Loss={metrics.get('total_loss', 0):.6f}, "
                f"Policy Loss={metrics.get('policy_loss', 0):.6f}, "
                f"Value Loss={metrics.get('value_loss', 0):.6f}\n"
            )
            self.log_file.flush()
        
        if self.verbose:
            print(f"Update {update_count}: Total Loss={metrics.get('total_loss', 0):.6f}")
    
    def on_episode_end(self, episode: int, stats: Dict[str, Any]) -> None:
        """Log episode summary."""
        if self.log_file:
            self.log_file.write(
                f"\nEpisode {episode} completed:\n"
                f"  Total Steps: {stats.get('total_steps', 0)}\n"
                f"  Total Reward: {stats.get('total_reward', 0):.2f}\n"
                f"  Final Asset: {stats.get('final_asset', 0):.2f}\n"
            )
            self.log_file.flush()
        
        if self.verbose:
            print(f"\n{'='*50}")
            print(f"Episode {episode} completed")
            print(f"Total Reward: {stats.get('total_reward', 0):.2f}")
            print(f"Final Asset: {stats.get('final_asset', 0):.2f}")
            print(f"{'='*50}\n")
    
    def on_training_end(self, final_stats: Dict[str, Any]) -> None:
        """Save final metrics and close log file."""
        # Save metrics history
        metrics_path = os.path.join(self.log_dir, "metrics_history.json")
        with open(metrics_path, 'w') as f:
            json.dump(self.metrics_history, f, indent=2)
        
        if self.log_file:
            self.log_file.write("\n" + "=" * 50 + "\n")
            self.log_file.write(f"Training completed\n")
            self.log_file.write(f"Final Stats: {json.dumps(final_stats, indent=2)}\n")
            self.log_file.close()
        
        if self.verbose:
            print(f"Training completed. Metrics saved to {metrics_path}")


class WebSocketCallback(TrainingCallback):
    """Callback for sending real-time updates via WebSocket."""
    
    def __init__(self, send_func: Callable[[Dict[str, Any]], None]):
        """
        Initialize WebSocket callback.
        
        Args:
            send_func: Function to send messages via WebSocket
        """
        self.send = send_func
        self.step_buffer: List[Dict[str, Any]] = []
        self.buffer_size = 10  # Send updates every N steps
    
    def on_training_start(self, config: Dict[str, Any]) -> None:
        """Send training start notification."""
        self.send({
            'type': 'training_start',
            'timestamp': datetime.now().isoformat(),
            'config': config
        })
    
    def on_step(self, step: int, episode: int, info: Dict[str, Any]) -> None:
        """Buffer step data and send periodically."""
        self.step_buffer.append({
            'step': step,
            'episode': episode,
            'asset': info.get('asset', 0),
            'reward': info.get('reward', 0),
            'balance': info.get('balance', 0),
            'stock_owned': info.get('stock_owned', 0),
            'action': info.get('action', 0)
        })
        
        if len(self.step_buffer) >= self.buffer_size:
            self.send({
                'type': 'step_batch',
                'data': self.step_buffer
            })
            self.step_buffer = []
    
    def on_update(self, update_count: int, metrics: Dict[str, float]) -> None:
        """Send update metrics."""
        self.send({
            'type': 'update',
            'update_count': update_count,
            'timestamp': datetime.now().isoformat(),
            **metrics
        })
    
    def on_episode_end(self, episode: int, stats: Dict[str, Any]) -> None:
        """Send episode completion notification."""
        self.send({
            'type': 'episode_end',
            'episode': episode,
            **stats
        })
    
    def on_training_end(self, final_stats: Dict[str, Any]) -> None:
        """Send training completion notification."""
        # Flush remaining step buffer
        if self.step_buffer:
            self.send({
                'type': 'step_batch',
                'data': self.step_buffer
            })
            self.step_buffer = []
        
        self.send({
            'type': 'training_end',
            'timestamp': datetime.now().isoformat(),
            **final_stats
        })


class CSVCallback(TrainingCallback):
    """Callback for saving training data to CSV."""
    
    def __init__(self, save_path: str, save_interval: int = 100):
        """
        Initialize CSV callback.
        
        Args:
            save_path: Path to save CSV file
            save_interval: Steps between saves
        """
        self.save_path = save_path
        self.save_interval = save_interval
        self.data: List[Dict[str, Any]] = []
    
    def on_training_start(self, config: Dict[str, Any]) -> None:
        self.data = []
    
    def on_step(self, step: int, episode: int, info: Dict[str, Any]) -> None:
        self.data.append({
            'step': step,
            'episode': episode,
            **info
        })
        
        if step % self.save_interval == 0:
            self._save()
    
    def on_update(self, update_count: int, metrics: Dict[str, float]) -> None:
        pass
    
    def on_episode_end(self, episode: int, stats: Dict[str, Any]) -> None:
        self._save()
    
    def on_training_end(self, final_stats: Dict[str, Any]) -> None:
        self._save()
    
    def _save(self) -> None:
        """Save data to CSV."""
        if self.data:
            import pandas as pd
            df = pd.DataFrame(self.data)
            df.to_csv(self.save_path, index=False)


class CompositeCallback(TrainingCallback):
    """Combines multiple callbacks into one."""
    
    def __init__(self, callbacks: List[TrainingCallback]):
        self.callbacks = callbacks
    
    def add(self, callback: TrainingCallback) -> None:
        self.callbacks.append(callback)
    
    def on_training_start(self, config: Dict[str, Any]) -> None:
        for cb in self.callbacks:
            cb.on_training_start(config)
    
    def on_step(self, step: int, episode: int, info: Dict[str, Any]) -> None:
        for cb in self.callbacks:
            cb.on_step(step, episode, info)
    
    def on_update(self, update_count: int, metrics: Dict[str, float]) -> None:
        for cb in self.callbacks:
            cb.on_update(update_count, metrics)
    
    def on_episode_end(self, episode: int, stats: Dict[str, Any]) -> None:
        for cb in self.callbacks:
            cb.on_episode_end(episode, stats)
    
    def on_training_end(self, final_stats: Dict[str, Any]) -> None:
        for cb in self.callbacks:
            cb.on_training_end(final_stats)
