"""
Performance metrics tracking
"""

import time
from typing import Dict, Optional


class PerformanceMetrics:
    """Track and report performance metrics for benchmarking"""
    
    def __init__(self):
        self._start_times: Dict[str, float] = {}
        self._elapsed_times: Dict[str, float] = {}
    
    def start_timer(self, name: str) -> None:
        """Start timing an operation"""
        self._start_times[name] = time.time() * 1000  # Convert to milliseconds
    
    def stop_timer(self, name: str) -> None:
        """Stop timing an operation and record elapsed time"""
        if name not in self._start_times:
            raise ValueError(f"Timer '{name}' was never started")
        
        elapsed = (time.time() * 1000) - self._start_times[name]
        self._elapsed_times[name] = elapsed
        del self._start_times[name]
    
    def get_time(self, name: str) -> float:
        """
        Get elapsed time for a named operation
        
        Returns:
            Elapsed time in milliseconds, or 0 if not found
        """
        return self._elapsed_times.get(name, 0.0)
    
    def is_timer_running(self, name: str) -> bool:
        """Check if a timer is currently running"""
        return name in self._start_times
    
    def copy_from(self, other: 'PerformanceMetrics', name: str) -> None:
        """Copy a metric from another PerformanceMetrics instance"""
        if name in other._elapsed_times:
            self._elapsed_times[name] = other._elapsed_times[name]
    
    def reset(self) -> None:
        """Reset all metrics"""
        self._start_times.clear()
        self._elapsed_times.clear()
    
    def get_all_metrics(self) -> Dict[str, float]:
        """Get all recorded metrics"""
        return dict(self._elapsed_times)
    
    def get_percentage(self, name: str, total_name: str) -> float:
        """Calculate percentage of total time"""
        time_val = self.get_time(name)
        total = self.get_time(total_name)
        
        if total == 0:
            return 0.0
        return (time_val * 100.0) / total
    
    def print_summary(self, title: str = "Performance Metrics") -> None:
        """Print a formatted summary of all metrics"""
        print(f"\n{'='*60}")
        print(f"{title:^60}")
        print(f"{'='*60}")
        print(f"{'Operation':<30} {'Time (ms)':>15} {'Percentage':>12}")
        print(f"{'-'*60}")
        
        total = sum(self._elapsed_times.values())
        
        for name, time_val in self._elapsed_times.items():
            percentage = (time_val / total * 100) if total > 0 else 0
            print(f"{name:<30} {time_val:>15.2f} {percentage:>11.1f}%")
        
        print(f"{'-'*60}")
        print(f"{'TOTAL':<30} {total:>15.2f} {100.0:>11.1f}%")
        print(f"{'='*60}\n")
    
    def to_dict(self) -> Dict[str, float]:
        """Convert metrics to dictionary"""
        return self.get_all_metrics()
    
    def __str__(self) -> str:
        """String representation"""
        items = [f"{name}={time_val:.2f}ms" 
                for name, time_val in self._elapsed_times.items()]
        return f"PerformanceMetrics({', '.join(items)})"
    
    def __repr__(self) -> str:
        return self.__str__()