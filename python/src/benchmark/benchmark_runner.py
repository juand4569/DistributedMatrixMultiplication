"""
Comprehensive benchmark suite for Python MapReduce matrix multiplication
"""

import time
import csv
from typing import List, Tuple, Dict
from pathlib import Path
from matrix.generator import MatrixGenerator
from matrix.mapreduce_multiplier import MapReduceMultiplier
from benchmark.performance_metrics import PerformanceMetrics


class BenchmarkResult:
    """Store results from a single benchmark run"""
    
    def __init__(self, matrix_size: int, num_workers: int, block_size: int,
                 gen_time: float, map_time: float, reduce_time: float, 
                 total_time: float):
        self.matrix_size = matrix_size
        self.num_workers = num_workers
        self.block_size = block_size
        self.gen_time = gen_time
        self.map_time = map_time
        self.reduce_time = reduce_time
        self.total_time = total_time
        self.time_per_element = total_time / (matrix_size * matrix_size)
        self.overhead = map_time + reduce_time
        self.overhead_percent = (self.overhead / total_time * 100) if total_time > 0 else 0
    
    def to_csv_row(self) -> List:
        """Convert to CSV row"""
        return [
            self.matrix_size,
            self.num_workers,
            self.block_size,
            f"{self.gen_time:.2f}",
            f"{self.map_time:.2f}",
            f"{self.reduce_time:.2f}",
            f"{self.total_time:.2f}",
            f"{self.time_per_element:.6f}",
            f"{self.overhead:.2f}",
            f"{self.overhead_percent:.2f}"
        ]
    
    def print_summary(self) -> None:
        """Print brief summary"""
        print(f"  ✓ Total: {self.total_time:.0f} ms | "
              f"Map: {self.map_time:.0f} ms | "
              f"Reduce: {self.reduce_time:.0f} ms | "
              f"Overhead: {self.overhead_percent:.1f}%")


class BenchmarkRunner:
    """Run comprehensive benchmark suite"""
    
    # Test configurations
    MATRIX_SIZES = [100, 500, 1000]
    NUM_WORKERS = [2, 4, 6, 8]
    BLOCK_SIZES = [50, 100, 200]
    
    RESULTS_FILE = "benchmark_results_python.csv"
    
    def __init__(self):
        self.results: List[BenchmarkResult] = []
    
    def run(self) -> None:
        """Execute full benchmark suite"""
        self._print_header()
        
        total_tests = len(self.MATRIX_SIZES) * len(self.NUM_WORKERS) * len(self.BLOCK_SIZES)
        current_test = 0
        
        print(f"\nRunning {total_tests} benchmark tests...")
        print("This will take approximately 15-30 minutes.\n")
        
        for size in self.MATRIX_SIZES:
            for workers in self.NUM_WORKERS:
                for block_size in self.BLOCK_SIZES:
                    current_test += 1
                    print(f"\n[Test {current_test}/{total_tests}] "
                          f"Matrix: {size}x{size}, Workers: {workers}, Block: {block_size}x{block_size}")
                    print("─" * 70)
                    
                    result = self._run_single_benchmark(size, workers, block_size)
                    if result:
                        self.results.append(result)
                        result.print_summary()
                    
                    # Pause between tests
                    time.sleep(1)
        
        # Save and analyze results
        self._save_results()
        self._print_summary()
    
    def _run_single_benchmark(self, size: int, workers: int, 
                            block_size: int) -> BenchmarkResult:
        """Run a single benchmark test"""
        try:
            metrics = PerformanceMetrics()
            
            # Generate matrices
            metrics.start_timer('generation')
            matrix_a = MatrixGenerator.generate_random(size)
            matrix_b = MatrixGenerator.generate_random(size)
            metrics.stop_timer('generation')
            
            # Create multiplier
            multiplier = MapReduceMultiplier(workers, block_size)
            
            # Multiply
            metrics.start_timer('multiplication')
            result = multiplier.multiply(matrix_a, matrix_b)
            metrics.stop_timer('multiplication')
            
            # Extract metrics
            gen_time = metrics.get_time('generation')
            map_time = multiplier.metrics.get_time('map_phase')
            reduce_time = multiplier.metrics.get_time('reduce_phase')
            total_time = metrics.get_time('multiplication')
            
            return BenchmarkResult(
                size, workers, block_size,
                gen_time, map_time, reduce_time, total_time
            )
            
        except Exception as e:
            print(f"  ✗ Benchmark failed: {e}")
            return None
    
    def _save_results(self) -> None:
        """Save results to CSV file"""
        filepath = Path(self.RESULTS_FILE)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Write header
            writer.writerow([
                'MatrixSize', 'NumWorkers', 'BlockSize',
                'GenerationTime_ms', 'MapTime_ms', 'ReduceTime_ms',
                'TotalTime_ms', 'TimePerElement_ms',
                'Overhead_ms', 'OverheadPercent'
            ])
            
            # Write data
            for result in self.results:
                writer.writerow(result.to_csv_row())
        
        print(f"\n✓ Results saved to {self.RESULTS_FILE}")
    
    def _print_header(self) -> None:
        """Print benchmark header"""
        print("╔══════════════════════════════════════════════════════════════════╗")
        print("║       PYTHON MAPREDUCE MATRIX MULTIPLICATION BENCHMARK           ║")
        print("║                  Big Data Course - ULPGC                         ║")
        print("╚══════════════════════════════════════════════════════════════════╝")
        print()
        print("Test Configuration:")
        print(f"  • Matrix sizes: {self.MATRIX_SIZES}")
        print(f"  • Worker counts: {self.NUM_WORKERS}")
        print(f"  • Block sizes: {self.BLOCK_SIZES}")
        print(f"  • Total combinations: {len(self.MATRIX_SIZES) * len(self.NUM_WORKERS) * len(self.BLOCK_SIZES)}")
    
    def _print_summary(self) -> None:
        """Print benchmark summary"""
        print("\n" + "═" * 70)
        print("                         BENCHMARK SUMMARY")
        print("═" * 70)
        
        print(f"\nTotal tests completed: {len(self.results)}")
        
        if not self.results:
            print("No results to analyze")
            return
        
        # Find best configurations
        fastest = min(self.results, key=lambda r: r.total_time)
        most_efficient = min(self.results, key=lambda r: r.time_per_element)
        lowest_overhead = min(self.results, key=lambda r: r.overhead_percent)
        
        print("\n🏆 Best Performers:")
        print("─" * 70)
        print(f"Fastest Overall: {fastest.matrix_size}x{fastest.matrix_size} "
              f"with {fastest.num_workers} workers, block {fastest.block_size} "
              f"→ {fastest.total_time:.0f} ms")
        
        print(f"Most Efficient: {most_efficient.matrix_size}x{most_efficient.matrix_size} "
              f"with {most_efficient.num_workers} workers, block {most_efficient.block_size} "
              f"→ {most_efficient.time_per_element:.6f} ms/element")
        
        print(f"Lowest Overhead: {lowest_overhead.matrix_size}x{lowest_overhead.matrix_size} "
              f"with {lowest_overhead.num_workers} workers, block {lowest_overhead.block_size} "
              f"→ {lowest_overhead.overhead_percent:.1f}%")
        
        # Scalability analysis
        print("\n📊 Scalability Analysis:")
        print("─" * 70)
        
        for size in self.MATRIX_SIZES:
            size_results = [r for r in self.results if r.matrix_size == size]
            if len(size_results) >= 2:
                baseline = min(size_results, key=lambda r: r.num_workers)
                best = min(size_results, key=lambda r: r.total_time)
                speedup = baseline.total_time / best.total_time
                
                print(f"  {size}x{size}: Best speedup {speedup:.2f}x "
                      f"with {best.num_workers} workers")


def main():
    """Main entry point for benchmark"""
    runner = BenchmarkRunner()
    
    try:
        runner.run()
        print("\n✓ Benchmark completed successfully!")
        print(f"Results saved to: {runner.RESULTS_FILE}")
        print("\nTo analyze results, run:")
        print("  python scripts/analyze_results.py")
        
    except KeyboardInterrupt:
        print("\n\n✗ Benchmark interrupted by user")
    except Exception as e:
        print(f"\n✗ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()