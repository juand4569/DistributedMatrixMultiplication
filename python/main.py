"""
Main entry point for Python Distributed Matrix Multiplication
Using MapReduce pattern with multiprocessing
Big Data Course - ULPGC
"""

import argparse
import sys
from typing import Tuple
from src.matrix.generator import MatrixGenerator
from src.matrix.mapreduce_multiplier import MapReduceMultiplier
from src.benchmark.performance_metrics import PerformanceMetrics


def print_header(size: int, num_workers: int, block_size: int):
    """Print formatted header"""
    print("╔════════════════════════════════════════════════════════╗")
    print("║   Python MapReduce Matrix Multiplication              ║")
    print("║   Big Data Course - ULPGC                              ║")
    print("╚════════════════════════════════════════════════════════╝")
    print()
    print("Configuration:")
    print(f"  • Matrix Size: {size}x{size}")
    print(f"  • Workers (processes): {num_workers}")
    print(f"  • Block Size: {block_size}x{block_size}")
    print()


def print_results(size: int, metrics: PerformanceMetrics):
    """Print formatted results"""
    gen_time = metrics.get_time('generation')
    map_time = metrics.get_time('map_phase')
    reduce_time = metrics.get_time('reduce_phase')
    total_time = metrics.get_time('multiplication')
    
    print("\n╔════════════════════════════════════════════════════════╗")
    print("║                    RESULTS                             ║")
    print("╚════════════════════════════════════════════════════════╝")
    print()
    print("Time Breakdown:")
    print(f"  • Matrix Generation:     {gen_time:6.0f} ms")
    print(f"  • Map Phase:             {map_time:6.0f} ms")
    print(f"  • Reduce Phase:          {reduce_time:6.0f} ms")
    print("  " + "─" * 35)
    print(f"  • Total Multiplication:  {total_time:6.0f} ms")
    print()
    
    time_per_element = total_time / (size * size)
    elements_per_sec = (size * size) / (total_time / 1000.0) / 1_000_000
    
    print("Performance Metrics:")
    print(f"  • Time per element:      {time_per_element:.6f} ms")
    print(f"  • Elements per second:   {elements_per_sec:.2f} M/s")
    
    # Overhead analysis
    overhead = map_time + reduce_time
    overhead_percent = (overhead * 100.0) / total_time if total_time > 0 else 0
    computation_percent = 100.0 - overhead_percent
    
    print()
    print("MapReduce Analysis:")
    print(f"  • Map+Reduce overhead:   {overhead:.0f} ms ({overhead_percent:.1f}%)")
    print(f"  • Pure computation:      {total_time - overhead:.0f} ms ({computation_percent:.1f}%)")


def validate_result(expected, actual, size: int) -> bool:
    """Validate multiplication result"""
    import numpy as np
    
    if not np.allclose(expected, actual, rtol=1e-5, atol=1e-6):
        diff = np.abs(expected - actual)
        max_diff = np.max(diff)
        print(f"✗ VALIDATION FAILED: Maximum difference = {max_diff}")
        return False
    
    print("✓ VALIDATION PASSED")
    return True


def main():
    parser = argparse.ArgumentParser(
        description='Python MapReduce Matrix Multiplication',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py 1000                    # 1000x1000 matrix, 4 workers
  python main.py 2000 8                  # 2000x2000 matrix, 8 workers
  python main.py 5000 8 200              # 5000x5000 matrix, 8 workers, block 200x200
  python main.py 100 2 --validate        # With validation
        """
    )
    
    parser.add_argument('size', type=int, 
                       help='Size of square matrices')
    parser.add_argument('workers', type=int, nargs='?', default=4,
                       help='Number of worker processes (default: 4)')
    parser.add_argument('block_size', type=int, nargs='?', default=100,
                       help='Size of matrix blocks (default: 100)')
    parser.add_argument('--validate', action='store_true',
                       help='Validate result with sequential multiplication (slow for large matrices)')
    
    args = parser.parse_args()
    
    if args.size <= 0 or args.workers <= 0 or args.block_size <= 0:
        print("Error: All arguments must be positive integers")
        sys.exit(1)
    
    print_header(args.size, args.workers, args.block_size)
    
    try:
        # Initialize metrics
        metrics = PerformanceMetrics()
        
        # Generate matrices
        print("=== Phase 1: Matrix Generation ===")
        metrics.start_timer('generation')
        matrix_a = MatrixGenerator.generate_random(args.size)
        matrix_b = MatrixGenerator.generate_random(args.size)
        metrics.stop_timer('generation')
        print(f"✓ Matrices generated in {metrics.get_time('generation'):.0f} ms")
        
        # Create multiplier
        multiplier = MapReduceMultiplier(args.workers, args.block_size)
        
        # Perform multiplication
        print("\n=== Phase 2: MapReduce Multiplication ===")
        metrics.start_timer('multiplication')
        result = multiplier.multiply(matrix_a, matrix_b)
        metrics.stop_timer('multiplication')
        
        # Copy multiplier metrics
        metrics.copy_from(multiplier.metrics, 'map_phase')
        metrics.copy_from(multiplier.metrics, 'reduce_phase')
        
        print("✓ Multiplication completed")
        
        # Display results
        print_results(args.size, metrics)
        
        # Validate if requested
        if args.validate:
            if args.size > 500:
                print("\nWarning: Validation on large matrices is very slow!")
                response = input("Continue with validation? (y/n): ")
                if response.lower() != 'y':
                    print("Skipping validation")
                    return
            
            print("\n=== Validation ===")
            print("Computing expected result sequentially...")
            import numpy as np
            expected = np.matmul(matrix_a, matrix_b)
            validate_result(expected, result, args.size)
        
        print("\n✓ Execution completed successfully")
        
    except KeyboardInterrupt:
        print("\n\n✗ Execution interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Error during execution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()