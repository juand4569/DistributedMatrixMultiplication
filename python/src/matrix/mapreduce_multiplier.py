"""
MapReduce-based distributed matrix multiplication using multiprocessing
"""

import numpy as np
from multiprocessing import Pool, cpu_count
from typing import List, Tuple, Dict
from benchmark.performance_metrics import PerformanceMetrics


class MapReduceMultiplier:
    """
    Distributed matrix multiplication using MapReduce pattern
    Each worker process handles computation of matrix blocks
    """
    
    def __init__(self, num_workers: int = None, block_size: int = 100):
        """
        Initialize MapReduce multiplier
        
        Args:
            num_workers: Number of worker processes (default: CPU count)
            block_size: Size of matrix blocks for distribution
        """
        self.num_workers = num_workers or cpu_count()
        self.block_size = block_size
        self.metrics = PerformanceMetrics()
    
    def multiply(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """
        Multiply two matrices using MapReduce pattern
        
        Args:
            A: First matrix (NxN)
            B: Second matrix (NxN)
            
        Returns:
            Result matrix C = A × B
        """
        if A.shape != B.shape:
            raise ValueError("Matrices must have the same dimensions")
        
        n = A.shape[0]
        
        # MAP PHASE: Distribute computation tasks
        self.metrics.start_timer('map_phase')
        tasks = self._create_tasks(A, B, n)
        print(f"Created {len(tasks)} computation tasks")
        
        # Execute tasks in parallel using process pool
        print(f"Starting {self.num_workers} worker processes...")
        with Pool(processes=self.num_workers) as pool:
            results = pool.map(self._map_function, tasks)
        
        self.metrics.stop_timer('map_phase')
        print(f"✓ Map phase completed in {self.metrics.get_time('map_phase'):.0f} ms")
        
        # REDUCE PHASE: Combine results
        self.metrics.start_timer('reduce_phase')
        C = self._reduce_function(results, n)
        self.metrics.stop_timer('reduce_phase')
        print(f"✓ Reduce phase completed in {self.metrics.get_time('reduce_phase'):.0f} ms")
        
        return C
    
    def _create_tasks(self, A: np.ndarray, B: np.ndarray, n: int) -> List[Dict]:
        """
        Create computation tasks for the map phase
        Each task computes one block of the result matrix
        
        Returns:
            List of task dictionaries containing block information
        """
        tasks = []
        num_blocks = (n + self.block_size - 1) // self.block_size
        
        for i in range(num_blocks):
            for j in range(num_blocks):
                # Calculate block boundaries
                row_start = i * self.block_size
                row_end = min(row_start + self.block_size, n)
                col_start = j * self.block_size
                col_end = min(col_start + self.block_size, n)
                
                task = {
                    'row_block': i,
                    'col_block': j,
                    'row_start': row_start,
                    'row_end': row_end,
                    'col_start': col_start,
                    'col_end': col_end,
                    'A': A,  # Full matrix (will be sliced in worker)
                    'B': B,  # Full matrix (will be sliced in worker)
                    'n': n,
                    'num_blocks': num_blocks,
                    'block_size': self.block_size  # Pass block_size to worker
                }
                tasks.append(task)
        
        return tasks
    
    @staticmethod
    def _map_function(task: Dict) -> Tuple[int, int, np.ndarray]:
        """
        Map function: compute one block of the result matrix
        
        Uses manual loops for matrices ≤2000 to demonstrate distributed overhead,
        NumPy for larger matrices to keep runtime reasonable.
        """
        i = task['row_block']
        j = task['col_block']
        row_start = task['row_start']
        row_end = task['row_end']
        col_start = task['col_start']
        col_end = task['col_end']
        A = task['A']
        B = task['B']
        num_blocks = task['num_blocks']
        n = task['n']
        block_size = task.get('block_size', 100)
        
        result_block = np.zeros((row_end - row_start, col_end - col_start))
        
        # Use manual loops for smaller matrices, NumPy for large ones
        use_manual = (n <= 2000)  # Triple loop for ≤2000, NumPy for >2000
        
        for k in range(num_blocks):
            k_start = k * block_size
            k_end = min(k_start + block_size, n)
            
            A_block = A[row_start:row_end, k_start:k_end]
            B_block = B[k_start:k_end, col_start:col_end]
            
            if use_manual:
                # Manual triple-loop (slower but shows overhead)
                temp = np.zeros((A_block.shape[0], B_block.shape[1]))
                for row_idx in range(A_block.shape[0]):
                    for col_idx in range(B_block.shape[1]):
                        for k_idx in range(A_block.shape[1]):
                            temp[row_idx, col_idx] += A_block[row_idx, k_idx] * B_block[k_idx, col_idx]
                result_block += temp
            else:
                # NumPy optimized (for large matrices)
                result_block += np.matmul(A_block, B_block)
        
        return (i, j, result_block)
    
    @staticmethod
    def _reduce_function(results: List[Tuple[int, int, np.ndarray]], n: int) -> np.ndarray:
        """
        Reduce function: combine all computed blocks into final result matrix
        
        Args:
            results: List of (row_block, col_block, computed_block) tuples
            n: Size of result matrix
            
        Returns:
            Complete result matrix
        """
        C = np.zeros((n, n))
        
        # Place each computed block in the result matrix
        for row_block, col_block, block in results:
            rows, cols = block.shape
            row_start = row_block * rows
            col_start = col_block * cols
            C[row_start:row_start + rows, col_start:col_start + cols] = block
        
        return C
    
    def get_metrics(self) -> PerformanceMetrics:
        """Get performance metrics"""
        return self.metrics


class NaiveMapReduceMultiplier:
    """
    Simpler MapReduce implementation that distributes row-wise computation
    Each worker computes several rows of the result matrix
    """
    
    def __init__(self, num_workers: int = None):
        self.num_workers = num_workers or cpu_count()
        self.metrics = PerformanceMetrics()
    
    def multiply(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Multiply matrices by distributing rows to workers"""
        n = A.shape[0]
        
        # MAP: Create tasks (each task computes several rows)
        self.metrics.start_timer('map_phase')
        rows_per_worker = (n + self.num_workers - 1) // self.num_workers
        tasks = []
        
        for i in range(self.num_workers):
            start_row = i * rows_per_worker
            end_row = min(start_row + rows_per_worker, n)
            if start_row < n:
                tasks.append((A[start_row:end_row, :], B, start_row, end_row))
        
        # Execute in parallel
        with Pool(processes=self.num_workers) as pool:
            results = pool.starmap(self._compute_rows, tasks)
        
        self.metrics.stop_timer('map_phase')
        
        # REDUCE: Combine results
        self.metrics.start_timer('reduce_phase')
        C = np.zeros((n, n))
        for start_row, partial_result in results:
            end_row = start_row + partial_result.shape[0]
            C[start_row:end_row, :] = partial_result
        self.metrics.stop_timer('reduce_phase')
        
        return C
    
    @staticmethod
    def _compute_rows(A_rows: np.ndarray, B: np.ndarray, 
                     start_row: int, end_row: int) -> Tuple[int, np.ndarray]:
        """Compute several rows of the result matrix"""
        result = np.matmul(A_rows, B)
        return (start_row, result)