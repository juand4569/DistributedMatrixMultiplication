"""
Unit tests for matrix operations
"""

import unittest
import numpy as np
from matrix.generator import MatrixGenerator
from matrix.mapreduce_multiplier import MapReduceMultiplier, NaiveMapReduceMultiplier


class TestMatrixGenerator(unittest.TestCase):
    """Test matrix generation functions"""
    
    def test_random_matrix_shape(self):
        """Test random matrix has correct shape"""
        size = 10
        matrix = MatrixGenerator.generate_random(size)
        self.assertEqual(matrix.shape, (size, size))
    
    def test_random_matrix_reproducibility(self):
        """Test random matrices are reproducible with same seed"""
        matrix1 = MatrixGenerator.generate_random(10, seed=42)
        matrix2 = MatrixGenerator.generate_random(10, seed=42)
        np.testing.assert_array_equal(matrix1, matrix2)
    
    def test_identity_matrix(self):
        """Test identity matrix generation"""
        size = 5
        matrix = MatrixGenerator.generate_identity(size)
        expected = np.eye(size)
        np.testing.assert_array_equal(matrix, expected)
    
    def test_constant_matrix(self):
        """Test constant matrix generation"""
        size = 5
        value = 3.14
        matrix = MatrixGenerator.generate_constant(size, value)
        self.assertTrue(np.all(matrix == value))
    
    def test_sparse_matrix_sparsity(self):
        """Test sparse matrix has correct sparsity level"""
        size = 100
        sparsity = 0.9
        matrix = MatrixGenerator.generate_sparse(size, sparsity, seed=42)
        
        # Count zeros
        num_zeros = np.sum(matrix == 0)
        actual_sparsity = num_zeros / (size * size)
        
        # Allow 10% tolerance
        self.assertAlmostEqual(actual_sparsity, sparsity, delta=0.1)


class TestMapReduceMultiplier(unittest.TestCase):
    """Test MapReduce matrix multiplication"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.small_size = 10
        self.medium_size = 100
    
    def test_small_matrix_multiplication(self):
        """Test multiplication with small matrices"""
        A = MatrixGenerator.generate_random(self.small_size, seed=42)
        B = MatrixGenerator.generate_random(self.small_size, seed=43)
        
        multiplier = MapReduceMultiplier(num_workers=2, block_size=5)
        result = multiplier.multiply(A, B)
        
        expected = np.matmul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-5)
    
    def test_identity_multiplication(self):
        """Test multiplication with identity matrix"""
        A = MatrixGenerator.generate_random(self.small_size)
        I = MatrixGenerator.generate_identity(self.small_size)
        
        multiplier = MapReduceMultiplier(num_workers=2)
        result = multiplier.multiply(A, I)
        
        np.testing.assert_allclose(result, A, rtol=1e-5)
    
    def test_different_block_sizes(self):
        """Test with different block sizes"""
        A = MatrixGenerator.generate_random(50)
        B = MatrixGenerator.generate_random(50)
        expected = np.matmul(A, B)
        
        for block_size in [10, 25, 50]:
            multiplier = MapReduceMultiplier(num_workers=2, block_size=block_size)
            result = multiplier.multiply(A, B)
            np.testing.assert_allclose(result, expected, rtol=1e-5)
    
    def test_different_worker_counts(self):
        """Test with different numbers of workers"""
        A = MatrixGenerator.generate_random(50)
        B = MatrixGenerator.generate_random(50)
        expected = np.matmul(A, B)
        
        for workers in [1, 2, 4, 8]:
            multiplier = MapReduceMultiplier(num_workers=workers, block_size=25)
            result = multiplier.multiply(A, B)
            np.testing.assert_allclose(result, expected, rtol=1e-5)
    
    def test_mismatched_dimensions_raises_error(self):
        """Test that mismatched dimensions raise an error"""
        A = np.random.rand(10, 10)
        B = np.random.rand(20, 20)
        
        multiplier = MapReduceMultiplier()
        with self.assertRaises(ValueError):
            multiplier.multiply(A, B)


class TestNaiveMapReduceMultiplier(unittest.TestCase):
    """Test naive row-wise MapReduce implementation"""
    
    def test_small_matrix(self):
        """Test naive multiplier with small matrix"""
        A = MatrixGenerator.generate_random(20)
        B = MatrixGenerator.generate_random(20)
        
        multiplier = NaiveMapReduceMultiplier(num_workers=2)
        result = multiplier.multiply(A, B)
        
        expected = np.matmul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-5)
    
    def test_medium_matrix(self):
        """Test naive multiplier with medium matrix"""
        A = MatrixGenerator.generate_random(100)
        B = MatrixGenerator.generate_random(100)
        
        multiplier = NaiveMapReduceMultiplier(num_workers=4)
        result = multiplier.multiply(A, B)
        
        expected = np.matmul(A, B)
        np.testing.assert_allclose(result, expected, rtol=1e-5)


class TestPerformanceMetrics(unittest.TestCase):
    """Test performance metrics tracking"""
    
    def test_timer_basic(self):
        """Test basic timer functionality"""
        from benchmark.performance_metrics import PerformanceMetrics
        import time
        
        metrics = PerformanceMetrics()
        metrics.start_timer('test')
        time.sleep(0.1)
        metrics.stop_timer('test')
        
        elapsed = metrics.get_time('test')
        self.assertGreater(elapsed, 90)  # At least 90ms
        self.assertLess(elapsed, 200)    # Less than 200ms
    
    def test_multiple_timers(self):
        """Test multiple concurrent timers"""
        from benchmark.performance_metrics import PerformanceMetrics
        
        metrics = PerformanceMetrics()
        metrics.start_timer('operation1')
        metrics.start_timer('operation2')
        metrics.stop_timer('operation1')
        metrics.stop_timer('operation2')
        
        self.assertGreater(metrics.get_time('operation1'), 0)
        self.assertGreater(metrics.get_time('operation2'), 0)
    
    def test_timer_not_started_raises_error(self):
        """Test that stopping non-existent timer raises error"""
        from benchmark.performance_metrics import PerformanceMetrics
        
        metrics = PerformanceMetrics()
        with self.assertRaises(ValueError):
            metrics.stop_timer('nonexistent')


if __name__ == '__main__':
    unittest.main()