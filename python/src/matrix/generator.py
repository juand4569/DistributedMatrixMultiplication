"""
Matrix generator utilities
"""

import numpy as np
from typing import Tuple


class MatrixGenerator:
    """Utility class for generating test matrices"""
    
    @staticmethod
    def generate_random(size: int, seed: int = 42) -> np.ndarray:
        """
        Generate a random matrix with values between 0 and 10
        
        Args:
            size: Size of the square matrix
            seed: Random seed for reproducibility
            
        Returns:
            NxN numpy array with random values
        """
        np.random.seed(seed)
        return np.random.rand(size, size) * 10
    
    @staticmethod
    def generate_identity(size: int) -> np.ndarray:
        """
        Generate an identity matrix
        
        Args:
            size: Size of the square matrix
            
        Returns:
            NxN identity matrix
        """
        return np.eye(size)
    
    @staticmethod
    def generate_constant(size: int, value: float = 1.0) -> np.ndarray:
        """
        Generate a matrix with all elements set to a constant value
        
        Args:
            size: Size of the square matrix
            value: Constant value for all elements
            
        Returns:
            NxN matrix filled with the constant value
        """
        return np.full((size, size), value)
    
    @staticmethod
    def generate_sparse(size: int, sparsity: float = 0.9, seed: int = 42) -> np.ndarray:
        """
        Generate a sparse matrix
        
        Args:
            size: Size of the square matrix
            sparsity: Percentage of zero elements (0.0 to 1.0)
            seed: Random seed for reproducibility
            
        Returns:
            NxN sparse matrix
        """
        if not 0.0 <= sparsity <= 1.0:
            raise ValueError("Sparsity must be between 0 and 1")
        
        np.random.seed(seed)
        matrix = np.random.rand(size, size) * 10
        
        # Create mask for zero elements
        mask = np.random.rand(size, size) < sparsity
        matrix[mask] = 0
        
        return matrix
    
    @staticmethod
    def generate_block_diagonal(size: int, block_size: int = 10) -> np.ndarray:
        """
        Generate a block diagonal matrix
        
        Args:
            size: Size of the square matrix
            block_size: Size of each diagonal block
            
        Returns:
            NxN block diagonal matrix
        """
        matrix = np.zeros((size, size))
        
        for i in range(0, size, block_size):
            end = min(i + block_size, size)
            block = np.random.rand(end - i, end - i) * 10
            matrix[i:end, i:end] = block
        
        return matrix