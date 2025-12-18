package com.bigdata.matrix;

import java.util.Random;

/**
 * Utility class for generating matrices
 */
public class MatrixGenerator {

    private static final Random random = new Random(42); // Fixed seed for reproducibility

    /**
     * Generate a random matrix with values between 0 and 10
     */
    public static Matrix generateRandom(int size) {
        Matrix matrix = new Matrix(size);

        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                matrix.set(i, j, random.nextDouble() * 10);
            }
        }

        return matrix;
    }

    /**
     * Generate an identity matrix
     */
    public static Matrix generateIdentity(int size) {
        Matrix matrix = new Matrix(size);

        for (int i = 0; i < size; i++) {
            matrix.set(i, i, 1.0);
        }

        return matrix;
    }

    /**
     * Generate a matrix with all elements set to a constant value
     */
    public static Matrix generateConstant(int size, double value) {
        Matrix matrix = new Matrix(size);

        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                matrix.set(i, j, value);
            }
        }

        return matrix;
    }

    /**
     * Generate a sparse matrix with given sparsity level
     * @param size Matrix size
     * @param sparsity Percentage of zero elements (0.0 to 1.0)
     */
    public static Matrix generateSparse(int size, double sparsity) {
        if (sparsity < 0.0 || sparsity > 1.0) {
            throw new IllegalArgumentException("Sparsity must be between 0 and 1");
        }

        Matrix matrix = new Matrix(size);

        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                if (random.nextDouble() > sparsity) {
                    matrix.set(i, j, random.nextDouble() * 10);
                }
            }
        }

        return matrix;
    }
}