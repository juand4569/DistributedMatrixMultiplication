package com.bigdata.matrix;

import java.io.Serializable;

/**
 * Represents a block (submatrix) of a larger matrix
 * Used for distributed computation
 */
public class MatrixBlock implements Serializable {
    private static final long serialVersionUID = 1L;

    private final int rowBlock;
    private final int colBlock;
    private final double[][] data;

    public MatrixBlock(int rowBlock, int colBlock, double[][] data) {
        this.rowBlock = rowBlock;
        this.colBlock = colBlock;
        this.data = data;
    }

    public int getRowBlock() {
        return rowBlock;
    }

    public int getColBlock() {
        return colBlock;
    }

    public double[][] getData() {
        return data;
    }

    public int getRows() {
        return data.length;
    }

    public int getCols() {
        return data[0].length;
    }

    /**
     * Multiply this block with another and add to result
     * Used in: result += this * other
     */
    public void multiplyAndAdd(MatrixBlock other, double[][] result) {
        if (this.getCols() != other.getRows()) {
            throw new IllegalArgumentException(
                    "Invalid dimensions for matrix multiplication");
        }

        for (int i = 0; i < result.length; i++) {
            for (int j = 0; j < result[0].length; j++) {
                for (int k = 0; k < this.data[0].length && k < other.data.length; k++) {
                    result[i][j] += this.data[i][k] * other.data[k][j];
                }
            }
        }
    }

    @Override
    public String toString() {
        return String.format("MatrixBlock[%d,%d](%dx%d)",
                rowBlock, colBlock, getRows(), getCols());
    }
}