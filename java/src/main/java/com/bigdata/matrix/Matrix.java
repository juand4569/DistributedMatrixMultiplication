package com.bigdata.matrix;

import java.io.Serializable;

/**
 * Represents a square matrix with utility methods
 */
public class Matrix implements Serializable {
    private static final long serialVersionUID = 1L;

    private final double[][] data;
    private final int size;

    public Matrix(int size) {
        this.size = size;
        this.data = new double[size][size];
    }

    public Matrix(double[][] data) {
        this.size = data.length;
        this.data = new double[size][size];
        for (int i = 0; i < size; i++) {
            System.arraycopy(data[i], 0, this.data[i], 0, size);
        }
    }

    public int getSize() {
        return size;
    }

    public double get(int row, int col) {
        return data[row][col];
    }

    public void set(int row, int col, double value) {
        data[row][col] = value;
    }

    public double[][] getData() {
        return data;
    }

    /**
     * Extract a block from the matrix
     */
    public MatrixBlock extractBlock(int rowBlock, int colBlock, int blockSize) {
        int startRow = rowBlock * blockSize;
        int startCol = colBlock * blockSize;
        int endRow = Math.min(startRow + blockSize, size);
        int endCol = Math.min(startCol + blockSize, size);

        double[][] block = new double[endRow - startRow][endCol - startCol];

        for (int i = 0; i < block.length; i++) {
            for (int j = 0; j < block[0].length; j++) {
                block[i][j] = data[startRow + i][startCol + j];
            }
        }

        return new MatrixBlock(rowBlock, colBlock, block);
    }

    /**
     * Place a block into the matrix
     */
    public void placeBlock(MatrixBlock block, int blockSize) {
        int startRow = block.getRowBlock() * blockSize;
        int startCol = block.getColBlock() * blockSize;
        double[][] blockData = block.getData();

        for (int i = 0; i < blockData.length; i++) {
            for (int j = 0; j < blockData[0].length; j++) {
                data[startRow + i][startCol + j] = blockData[i][j];
            }
        }
    }

    /**
     * Get number of blocks needed for given block size
     */
    public int getNumBlocks(int blockSize) {
        return (size + blockSize - 1) / blockSize;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append(String.format("Matrix[%dx%d]:%n", size, size));

        int displaySize = Math.min(5, size);
        for (int i = 0; i < displaySize; i++) {
            for (int j = 0; j < displaySize; j++) {
                sb.append(String.format("%8.2f ", data[i][j]));
            }
            if (size > displaySize) sb.append("...");
            sb.append("\n");
        }
        if (size > displaySize) {
            sb.append("...\n");
        }

        return sb.toString();
    }
}