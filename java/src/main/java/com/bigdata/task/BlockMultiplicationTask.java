package com.bigdata.task;

import com.bigdata.matrix.MatrixBlock;
import com.hazelcast.core.Hazelcast;
import com.hazelcast.core.HazelcastInstance;
import com.hazelcast.map.IMap;

import java.io.Serializable;
import java.util.concurrent.Callable;

/**
 * Distributed task for computing one block of the result matrix
 * C[i,j] = sum(A[i,k] * B[k,j]) for all k
 */
public class BlockMultiplicationTask implements Callable<MatrixBlock>, Serializable {
    private static final long serialVersionUID = 1L;

    private final int rowBlock;
    private final int colBlock;
    private final int numBlocks;
    private final int blockSize;
    private final int matrixSize;

    public BlockMultiplicationTask(int rowBlock, int colBlock, int numBlocks,
                                   int blockSize, int matrixSize) {
        this.rowBlock = rowBlock;
        this.colBlock = colBlock;
        this.numBlocks = numBlocks;
        this.blockSize = blockSize;
        this.matrixSize = matrixSize;
    }

    @Override
    public MatrixBlock call() throws Exception {
        // Get Hazelcast instance (this runs on a member)
        HazelcastInstance hz = Hazelcast.getAllHazelcastInstances()
                .iterator()
                .next();

        // Access distributed map
        IMap<String, MatrixBlock> blockStore = hz.getMap("matrix-blocks");

        // Calculate dimensions of result block
        int blockRows = Math.min(blockSize, matrixSize - rowBlock * blockSize);
        int blockCols = Math.min(blockSize, matrixSize - colBlock * blockSize);
        double[][] result = new double[blockRows][blockCols];

        // Compute: C[i,j] = sum(A[i,k] * B[k,j]) for all k
        for (int k = 0; k < numBlocks; k++) {
            MatrixBlock blockA = blockStore.get(getBlockKey("A", rowBlock, k));
            MatrixBlock blockB = blockStore.get(getBlockKey("B", k, colBlock));

            if (blockA != null && blockB != null) {
                blockA.multiplyAndAdd(blockB, result);
            }
        }

        return new MatrixBlock(rowBlock, colBlock, result);
    }

    private String getBlockKey(String matrixName, int row, int col) {
        return String.format("%s_%d_%d", matrixName, row, col);
    }

    @Override
    public String toString() {
        return String.format("BlockMultiplicationTask[%d,%d]", rowBlock, colBlock);
    }
}