package com.bigdata.matrix;

import com.bigdata.task.BlockMultiplicationTask;
import com.bigdata.util.PerformanceMetrics;
import com.hazelcast.core.HazelcastInstance;
import com.hazelcast.core.IExecutorService;
import com.hazelcast.map.IMap;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Future;

/**
 * Distributed matrix multiplication using Hazelcast
 */
public class DistributedMatrixMultiplier {

    private final HazelcastInstance hazelcast;
    private final int blockSize;
    private final PerformanceMetrics metrics;

    public DistributedMatrixMultiplier(HazelcastInstance hazelcast, int blockSize) {
        this.hazelcast = hazelcast;
        this.blockSize = blockSize;
        this.metrics = new PerformanceMetrics();
    }

    /**
     * Multiply two matrices using distributed computation
     */
    public Matrix multiply(Matrix a, Matrix b) {
        if (a.getSize() != b.getSize()) {
            throw new IllegalArgumentException("Matrices must have the same size");
        }

        int size = a.getSize();
        Matrix result = new Matrix(size);

        // Phase 1: Distribute data
        metrics.startTimer("distribution");
        IMap<String, MatrixBlock> blockStore = distributeMatrices(a, b);
        metrics.stopTimer("distribution");

        System.out.printf("✓ Distributed %d blocks to cluster%n", blockStore.size());

        // Phase 2: Execute computation
        metrics.startTimer("computation");
        List<MatrixBlock> resultBlocks = executeDistributedComputation(a, b);
        metrics.stopTimer("computation");

        System.out.printf("✓ Completed %d computation tasks%n", resultBlocks.size());

        // Phase 3: Collect results
        metrics.startTimer("collection");
        assembleResult(result, resultBlocks);
        blockStore.clear();
        metrics.stopTimer("collection");

        System.out.println("✓ Results assembled");

        return result;
    }

    /**
     * Distribute matrix blocks to Hazelcast cluster
     */
    private IMap<String, MatrixBlock> distributeMatrices(Matrix a, Matrix b) {
        IMap<String, MatrixBlock> blockStore = hazelcast.getMap("matrix-blocks");
        blockStore.clear();

        int numBlocks = a.getNumBlocks(blockSize);
        System.out.printf("Dividing matrices into %d blocks (%dx%d each)...%n",
                numBlocks * numBlocks, blockSize, blockSize);

        for (int i = 0; i < numBlocks; i++) {
            for (int j = 0; j < numBlocks; j++) {
                MatrixBlock blockA = a.extractBlock(i, j, blockSize);
                MatrixBlock blockB = b.extractBlock(i, j, blockSize);

                blockStore.put(getBlockKey("A", i, j), blockA);
                blockStore.put(getBlockKey("B", i, j), blockB);
            }
        }

        return blockStore;
    }

    /**
     * Execute distributed computation using Hazelcast executor service
     */
    private List<MatrixBlock> executeDistributedComputation(Matrix a, Matrix b) {
        IExecutorService executor = hazelcast.getExecutorService("matrix-executor");
        List<Future<MatrixBlock>> futures = new ArrayList<>();

        int numBlocks = a.getNumBlocks(blockSize);
        int totalTasks = numBlocks * numBlocks;

        System.out.printf("Submitting %d computation tasks...%n", totalTasks);

        // Submit multiplication tasks for each result block
        for (int i = 0; i < numBlocks; i++) {
            for (int j = 0; j < numBlocks; j++) {
                BlockMultiplicationTask task = new BlockMultiplicationTask(
                        i, j, numBlocks, blockSize, a.getSize()
                );
                futures.add(executor.submit(task));
            }
        }

        // Collect results with progress indicator
        List<MatrixBlock> results = new ArrayList<>();
        int completed = 0;

        System.out.print("Computing: [");
        int progressWidth = 50;

        for (Future<MatrixBlock> future : futures) {
            try {
                results.add(future.get());
                completed++;

                // Update progress bar
                int progress = (completed * progressWidth) / totalTasks;
                System.out.print("\rComputing: [");
                for (int i = 0; i < progressWidth; i++) {
                    System.out.print(i < progress ? "=" : " ");
                }
                System.out.printf("] %d/%d", completed, totalTasks);

            } catch (Exception e) {
                throw new RuntimeException("Error during computation", e);
            }
        }
        System.out.println();

        return results;
    }

    /**
     * Assemble final result matrix from computed blocks
     */
    private void assembleResult(Matrix result, List<MatrixBlock> blocks) {
        for (MatrixBlock block : blocks) {
            result.placeBlock(block, blockSize);
        }
    }

    /**
     * Generate a unique key for matrix blocks
     */
    private String getBlockKey(String matrixName, int row, int col) {
        return String.format("%s_%d_%d", matrixName, row, col);
    }

    public PerformanceMetrics getMetrics() {
        return metrics;
    }
}