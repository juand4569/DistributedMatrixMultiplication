package com.bigdata;

import com.bigdata.config.HazelcastConfig;
import com.bigdata.matrix.DistributedMatrixMultiplier;
import com.bigdata.matrix.Matrix;
import com.bigdata.matrix.MatrixGenerator;
import com.bigdata.util.PerformanceMetrics;
import com.hazelcast.core.HazelcastInstance;

import java.util.List;

/**
 * Main class for Distributed Matrix Multiplication
 * Big Data Course - ULPGC
 */
public class Main {

    public static void main(String[] args) {
        if (args.length < 1) {
            printUsage();
            System.exit(1);
        }

        int matrixSize = Integer.parseInt(args[0]);
        int numMembers = args.length > 1 ? Integer.parseInt(args[1]) : 4;
        int blockSize = args.length > 2 ? Integer.parseInt(args[2]) : 100;

        printHeader(matrixSize, numMembers, blockSize);

        List<HazelcastInstance> cluster = null;

        try {
            // Create Hazelcast cluster
            cluster = HazelcastConfig.createCluster(numMembers);
            HazelcastInstance coordinator = cluster.get(0);

            // Initialize performance tracker
            PerformanceMetrics metrics = new PerformanceMetrics();

            // Generate matrices
            System.out.println("\n=== Phase 1: Matrix Generation ===");
            metrics.startTimer("generation");
            Matrix matrixA = MatrixGenerator.generateRandom(matrixSize);
            Matrix matrixB = MatrixGenerator.generateRandom(matrixSize);
            metrics.stopTimer("generation");

            System.out.printf("✓ Matrices generated in %d ms%n",
                    metrics.getElapsedTime("generation"));

            // Create multiplier
            DistributedMatrixMultiplier multiplier =
                    new DistributedMatrixMultiplier(coordinator, blockSize);

            // Perform multiplication
            System.out.println("\n=== Phase 2: Distributed Multiplication ===");
            metrics.startTimer("multiplication");
            Matrix result = multiplier.multiply(matrixA, matrixB);
            metrics.stopTimer("multiplication");

            // Display results
            printResults(matrixSize, metrics, multiplier.getMetrics());

            // Validate result (optional, for small matrices)
            if (matrixSize <= 100) {
                System.out.println("\n=== Validation ===");
                validateResult(matrixA, matrixB, result);
            }

        } catch (Exception e) {
            System.err.println("Error during execution: " + e.getMessage());
            e.printStackTrace();
            System.exit(1);
        } finally {
            // Cleanup
            if (cluster != null) {
                System.out.println("\n=== Cleanup ===");
                HazelcastConfig.shutdownCluster(cluster);
            }
        }

        System.out.println("\n✓ Execution completed successfully");
    }

    private static void printUsage() {
        System.out.println("Usage: java -jar distributed-matrix.jar <matrix_size> [num_members] [block_size]");
        System.out.println();
        System.out.println("Arguments:");
        System.out.println("  matrix_size  - Size of square matrices (required)");
        System.out.println("  num_members  - Number of Hazelcast members (default: 4)");
        System.out.println("  block_size   - Size of matrix blocks (default: 100)");
        System.out.println();
        System.out.println("Examples:");
        System.out.println("  java -jar distributed-matrix.jar 1000");
        System.out.println("  java -jar distributed-matrix.jar 2000 8");
        System.out.println("  java -jar distributed-matrix.jar 5000 8 200");
    }

    private static void printHeader(int matrixSize, int numMembers, int blockSize) {
        System.out.println("╔════════════════════════════════════════════════════════╗");
        System.out.println("║   Distributed Matrix Multiplication - Hazelcast       ║");
        System.out.println("║   Big Data Course - ULPGC                              ║");
        System.out.println("╚════════════════════════════════════════════════════════╝");
        System.out.println();
        System.out.println("Configuration:");
        System.out.printf("  • Matrix Size: %dx%d%n", matrixSize, matrixSize);
        System.out.printf("  • Hazelcast Members: %d (simulated nodes)%n", numMembers);
        System.out.printf("  • Block Size: %dx%d%n", blockSize, blockSize);
        System.out.println();
    }

    private static void printResults(int matrixSize, PerformanceMetrics mainMetrics,
                                     PerformanceMetrics multiplierMetrics) {
        long totalTime = mainMetrics.getElapsedTime("multiplication");
        long distributionTime = multiplierMetrics.getElapsedTime("distribution");
        long computationTime = multiplierMetrics.getElapsedTime("computation");
        long collectionTime = multiplierMetrics.getElapsedTime("collection");

        System.out.println("\n╔════════════════════════════════════════════════════════╗");
        System.out.println("║                    RESULTS                             ║");
        System.out.println("╚════════════════════════════════════════════════════════╝");
        System.out.println();
        System.out.println("Time Breakdown:");
        System.out.printf("  • Matrix Generation:     %6d ms%n",
                mainMetrics.getElapsedTime("generation"));
        System.out.printf("  • Data Distribution:     %6d ms%n", distributionTime);
        System.out.printf("  • Computation:           %6d ms%n", computationTime);
        System.out.printf("  • Result Collection:     %6d ms%n", collectionTime);
        System.out.println("  " + "─".repeat(35));
        System.out.printf("  • Total Multiplication:  %6d ms%n", totalTime);
        System.out.println();

        double timePerElement = totalTime / (double)(matrixSize * matrixSize);
        System.out.printf("Performance Metrics:%n");
        System.out.printf("  • Time per element:      %.6f ms%n", timePerElement);
        System.out.printf("  • Elements per second:   %.2f M/s%n",
                (matrixSize * matrixSize) / (totalTime / 1000.0) / 1_000_000);

        // Overhead analysis
        long overhead = distributionTime + collectionTime;
        double overheadPercent = (overhead * 100.0) / totalTime;
        System.out.println();
        System.out.printf("Overhead Analysis:%n");
        System.out.printf("  • Communication overhead: %d ms (%.1f%%)%n",
                overhead, overheadPercent);
        System.out.printf("  • Computation portion:    %d ms (%.1f%%)%n",
                computationTime, (computationTime * 100.0) / totalTime);
    }

    private static void validateResult(Matrix a, Matrix b, Matrix result) {
        System.out.println("Performing sequential multiplication for validation...");
        long startVal = System.currentTimeMillis();
        Matrix expected = naiveMultiply(a, b);
        long endVal = System.currentTimeMillis();

        boolean valid = matricesEqual(expected, result);
        System.out.printf("Validation: %s (checked in %d ms)%n",
                valid ? "✓ PASSED" : "✗ FAILED", (endVal - startVal));
    }

    private static Matrix naiveMultiply(Matrix a, Matrix b) {
        int n = a.getSize();
        double[][] result = new double[n][n];

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {
                    result[i][j] += a.get(i, k) * b.get(k, j);
                }
            }
        }

        return new Matrix(result);
    }

    private static boolean matricesEqual(Matrix a, Matrix b) {
        if (a.getSize() != b.getSize()) return false;

        int n = a.getSize();
        double epsilon = 1e-6;

        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (Math.abs(a.get(i, j) - b.get(i, j)) > epsilon) {
                    return false;
                }
            }
        }
        return true;
    }
}