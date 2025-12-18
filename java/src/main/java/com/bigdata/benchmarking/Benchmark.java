package com.bigdata.benchmarking;

import com.bigdata.config.HazelcastConfig;
import com.bigdata.matrix.DistributedMatrixMultiplier;
import com.bigdata.matrix.Matrix;
import com.bigdata.matrix.MatrixGenerator;
import com.hazelcast.core.HazelcastInstance;

import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.List;

/**
 * Comprehensive benchmark suite for distributed matrix multiplication
 */
public class Benchmark {

    private static final int[] MATRIX_SIZES = {100, 500, 1000, 2000, 5000};
    private static final int[] NUM_MEMBERS = {2, 4, 6, 8};
    private static final int[] BLOCK_SIZES = {50, 100, 200};
    private static final String RESULTS_FILE = "benchmark_results.csv";

    public static void main(String[] args) {
        printHeader();

        List<BenchmarkResult> results = new ArrayList<>();

        // Run benchmarks
        int totalTests = MATRIX_SIZES.length * NUM_MEMBERS.length * BLOCK_SIZES.length;
        int currentTest = 0;

        for (int size : MATRIX_SIZES) {
            for (int members : NUM_MEMBERS) {
                for (int blockSize : BLOCK_SIZES) {
                    currentTest++;
                    System.out.printf("%n[Test %d/%d] Matrix: %dx%d, Members: %d, Block: %dx%d%n",
                            currentTest, totalTests, size, size, members,
                            blockSize, blockSize);
                    System.out.println("─".repeat(70));

                    BenchmarkResult result = runSingleBenchmark(size, members, blockSize);
                    if (result != null) {
                        results.add(result);
                        result.print();
                    }

                    // Pause between tests
                    pause(3000);
                }
            }
        }

        // Save results
        saveResults(results);

        // Print summary
        printSummary(results);

        System.out.println("\n✓ Benchmark completed successfully!");
        System.out.println("Results saved to: " + RESULTS_FILE);
    }

    private static BenchmarkResult runSingleBenchmark(int matrixSize, int numMembers,
                                                      int blockSize) {
        List<HazelcastInstance> cluster = null;

        try {
            // Create cluster
            cluster = HazelcastConfig.createCluster(numMembers);
            HazelcastInstance coordinator = cluster.get(0);

            // Generate matrices
            long genStart = System.currentTimeMillis();
            Matrix matrixA = MatrixGenerator.generateRandom(matrixSize);
            Matrix matrixB = MatrixGenerator.generateRandom(matrixSize);
            long genTime = System.currentTimeMillis() - genStart;

            // Create multiplier and execute
            DistributedMatrixMultiplier multiplier =
                    new DistributedMatrixMultiplier(coordinator, blockSize);

            long multStart = System.currentTimeMillis();
            multiplier.multiply(matrixA, matrixB);
            long multTime = System.currentTimeMillis() - multStart;

            // Extract metrics
            long distributionTime = multiplier.getMetrics().getElapsedTime("distribution");
            long computationTime = multiplier.getMetrics().getElapsedTime("computation");
            long collectionTime = multiplier.getMetrics().getElapsedTime("collection");

            // Calculate derived metrics
            double timePerElement = multTime / (double)(matrixSize * matrixSize);
            long overhead = distributionTime + collectionTime;
            double overheadPercent = (overhead * 100.0) / multTime;

            return new BenchmarkResult(
                    matrixSize, numMembers, blockSize,
                    genTime, distributionTime, computationTime, collectionTime,
                    multTime, timePerElement, overhead, overheadPercent
            );

        } catch (Exception e) {
            System.err.println("✗ Benchmark failed: " + e.getMessage());
            e.printStackTrace();
            return null;
        } finally {
            if (cluster != null) {
                HazelcastConfig.shutdownCluster(cluster);
            }
        }
    }

    private static void saveResults(List<BenchmarkResult> results) {
        try (PrintWriter writer = new PrintWriter(new FileWriter(RESULTS_FILE))) {
            // Write header
            writer.println("MatrixSize,NumMembers,BlockSize,GenerationTime_ms," +
                    "DistributionTime_ms,ComputationTime_ms,CollectionTime_ms," +
                    "TotalTime_ms,TimePerElement_ms,Overhead_ms,OverheadPercent");

            // Write data
            for (BenchmarkResult result : results) {
                writer.println(result.toCsv());
            }

            System.out.println("\n✓ Results saved to " + RESULTS_FILE);

        } catch (IOException e) {
            System.err.println("Error saving results: " + e.getMessage());
        }
    }

    private static void printSummary(List<BenchmarkResult> results) {
        System.out.println("\n" + "═".repeat(70));
        System.out.println("                         BENCHMARK SUMMARY");
        System.out.println("═".repeat(70));

        System.out.printf("\nTotal tests run: %d%n", results.size());

        // Find best configurations
        BenchmarkResult fastest = results.stream()
                .min((a, b) -> Long.compare(a.totalTime, b.totalTime))
                .orElse(null);

        BenchmarkResult mostEfficient = results.stream()
                .min((a, b) -> Double.compare(a.timePerElement, b.timePerElement))
                .orElse(null);

        BenchmarkResult lowestOverhead = results.stream()
                .min((a, b) -> Double.compare(a.overheadPercent, b.overheadPercent))
                .orElse(null);

        System.out.println("\n🏆 Best Performers:");
        System.out.println("─".repeat(70));

        if (fastest != null) {
            System.out.printf("Fastest Overall: %dx%d with %d members, block %d → %d ms%n",
                    fastest.matrixSize, fastest.matrixSize, fastest.numMembers,
                    fastest.blockSize, fastest.totalTime);
        }

        if (mostEfficient != null) {
            System.out.printf("Most Efficient: %dx%d with %d members, block %d → %.6f ms/element%n",
                    mostEfficient.matrixSize, mostEfficient.matrixSize,
                    mostEfficient.numMembers, mostEfficient.blockSize,
                    mostEfficient.timePerElement);
        }

        if (lowestOverhead != null) {
            System.out.printf("Lowest Overhead: %dx%d with %d members, block %d → %.1f%%%n",
                    lowestOverhead.matrixSize, lowestOverhead.matrixSize,
                    lowestOverhead.numMembers, lowestOverhead.blockSize,
                    lowestOverhead.overheadPercent);
        }

        // Scalability analysis
        System.out.println("\n📊 Scalability Analysis:");
        System.out.println("─".repeat(70));

        for (int size : MATRIX_SIZES) {
            int finalSize = size;
            List<BenchmarkResult> sizeResults = results.stream()
                    .filter(r -> r.matrixSize == finalSize)
                    .toList();

            if (sizeResults.size() >= 2) {
                BenchmarkResult baseline = sizeResults.get(0);
                double bestSpeedup = 1.0;
                int bestMembers = baseline.numMembers;

                for (BenchmarkResult r : sizeResults) {
                    double speedup = (double) baseline.totalTime / r.totalTime;
                    if (speedup > bestSpeedup) {
                        bestSpeedup = speedup;
                        bestMembers = r.numMembers;
                    }
                }

                System.out.printf("  %dx%d: Best speedup %.2fx with %d members%n",
                        size, size, bestSpeedup, bestMembers);
            }
        }
    }

    private static void printHeader() {
        System.out.println("╔══════════════════════════════════════════════════════════════════╗");
        System.out.println("║       DISTRIBUTED MATRIX MULTIPLICATION BENCHMARK SUITE          ║");
        System.out.println("║                  Big Data Course - ULPGC                         ║");
        System.out.println("╚══════════════════════════════════════════════════════════════════╝");
        System.out.println();
        System.out.println("Test Configuration:");
        System.out.printf("  • Matrix sizes: ");
        for (int size : MATRIX_SIZES) System.out.printf("%d ", size);
        System.out.println();
        System.out.printf("  • Cluster sizes: ");
        for (int members : NUM_MEMBERS) System.out.printf("%d ", members);
        System.out.println();
        System.out.printf("  • Block sizes: ");
        for (int block : BLOCK_SIZES) System.out.printf("%d ", block);
        System.out.println("\n");
    }

    private static void pause(long millis) {
        try {
            Thread.sleep(millis);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /**
     * Inner class to store benchmark results
     */
    static class BenchmarkResult {
        final int matrixSize;
        final int numMembers;
        final int blockSize;
        final long generationTime;
        final long distributionTime;
        final long computationTime;
        final long collectionTime;
        final long totalTime;
        final double timePerElement;
        final long overhead;
        final double overheadPercent;

        BenchmarkResult(int matrixSize, int numMembers, int blockSize,
                        long generationTime, long distributionTime,
                        long computationTime, long collectionTime,
                        long totalTime, double timePerElement,
                        long overhead, double overheadPercent) {
            this.matrixSize = matrixSize;
            this.numMembers = numMembers;
            this.blockSize = blockSize;
            this.generationTime = generationTime;
            this.distributionTime = distributionTime;
            this.computationTime = computationTime;
            this.collectionTime = collectionTime;
            this.totalTime = totalTime;
            this.timePerElement = timePerElement;
            this.overhead = overhead;
            this.overheadPercent = overheadPercent;
        }

        String toCsv() {
            return String.format("%d,%d,%d,%d,%d,%d,%d,%d,%.6f,%d,%.2f",
                    matrixSize, numMembers, blockSize,
                    generationTime, distributionTime, computationTime,
                    collectionTime, totalTime, timePerElement,
                    overhead, overheadPercent);
        }

        void print() {
            System.out.printf("  ✓ Total: %d ms | Computation: %d ms | Overhead: %.1f%%%n",
                    totalTime, computationTime, overheadPercent);
        }
    }
}