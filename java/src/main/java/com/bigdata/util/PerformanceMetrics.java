package com.bigdata.util;

import java.util.HashMap;
import java.util.Map;

/**
 * Utility class for tracking performance metrics
 */
public class PerformanceMetrics {

    private final Map<String, Long> startTimes;
    private final Map<String, Long> elapsedTimes;

    public PerformanceMetrics() {
        this.startTimes = new HashMap<>();
        this.elapsedTimes = new HashMap<>();
    }

    /**
     * Start timing a named operation
     */
    public void startTimer(String name) {
        startTimes.put(name, System.currentTimeMillis());
    }

    /**
     * Stop timing a named operation and record elapsed time
     */
    public void stopTimer(String name) {
        Long startTime = startTimes.get(name);
        if (startTime == null) {
            throw new IllegalStateException("Timer '" + name + "' was never started");
        }

        long elapsed = System.currentTimeMillis() - startTime;
        elapsedTimes.put(name, elapsed);
        startTimes.remove(name);
    }

    /**
     * Get elapsed time for a named operation
     */
    public long getElapsedTime(String name) {
        Long elapsed = elapsedTimes.get(name);
        return elapsed != null ? elapsed : 0;
    }

    /**
     * Check if a timer is currently running
     */
    public boolean isTimerRunning(String name) {
        return startTimes.containsKey(name);
    }

    /**
     * Reset all metrics
     */
    public void reset() {
        startTimes.clear();
        elapsedTimes.clear();
    }

    /**
     * Get all recorded metrics
     */
    public Map<String, Long> getAllMetrics() {
        return new HashMap<>(elapsedTimes);
    }

    /**
     * Print all metrics in a formatted table
     */
    public void printMetrics() {
        System.out.println("\n=== Performance Metrics ===");
        System.out.println("┌─────────────────────────────┬─────────────┐");
        System.out.println("│ Operation                   │ Time (ms)   │");
        System.out.println("├─────────────────────────────┼─────────────┤");

        elapsedTimes.forEach((name, time) -> {
            System.out.printf("│ %-27s │ %,11d │%n", name, time);
        });

        System.out.println("└─────────────────────────────┴─────────────┘");
    }

    /**
     * Calculate percentage of total time for a given operation
     */
    public double getPercentage(String name, String totalName) {
        long time = getElapsedTime(name);
        long total = getElapsedTime(totalName);

        if (total == 0) return 0.0;
        return (time * 100.0) / total;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        sb.append("PerformanceMetrics{");

        elapsedTimes.forEach((name, time) ->
                sb.append(String.format("%s=%dms, ", name, time))
        );

        if (sb.length() > 20) {
            sb.setLength(sb.length() - 2); // Remove trailing ", "
        }

        sb.append("}");
        return sb.toString();
    }
}