package com.bigdata.config;

import com.hazelcast.config.Config;
import com.hazelcast.config.ExecutorConfig;
import com.hazelcast.config.MapConfig;
import com.hazelcast.core.Hazelcast;
import com.hazelcast.core.HazelcastInstance;

import java.util.ArrayList;
import java.util.List;

/**
 * Configuration for Hazelcast cluster
 * Creates multiple members on the same machine to simulate distributed environment
 */
public class HazelcastConfig {

    private static final String CLUSTER_NAME = "matrix-multiplication-cluster";
    private static final int BASE_PORT = 5701;

    /**
     * Create a Hazelcast cluster with specified number of members
     */
    public static List<HazelcastInstance> createCluster(int numMembers) {
        List<HazelcastInstance> members = new ArrayList<>();

        System.out.println("\n=== Creating Hazelcast Cluster ===");
        System.out.printf("Starting %d members...%n", numMembers);

        for (int i = 0; i < numMembers; i++) {
            Config config = createMemberConfig(i);
            HazelcastInstance member = Hazelcast.newHazelcastInstance(config);
            members.add(member);

            System.out.printf("  ✓ Member %d: %s%n",
                    (i + 1),
                    member.getCluster().getLocalMember().getAddress());
        }

        // Wait for cluster to form
        waitForCluster(members, numMembers);

        System.out.printf("✓ Cluster formed with %d members%n",
                members.get(0).getCluster().getMembers().size());

        return members;
    }

    /**
     * Create configuration for a single Hazelcast member
     */
    private static Config createMemberConfig(int memberIndex) {
        Config config = new Config();
        config.setClusterName(CLUSTER_NAME);

        // Set instance name
        config.setInstanceName("member-" + memberIndex);

        // Network configuration
        config.getNetworkConfig().setPort(BASE_PORT + memberIndex);
        config.getNetworkConfig().setPortAutoIncrement(false);

        // Join configuration - use TCP/IP on localhost
        config.getNetworkConfig()
                .getJoin()
                .getMulticastConfig()
                .setEnabled(false);

        config.getNetworkConfig()
                .getJoin()
                .getTcpIpConfig()
                .setEnabled(true)
                .addMember("127.0.0.1:" + BASE_PORT);

        // Configure distributed map for matrix blocks
        MapConfig mapConfig = new MapConfig("matrix-blocks");
        mapConfig.setBackupCount(1); // One backup for reliability
        mapConfig.setAsyncBackupCount(0);
        config.addMapConfig(mapConfig);

        // Configure executor service
        ExecutorConfig executorConfig = new ExecutorConfig("matrix-executor");
        executorConfig.setPoolSize(Runtime.getRuntime().availableProcessors());
        executorConfig.setQueueCapacity(1000);
        config.addExecutorConfig(executorConfig);

        // Performance settings
        config.setProperty("hazelcast.logging.type", "none");
        config.setProperty("hazelcast.phone.home.enabled", "false");
        config.setProperty("hazelcast.shutdownhook.enabled", "false");

        return config;
    }

    /**
     * Wait for all members to join the cluster
     */
    private static void waitForCluster(List<HazelcastInstance> members, int expectedSize) {
        if (members.isEmpty()) return;

        try {
            Thread.sleep(2000); // Give time for cluster to stabilize

            int attempts = 0;
            while (attempts < 10) {
                int clusterSize = members.get(0).getCluster().getMembers().size();
                if (clusterSize >= expectedSize) {
                    break;
                }
                Thread.sleep(500);
                attempts++;
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /**
     * Shutdown all members in the cluster
     */
    public static void shutdownCluster(List<HazelcastInstance> members) {
        System.out.println("Shutting down Hazelcast cluster...");

        for (int i = 0; i < members.size(); i++) {
            HazelcastInstance member = members.get(i);
            member.shutdown();
            System.out.printf("  ✓ Member %d shutdown%n", (i + 1));
        }

        System.out.println("✓ All members shutdown");
    }

    /**
     * Print cluster information
     */
    public static void printClusterInfo(HazelcastInstance instance) {
        System.out.println("\n=== Cluster Information ===");
        System.out.printf("Cluster Name: %s%n", instance.getConfig().getClusterName());
        System.out.printf("Cluster Size: %d members%n",
                instance.getCluster().getMembers().size());
        System.out.printf("Local Member: %s%n",
                instance.getCluster().getLocalMember().getAddress());

        System.out.println("\nAll Members:");
        instance.getCluster().getMembers().forEach(member ->
                System.out.printf("  • %s%n", member.getAddress())
        );
    }
}