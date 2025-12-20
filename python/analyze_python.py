import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('csvs/benchmark_results_python.csv')
print(f"✓ Cargados {len(df)} resultados Python")

# Gráfico 1: Tiempo vs Tamaño
plt.figure(figsize=(10, 6))
for workers in sorted(df['NumWorkers'].unique()):
    data = df[df['NumWorkers'] == workers].groupby('MatrixSize')['TotalTime_ms'].mean()
    plt.plot(data.index, data.values/1000, marker='o', label=f'{workers} workers', linewidth=2)
plt.xlabel('Matrix Size')
plt.ylabel('Time (seconds)')
plt.title('Python MapReduce: Execution Time')
plt.legend()
plt.grid(True, alpha=0.3)
plt.yscale('log')
plt.xscale('log')
plt.tight_layout()
plt.savefig('python_time_vs_size.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ python_time_vs_size.png")

# Gráfico 2: Speedup
plt.figure(figsize=(10, 6))
for size in [500, 1000]:
    data = df[df['MatrixSize'] == size].groupby('NumWorkers')['TotalTime_ms'].mean()
    if len(data) > 0:
        baseline = data.iloc[0]
        speedup = baseline / data
        plt.plot(data.index, speedup, marker='o', label=f'{size}x{size}', linewidth=2)
plt.plot([2, 8], [1, 4], 'k--', label='Ideal', alpha=0.5)
plt.xlabel('Workers')
plt.ylabel('Speedup')
plt.title('Python MapReduce: Speedup')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('python_speedup.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ python_speedup.png")

# Gráfico 3: Comparación directa
plt.figure(figsize=(10, 6))
for size in [500, 1000]:
    data = df[df['MatrixSize'] == size].groupby('NumWorkers')['TotalTime_ms'].mean()
    if len(data) > 0:
        baseline = data.iloc[0]
        eff = (baseline / data / data.index) * 100
        plt.plot(data.index, eff, marker='s', label=f'{size}x{size}', linewidth=2)
plt.axhline(100, color='k', linestyle='--', alpha=0.5)
plt.xlabel('Workers')
plt.ylabel('Efficiency (%)')
plt.title('Python MapReduce: Parallel Efficiency')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('python_efficiency.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ python_efficiency.png")

print("\n📊 Speedup Analysis:")
for size in [500, 1000]:
    data = df[df['MatrixSize'] == size].groupby('NumWorkers')['TotalTime_ms'].mean()
    if len(data) > 0:
        baseline = data.iloc[0]
        print(f"\n{size}x{size}:")
        for workers, time in data.items():
            speedup = baseline / time
            print(f"  {workers} workers: {speedup:.2f}x")