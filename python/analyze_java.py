import pandas as pd
import matplotlib.pyplot as plt

# Leer con comas decimales y punto como separador de miles
df = pd.read_csv('../java/benchmark_results.csv', sep=',', decimal=',', 
                 thousands=None, engine='python')

# Las columnas numéricas vienen mal - hay que limpiarlas
# El problema es que "0,022900" se lee como múltiples columnas

# Solución: leer como texto y arreglar manualmente
df = pd.read_csv('../java/benchmark_results.csv', dtype=str)

# Reconstruir columnas numéricas juntando las partes
rows = []
for idx, row in df.iterrows():
    # Los valores están divididos por comas
    values = list(row.values)
    new_row = {
        'MatrixSize': int(values[0]),
        'NumMembers': int(values[1]),
        'BlockSize': int(values[2]),
        'TotalTime_ms': float(values[7].replace(',', '.')),
        'OverheadPercent': float(values[-1].replace(',', '.'))
    }
    rows.append(new_row)

df = pd.DataFrame(rows)
print(f"✓ {len(df)} resultados procesados")

# Gráfico 1: Tiempo vs Tamaño
plt.figure(figsize=(10, 6))
for members in [2, 4, 6, 8]:
    data = df[df['NumMembers'] == members].groupby('MatrixSize')['TotalTime_ms'].mean()
    plt.plot(data.index, data.values/1000, marker='o', label=f'{members} members', linewidth=2)
plt.xlabel('Matrix Size')
plt.ylabel('Time (seconds)')
plt.title('Java Hazelcast: Execution Time')
plt.legend()
plt.grid(True, alpha=0.3)
plt.yscale('log')
plt.xscale('log')
plt.tight_layout()
plt.savefig('java_time_vs_size.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ java_time_vs_size.png")

# Gráfico 2: Speedup
plt.figure(figsize=(10, 6))
for size in [500, 1000, 2000]:
    data = df[df['MatrixSize'] == size].groupby('NumMembers')['TotalTime_ms'].mean()
    if len(data) > 0:
        baseline = data.values[0]  # Primer valor en lugar de iloc[0]
        speedup = baseline / data
        plt.plot(data.index, speedup, marker='o', label=f'{size}x{size}', linewidth=2)
plt.plot([2, 8], [1, 4], 'k--', label='Ideal', alpha=0.5)
plt.xlabel('Members')
plt.ylabel('Speedup')
plt.title('Java Hazelcast: Speedup')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('java_speedup.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ java_speedup.png")

# Análisis
print("\n📊 Speedup:")
for size in [500, 1000, 2000]:
    data = df[df['MatrixSize'] == size].groupby('NumMembers')['TotalTime_ms'].mean()
    if len(data) > 0:
        baseline = data.values[0]
        print(f"\n{size}x{size}:")
        for m, t in data.items():
            print(f"  {m} members: {baseline/t:.2f}x")