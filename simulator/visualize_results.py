import matplotlib.pyplot as plt
import numpy as np

def plot_results():
    # Data provided by user
    data = {
      "particle_counts": [500, 1000, 2000, 5000, 10000],
      "cpu_times": [1.521, 3.260, 7.893, 31.446, None],
      "gpu_times": [0.193, 0.243, 0.332, 1.554, 6.413],
      "steps": 500
    }
    
    N = data["particle_counts"]
    cpu = data["cpu_times"]
    gpu = data["gpu_times"]
    
    plt.figure(figsize=(10, 6))
    
    # Filter out None values for CPU
    valid_cpu_indices = [i for i, t in enumerate(cpu) if t is not None]
    valid_cpu_N = [N[i] for i in valid_cpu_indices]
    valid_cpu_times = [cpu[i] for i in valid_cpu_indices]
    
    if valid_cpu_times:
        plt.plot(valid_cpu_N, valid_cpu_times, 'o-', label='CPU (Numba)', linewidth=2, markersize=8)
        
    plt.plot(N, gpu, 's-', label='GPU (JAX)', linewidth=2, markersize=8)
    
    plt.xlabel('Number of Particles', fontsize=12)
    plt.ylabel(f'Time for {data["steps"]} steps (s)', fontsize=12)
    plt.title('Hourglass Simulation Performance: CPU vs GPU', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.xscale('log')
    
    # Add speedup annotation
    if valid_cpu_times:
        # Compare at N=5000
        idx = 3 # Index for 5000
        speedup = cpu[idx] / gpu[idx]
        plt.annotate(f'{speedup:.1f}x Speedup', 
                     xy=(N[idx], gpu[idx]), 
                     xytext=(N[idx], gpu[idx]/5),
                     arrowprops=dict(facecolor='black', shrink=0.05),
                     fontsize=10, ha='center')
    
    output_file = '../output/benchmark_plot.png'
    plt.savefig(output_file, dpi=150)
    print(f"Plot saved to {output_file}")

if __name__ == "__main__":
    plot_results()
