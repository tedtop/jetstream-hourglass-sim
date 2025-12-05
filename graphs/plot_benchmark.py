import json
import matplotlib.pyplot as plt
import os

def plot_benchmark():
    # Load data
    with open('output/benchmark_results.json', 'r') as f:
        data = json.load(f)

    particle_counts = data['particle_counts']
    cpu_times = data['cpu_times']
    gpu_times = data['gpu_times']

    # Filter out None values for plotting
    cpu_counts = [c for c, t in zip(particle_counts, cpu_times) if t is not None]
    cpu_times_clean = [t for t in cpu_times if t is not None]

    gpu_counts = [c for c, t in zip(particle_counts, gpu_times) if t is not None]
    gpu_times_clean = [t for t in gpu_times if t is not None]

    plt.figure(figsize=(10, 6))
    
    if cpu_times_clean:
        plt.plot(cpu_counts, cpu_times_clean, marker='o', label='CPU')
    if gpu_times_clean:
        plt.plot(gpu_counts, gpu_times_clean, marker='s', label='GPU (JAX)')

    plt.title('Benchmark Results (Particle Radius: 0.04)')
    plt.xlabel('Number of Particles')
    plt.ylabel('Time (s)')
    plt.legend()
    plt.grid(True)

    # Disable scientific notation
    plt.ticklabel_format(style='plain', axis='both')

    # Save plot
    output_path = 'graphs/benchmark_results_0.04_particles.png'
    plt.savefig(output_path)
    print(f"Plot saved to {output_path}")

if __name__ == "__main__":
    plot_benchmark()
