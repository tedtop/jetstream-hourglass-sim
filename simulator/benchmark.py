import time
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from jax_granular_simulator import run_simulation as run_jax
from GranularHourglassSimulator import GranularHourglassSimulator

def run_cpu_benchmark(N, steps=100):
    """Run CPU benchmark using the original simulator"""
    print(f"Benchmarking CPU with {N} particles for {steps} steps...")
    
    # Initialize simulator
    sim = GranularHourglassSimulator(N=N, dt=0.005)
    sim.draw_hourglass()
    sim.initialize_random_falling_particles()
    
    start_time = time.time()
    
    # Run simulation
    for _ in range(steps):
        sim.step()
        
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"CPU: {duration:.4f}s ({steps/duration:.1f} steps/s)")
    return duration

def run_gpu_benchmark(N, steps=100):
    """Run GPU benchmark using JAX simulator"""
    print(f"Benchmarking GPU with {N} particles for {steps} steps...")
    
    # run_jax returns total duration
    # We run it once; it handles warmup internally if we structured it right,
    # but actually my run_jax includes compilation time in the print but maybe not the return?
    # Let's check run_jax implementation.
    # It prints "Compilation complete" then starts timer.
    # So the returned duration is pure execution time (post-compilation).
    
    duration = run_jax(N=N, steps=steps, output_file=None)
    
    print(f"GPU: {duration:.4f}s ({steps/duration:.1f} steps/s)")
    return duration

def main():
    particle_counts = [500, 1000, 2000, 5000, 10000]
    steps = 500
    
    results = {
        "particle_counts": particle_counts,
        "cpu_times": [],
        "gpu_times": [],
        "steps": steps
    }
    
    for N in particle_counts:
        print(f"\n--- Benchmarking N={N} ---")
        
        # CPU Benchmark (skip for very large N if it takes too long)
        if N <= 5000:
            cpu_time = run_cpu_benchmark(N, steps)
            results["cpu_times"].append(cpu_time)
        else:
            print("Skipping CPU for large N")
            results["cpu_times"].append(None)
            
        # GPU Benchmark
        gpu_time = run_gpu_benchmark(N, steps)
        results["gpu_times"].append(gpu_time)
        
    # Save results
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(os.path.dirname(script_dir), "output")
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    with open(os.path.join(output_dir, "benchmark_results.json"), "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"\nBenchmark complete. Results saved to {output_dir}/benchmark_results.json")
    
    # Simple plot
    plot_results(results, output_dir)

def plot_results(results, output_dir):
    N = results["particle_counts"]
    cpu = results["cpu_times"]
    gpu = results["gpu_times"]
    
    plt.figure(figsize=(10, 6))
    
    # Filter out None values for CPU
    valid_cpu_indices = [i for i, t in enumerate(cpu) if t is not None]
    valid_cpu_N = [N[i] for i in valid_cpu_indices]
    valid_cpu_times = [cpu[i] for i in valid_cpu_indices]
    
    if valid_cpu_times:
        plt.plot(valid_cpu_N, valid_cpu_times, 'o-', label='CPU (Numba)')
        
    plt.plot(N, gpu, 's-', label='GPU (JAX)')
    
    plt.xlabel('Number of Particles')
    plt.ylabel(f'Time for {results["steps"]} steps (s)')
    plt.title('Hourglass Simulation Performance: CPU vs GPU')
    plt.legend()
    plt.grid(True)
    plt.yscale('log')
    plt.xscale('log')
    
    plt.savefig(os.path.join(output_dir, 'benchmark_plot.png'))
    print(f"Plot saved to {output_dir}/benchmark_plot.png")

if __name__ == "__main__":
    main()
