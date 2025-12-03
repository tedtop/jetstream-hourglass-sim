import time
import json
import os
import argparse
import subprocess
import sys
from tqdm import tqdm

def run_benchmark_run(backend, N, steps, output_dir):
    """Run a single benchmark case using main.py"""
    filename = f"benchmark_{backend}_n{N}.h5"
    
    # Construct command to run main.py
    # We use subprocess to ensure clean state for each run
    # -u for unbuffered output so we can parse progress in real-time
    cmd = [
        sys.executable, "-u", "simulator/main.py",
        "--backend", backend,
        "--particles", str(N),
        "--frames", str(steps // 10), # Assuming 10 steps per frame default
        "--steps-per-frame", "10",
        "--no-animation",
        "--save-data",
        "--output-file", filename,
        "--output-dir", output_dir
    ]
    
    start_time = time.time()
    
    # Run command with Popen to capture stdout in real-time
    process = subprocess.Popen(
        cmd, 
        stdout=subprocess.PIPE, 
        stderr=subprocess.PIPE, 
        text=True, 
        bufsize=1, 
        universal_newlines=True
    )
    
    # Create progress bar for this simulation
    with tqdm(total=steps, unit="step", desc=f"Progress", leave=True) as pbar:
        for line in process.stdout:
            if "Step" in line and "Progress" in line:
                try:
                    # Parse "Progress: 2.0% - Step 1/50..."
                    # Extract step number
                    parts = line.split("Step")[1].split("/")[0].strip() # "1" from "1/50"
                    current_step = int(parts)
                    pbar.n = current_step
                    pbar.refresh()
                except Exception:
                    pass
            elif "Error" in line:
                print(f"\n{line.strip()}")

    # Wait for completion
    process.wait()
    end_time = time.time()
    duration = end_time - start_time
    
    if process.returncode != 0:
        print(f"\nError running {backend} n={N}:")
        print(process.stderr.read())
        return None
        
    return duration

def main():
    parser = argparse.ArgumentParser(description='Run hourglass simulation benchmarks')
    parser.add_argument('--num-particles', type=str, default="1000,2000,5000,10000", 
                        help='Comma-separated list of particle counts')
    parser.add_argument('--steps', type=int, default=5000, help='Number of steps per run (default: 5000 = 25s)')
    parser.add_argument('--output-dir', type=str, default='output', help='Output directory')
    
    args = parser.parse_args()
    
    # Parse particle counts
    particle_counts = [int(x.strip()) for x in args.num_particles.split(',')]
    
    # Ensure output directory
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        
    results = {
        "particle_counts": particle_counts,
        "cpu_times": [],
        "gpu_times": [],
        "steps": args.steps
    }
    
    print(f"Starting Benchmark Suite")
    print(f"Particles: {particle_counts}")
    print(f"Steps per run: {args.steps}")
    print("-" * 50)

    # Run benchmarks
    total_sims = len(particle_counts) * 2 # CPU + GPU (approx)
    sim_count = 0
    
    for N in particle_counts:
        # CPU Run (skip for large N)
        if N <= 5000:
            sim_count += 1
            print(f"\n[Simulation {sim_count}] CPU | Particles: {N}")
            duration = run_benchmark_run("cpu", N, args.steps, args.output_dir)
            results["cpu_times"].append(duration)
        else:
            results["cpu_times"].append(None)
            
        # GPU Run
        sim_count += 1
        print(f"\n[Simulation {sim_count}] GPU | Particles: {N}")
        duration = run_benchmark_run("jax", N, args.steps, args.output_dir)
        results["gpu_times"].append(duration)
        
    # Save results
    json_path = os.path.join(args.output_dir, "benchmark_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
        
    print(f"\nBenchmark complete. Results saved to {json_path}")
    print(f"HDF5 data files saved to {args.output_dir}")

if __name__ == "__main__":
    main()
