import numpy as np
import matplotlib.pyplot as plt
import time
import argparse
import os
from matplotlib.animation import FuncAnimation
from IPython.display import HTML

# Import the simulator from the same directory
from HourglassSimulator import HourglassSimulator
from HourglassVisualizer import HourglassVisualizer

def parse_arguments():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='Run granular hourglass simulation')

    # Simulation parameters (Optimized defaults from granular_simulator.py)
    parser.add_argument('--particles', type=int, default=1000, help='Number of particles')
    parser.add_argument('--width', type=float, default=20.0, help='Box width')
    parser.add_argument('--height', type=float, default=20.0, help='Box height')
    parser.add_argument('--dt', type=float, default=0.005, help='Time step')
    
    # Particle radius and hourglass neck width
    parser.add_argument('--radius', type=float, default=0.04, help='Particle radius')
    parser.add_argument('--neck-width', type=float, default=1.0, help='Width of hourglass neck')

    # Physics parameters
    parser.add_argument('--k', type=float, default=800.0, help='Spring constant')
    parser.add_argument('--gamma', type=float, default=65.0, help='Damping coefficient')
    parser.add_argument('--friction', type=float, default=0.5, help='Coefficient of friction')
    parser.add_argument('--restitution', type=float, default=0.05, help='Coefficient of restitution')
    parser.add_argument('--gravity', type=float, default=9.81, help='Gravitational acceleration')
    
    # Advanced features from Final Project
    parser.add_argument('--respawn', action='store_true', help='Respawn particles when they hit the bottom')
    parser.add_argument('--contact-model', type=str, default='hertzian', choices=['hertzian', 'hooke'], help='Contact model')

    # Simulation control
    parser.add_argument('--frames', type=int, default=500, help='Number of animation frames')
    parser.add_argument('--steps-per-frame', type=int, default=10, help='Simulation steps per frame')
    parser.add_argument('--no-animation', action='store_true', help='Run without animation')
    parser.add_argument('--save', action='store_true', help='Save animation to file')
    parser.add_argument('--output', type=str, default='hourglass_simulation.mp4', help='Output file name')
    
    # Default output directory relative to script location
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_output_dir = os.path.join(os.path.dirname(script_dir), "output")
    parser.add_argument('--output-dir', type=str, default=default_output_dir, help='Directory to save outputs')
    
    # Backend selection
    parser.add_argument('--backend', type=str, default='cpu', choices=['cpu', 'jax'], help='Simulation backend (cpu or jax)')
    
    # Data saving
    parser.add_argument('--save-data', action='store_true', help='Save simulation data to HDF5')
    parser.add_argument('--output-file', type=str, default=None, help='Specific output filename for HDF5 data')

    return parser.parse_args()

def ensure_output_dir(directory):
    """Ensure the output directory exists"""
    if not os.path.exists(directory):
        os.makedirs(directory)

def run_simulation(args):
    """Run the simulation with the specified parameters"""
    
    ensure_output_dir(args.output_dir)
    
    if args.backend == 'jax':
        from HourglassSimulatorJax import HourglassSimulatorJax
        SimulatorClass = HourglassSimulatorJax
        print("Using JAX backend (GPU acceleration enabled if available)")
    else:
        SimulatorClass = HourglassSimulator
        print("Using CPU backend (Numba)")

    # Create the simulator with the given parameters
    simulator = SimulatorClass(
        N=args.particles,
        Lx=args.width,
        Ly=args.height,
        dt=args.dt,
        gravity=args.gravity,
        particle_radius=args.radius,
        k=args.k,
        gamma=args.gamma,
        friction_coef=args.friction,
        restitution_coef=args.restitution,
        neck_width=args.neck_width,
        respawn_particles=args.respawn,
        contact_model=args.contact_model
    )

    # Create an hourglass shape (handled in init for JAX, but safe to call for CPU)
    simulator.draw_hourglass()

    # Initialize particles
    simulator.initialize_lattice()

    # Print simulation info
    print(f"Simulation parameters:")
    print(f"  Backend: {args.backend}")
    print(f"  Particles: {args.particles}")
    print(f"  Box: {args.width} x {args.height}")
    print(f"  Timestep: {args.dt}")
    print(f"  Gravity: {args.gravity}")
    print(f"  Spring constant: {args.k}")
    print(f"  Damping: {args.gamma}")
    print(f"  Friction: {args.friction}")
    print(f"  Restitution: {args.restitution}")
    print(f"  Neck width: {args.neck_width}")
    print(f"  Steps per frame: {args.steps_per_frame}")
    print(f"  Respawn: {args.respawn}")
    print(f"  Contact Model: {args.contact_model}")

    if args.no_animation:
        # Run without animation (for performance testing or data generation)
        stats = run_simulation_without_animation(simulator, args)
        return stats
    else:
        # Run with animation using the Visualizer class
        visualizer = HourglassVisualizer(simulator)
        
        # Calculate total duration in simulation seconds
        duration = args.frames * args.steps_per_frame * args.dt
        
        print(f"Creating animation for {duration:.2f} simulation seconds...")
        
        ani, fig = visualizer.create_animation(
            limited_duration=duration,
            steps_per_frame=args.steps_per_frame,
            interval=20
        )

        # Save animation if requested
        if args.save:
            output_path = os.path.join(args.output_dir, args.output)
            print(f"Saving animation to {output_path}...")
            ani.save(output_path, writer='ffmpeg', fps=30)
            print("Save complete.")

        # Show animation (only works in interactive environments)
        try:
            plt.show()
        except Exception:
            pass
            
        return {}

def run_simulation_without_animation(simulator, args):
    """Run the simulation without visualization for performance testing"""
    total_steps = args.frames * args.steps_per_frame
    # Update progress every 1% or every 100 steps, whichever is smaller, but at least every 1 step
    progress_interval = max(1, min(total_steps // 100, 100))

    print(f"Running {total_steps} simulation steps without animation...")
    
    # Setup HDF5 saving if requested
    h5_file = None
    dset_x = None
    dset_y = None
    
    if args.save_data:
        import h5py
        filename = args.output_file if args.output_file else f"simulation_{args.backend}_N{args.particles}.h5"
        output_path = os.path.join(args.output_dir, filename)
        print(f"Saving data to {output_path}")
        
        h5_file = h5py.File(output_path, 'w')
        # Save metadata
        h5_file.attrs['N'] = args.particles
        h5_file.attrs['Lx'] = args.width
        h5_file.attrs['Ly'] = args.height
        h5_file.attrs['dt'] = args.dt
        h5_file.attrs['radius'] = args.radius
        h5_file.attrs['neck_width'] = args.neck_width
        h5_file.attrs['backend'] = args.backend
        
        # Create datasets (saving every frame)
        # We save every 'steps_per_frame' steps to keep file size manageable and match animation speed
        num_frames = args.frames
        dset_x = h5_file.create_dataset('x', (num_frames, args.particles), dtype='f4')
        dset_y = h5_file.create_dataset('y', (num_frames, args.particles), dtype='f4')
    
    start_time = time.time()
    frame_idx = 0

    for step in range(total_steps):
        simulator.step()
        
        # Save data at frame intervals
        if args.save_data and step % args.steps_per_frame == 0:
            if frame_idx < args.frames:
                dset_x[frame_idx] = simulator.x
                dset_y[frame_idx] = simulator.y
                frame_idx += 1

        # Print progress
        if step % progress_interval == 0 or step == total_steps - 1:
            elapsed = time.time() - start_time
            progress = (step + 1) / total_steps * 100
            print(f"Progress: {progress:.1f}% - Step {step+1}/{total_steps}, time={simulator.time:.2f}s, " +
                 f"elapsed: {elapsed:.1f}s")

    end_time = time.time()
    duration = end_time - start_time
    print(f"\nSimulation completed in {duration:.2f} seconds")
    print(f"Final simulation time: {simulator.time:.2f}")
    
    if h5_file:
        h5_file.close()
        print("Data saved.")
        
    return {
        "duration": duration,
        "steps_per_second": total_steps / duration if duration > 0 else 0,
        "particles": args.particles,
        "backend": args.backend
    }

if __name__ == "__main__":
    args = parse_arguments()
    run_simulation(args)
