import matplotlib.pyplot as plt
import numpy as np
import json
import os
import argparse
import h5py
from HourglassVisualizer import HourglassVisualizer

class MockSimulator:
    """Mock simulator that replays data from HDF5"""
    def __init__(self, h5_path):
        self.f = h5py.File(h5_path, 'r')
        self.x_data = self.f['x']
        self.y_data = self.f['y']
        self.attrs = self.f.attrs
        
        self.N = int(self.attrs['N'])
        self.Lx = float(self.attrs['Lx'])
        self.Ly = float(self.attrs['Ly'])
        self.dt = float(self.attrs['dt'])
        self.particle_radius = float(self.attrs['radius'])
        self.neck_width = float(self.attrs['neck_width'])
        
        # Wall segments (reconstruct for visualizer)
        self.wall_width = 0.5 # Default
        self.left_wall_segments, self.right_wall_segments = self._create_hourglass_walls()
        
        self.current_frame = 0
        self.total_frames = self.x_data.shape[0]
        
        # Initial state
        self.x = self.x_data[0]
        self.y = self.y_data[0]
        self.r = np.ones(self.N) * self.particle_radius
        self.time = 0.0
        
        # Dummy properties for visualizer
        self.total_energy = 0
        self.kinetic_energy = 0
        self.potential_energy = 0
        self.temperature = 0
        self.respawn_particles = False
        self.snapshots = []
        
    def _create_hourglass_walls(self):
        """Reconstruct walls for visualization"""
        left_wall_top_x = 0.0
        left_wall_middle_x = (self.Lx - self.neck_width) / 2
        left_wall_bottom_x = 0.0

        right_wall_top_x = self.Lx
        right_wall_middle_x = self.Lx - left_wall_middle_x
        right_wall_bottom_x = self.Lx

        left_segs = [
            {'top_x': left_wall_top_x, 'bottom_x': left_wall_middle_x, 'top_y': self.Ly, 'bottom_y': self.Ly/2, 'width': self.wall_width},
            {'top_x': left_wall_middle_x, 'bottom_x': left_wall_bottom_x, 'top_y': self.Ly/2, 'bottom_y': 0.0, 'width': self.wall_width}
        ]
        
        right_segs = [
            {'top_x': right_wall_top_x, 'bottom_x': right_wall_middle_x, 'top_y': self.Ly, 'bottom_y': self.Ly/2, 'width': self.wall_width},
            {'top_x': right_wall_middle_x, 'bottom_x': right_wall_bottom_x, 'top_y': self.Ly/2, 'bottom_y': 0.0, 'width': self.wall_width}
        ]
        
        return left_segs, right_segs
        
    def step(self):
        """Advance to next frame"""
        if self.current_frame < self.total_frames - 1:
            self.current_frame += 1
            self.x = self.x_data[self.current_frame]
            self.y = self.y_data[self.current_frame]
            self.time += self.dt * 10 # Assuming 10 steps per frame
            
    def get_respawn_stats(self):
        return {"total_respawns": 0}
        
    def calculate_flow_rate(self, time_window=1.0, y_threshold=None):
        return {"times": [], "flow_rates": [], "cumulative_times": [], "cumulative_counts": []}

def plot_benchmark_results(json_path, output_dir):
    """Plot benchmark results from JSON"""
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    N = data["particle_counts"]
    cpu = data["cpu_times"]
    gpu = data["gpu_times"]
    
    plt.figure(figsize=(10, 6))
    
    valid_cpu_indices = [i for i, t in enumerate(cpu) if t is not None]
    valid_cpu_N = [N[i] for i in valid_cpu_indices]
    valid_cpu_times = [cpu[i] for i in valid_cpu_indices]
    
    valid_gpu_indices = [i for i, t in enumerate(gpu) if t is not None]
    valid_gpu_N = [N[i] for i in valid_gpu_indices]
    valid_gpu_times = [gpu[i] for i in valid_gpu_indices]
    
    if valid_cpu_times:
        plt.plot(valid_cpu_N, valid_cpu_times, 'o-', label='CPU (Numba)', linewidth=2)
        
    if valid_gpu_times:
        plt.plot(valid_gpu_N, valid_gpu_times, 's-', label='GPU (JAX)', linewidth=2)
    
    plt.xlabel('Number of Particles')
    plt.ylabel(f'Time for {data["steps"]} steps (s)')
    plt.title('Hourglass Simulation Performance: CPU vs GPU')
    plt.legend()
    # plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.xscale('log')
    
    output_file = os.path.join(output_dir, 'benchmark_plot.png')
    plt.savefig(output_file, dpi=150)
    print(f"Plot saved to {output_file}")

def render_animation(h5_path, output_path):
    """Render animation from HDF5 file"""
    print(f"Rendering animation from {h5_path}...")
    sim = MockSimulator(h5_path)
    viz = HourglassVisualizer(sim)
    
    # Create animation
    # We use steps_per_frame=1 because the data is already framed
    ani, fig = viz.create_animation(frames=sim.total_frames, steps_per_frame=1, interval=20)
    
    print(f"Saving to {output_path}...")
    ani.save(output_path, writer='ffmpeg', fps=30)
    print("Done.")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description='Visualize results')
    parser.add_argument('--plot', type=str, help='Path to benchmark_results.json (relative to input-dir)')
    parser.add_argument('--render', type=str, help='Path to .h5 file to render (relative to input-dir)')
    parser.add_argument('--render-all', action='store_true', help='Render all .h5 files in input directory')
    parser.add_argument('--input-dir', type=str, default='output', help='Directory containing simulation data')
    parser.add_argument('--output-dir', type=str, default='output_renders', help='Directory to save renders')
    
    args = parser.parse_args()
    
    # Ensure output directory exists
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    
    if args.plot:
        json_path = os.path.join(args.input_dir, args.plot)
        plot_benchmark_results(json_path, args.output_dir)
        
    if args.render:
        h5_path = os.path.join(args.input_dir, args.render)
        filename = os.path.basename(args.render).replace('.h5', '.mp4')
        output_path = os.path.join(args.output_dir, filename)
        render_animation(h5_path, output_path)
        
    if args.render_all:
        # Find all .h5 files in input directory
        if not os.path.exists(args.input_dir):
            print(f"Input directory {args.input_dir} does not exist.")
            return

        files = [f for f in os.listdir(args.input_dir) if f.endswith('.h5')]
        if not files:
            print(f"No .h5 files found in {args.input_dir}")
        else:
            print(f"Found {len(files)} files to render in {args.input_dir}...")
            for f in files:
                h5_path = os.path.join(args.input_dir, f)
                mp4_name = f.replace('.h5', '.mp4')
                output_path = os.path.join(args.output_dir, mp4_name)
                
                # Skip if already exists (optional, but good for resuming)
                if os.path.exists(output_path):
                    print(f"Skipping {f} (output exists)")
                    continue
                    
                try:
                    render_animation(h5_path, output_path)
                except Exception as e:
                    print(f"Failed to render {f}: {e}")
        
    if not args.plot and not args.render and not args.render_all:
        print("Please specify --plot, --render, or --render-all")

if __name__ == "__main__":
    main()
