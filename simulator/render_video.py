import h5py
import numpy as np
import matplotlib
matplotlib.use('Agg') # Set backend for headless execution
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Circle, Polygon
import argparse
from jax_granular_simulator import GranularHourglassSimulatorJAX

def render_video(input_file, output_file, fps=30, dpi=100):
    """Render simulation data to video"""
    print(f"Loading data from {input_file}...")
    
    with h5py.File(input_file, 'r') as f:
        x_data = f['x'][:]
        y_data = f['y'][:]
        Lx = f.attrs['Lx']
        Ly = f.attrs['Ly']
        N = f.attrs['N']
        dt = f.attrs['dt']
        
    steps, num_particles = x_data.shape
    print(f"Loaded {steps} frames for {num_particles} particles.")
    
    # Create simulator instance just to get wall geometry
    sim = GranularHourglassSimulatorJAX(Lx=Lx, Ly=Ly, neck_width=1.0) # Params don't matter much for geometry
    
    # Setup figure
    fig, ax = plt.subplots(figsize=(10, 10), dpi=dpi)
    ax.set_xlim(0, Lx)
    ax.set_ylim(0, Ly)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_title("Granular Hourglass Simulation (JAX/GPU)")
    
    # Draw walls
    for segment in sim.left_wall_segments:
        wall = Polygon([
            [segment.top_x, segment.top_y],
            [segment.bottom_x, segment.bottom_y],
            [segment.bottom_x + segment.width, segment.bottom_y],
            [segment.top_x + segment.width, segment.top_y]
        ], closed=True, fill=True, facecolor='gray', alpha=0.5, edgecolor='black')
        ax.add_patch(wall)
        
    for segment in sim.right_wall_segments:
        wall = Polygon([
            [segment.top_x, segment.top_y],
            [segment.bottom_x, segment.bottom_y],
            [segment.bottom_x - segment.width, segment.bottom_y],
            [segment.top_x - segment.width, segment.top_y]
        ], closed=True, fill=True, facecolor='gray', alpha=0.5, edgecolor='black')
        ax.add_patch(wall)
        
    # Initialize particles
    # We use a collection for faster rendering if N is large, but patches are easier for varying colors
    # For 1000-5000 particles, Scatter plot is much faster than individual Circles
    
    scatter = ax.scatter([], [], s=10, c=[], cmap='YlOrBr', vmin=0, vmax=Ly, edgecolors='k', linewidth=0.5)
    
    # Radius in data units to points size... tricky in matplotlib
    # s is area in points^2. 
    # Let's just use a fixed size for now or try to calibrate.
    # If radius is 0.1, diameter is 0.2.
    # In a 20x20 box on a 10 inch figure, 1 unit = 0.5 inch = 36 points.
    # Diameter 0.2 units = 7.2 points.
    # Area = pi * (3.6)^2 ~= 40 points^2.
    particle_area = 40 
    scatter.set_sizes([particle_area] * num_particles)
    
    time_text = ax.text(0.02, 0.96, '', transform=ax.transAxes)
    
    def init():
        scatter.set_offsets(np.empty((0, 2)))
        time_text.set_text('')
        return scatter, time_text
        
    def update(frame):
        # Subsample frames if needed? No, let's assume input is already subsampled or we render all
        # If steps is huge, we might want to skip
        
        x = x_data[frame]
        y = y_data[frame]
        
        # Stack for scatter
        data = np.column_stack((x, y))
        scatter.set_offsets(data)
        
        # Color by height (y)
        scatter.set_array(y)
        
        time_text.set_text(f'Time: {frame * dt:.2f}s')
        return scatter, time_text
    
    print("Rendering animation...")
    ani = FuncAnimation(fig, update, frames=range(0, steps, 2), init_func=init, blit=True)
    
    ani.save(output_file, writer='ffmpeg', fps=fps)
    print(f"Video saved to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Input HDF5 file")
    parser.add_argument("output", help="Output MP4 file")
    args = parser.parse_args()
    
    render_video(args.input, args.output)
