import jax
import jax.numpy as jnp
from jax import jit, vmap, lax
import numpy as np
from typing import NamedTuple, Tuple, List, Dict

# Enable 64-bit precision for better physics stability
jax.config.update("jax_enable_x64", True)

class WallSegment(NamedTuple):
    top_x: float
    bottom_x: float
    top_y: float
    bottom_y: float
    width: float

class SimulationState(NamedTuple):
    x: jnp.ndarray
    y: jnp.ndarray
    vx: jnp.ndarray
    vy: jnp.ndarray
    r: jnp.ndarray
    time: float
    step_count: int

class SimulationParams(NamedTuple):
    N: int
    Lx: float
    Ly: float
    dt: float
    gravity: float
    k: float
    gamma: float
    friction_coef: float
    restitution_coef: float
    neck_width: float
    wall_width: float

class GranularHourglassSimulatorJAX:
    def __init__(self, N=1000, Lx=20.0, Ly=20.0, dt=0.005, gravity=5.0,
                 particle_radius=0.1, k=100.0, gamma=20.0, 
                 friction_coef=0.5, restitution_coef=0.3,
                 neck_width=1.0, wall_width=0.5):
        
        self.params = SimulationParams(
            N=N, Lx=Lx, Ly=Ly, dt=dt, gravity=gravity,
            k=k, gamma=gamma, friction_coef=friction_coef,
            restitution_coef=restitution_coef,
            neck_width=neck_width, wall_width=wall_width
        )
        
        # Initialize wall segments (static for now, but could be dynamic)
        self.left_wall_segments, self.right_wall_segments = self._create_hourglass_walls()
        
        # Convert wall segments to JAX arrays for vectorization
        self.walls_array = self._walls_to_array()

    def _create_hourglass_walls(self) -> Tuple[List[WallSegment], List[WallSegment]]:
        """Creates the hourglass geometry"""
        p = self.params
        left_wall_top_x = 0.0
        left_wall_middle_x = (p.Lx - p.neck_width) / 2
        left_wall_bottom_x = 0.0

        right_wall_top_x = p.Lx
        right_wall_middle_x = p.Lx - left_wall_middle_x
        right_wall_bottom_x = p.Lx

        left_segs = [
            WallSegment(left_wall_top_x, left_wall_middle_x, p.Ly, p.Ly/2, p.wall_width),
            WallSegment(left_wall_middle_x, left_wall_bottom_x, p.Ly/2, 0.0, p.wall_width)
        ]
        
        right_segs = [
            WallSegment(right_wall_top_x, right_wall_middle_x, p.Ly, p.Ly/2, p.wall_width),
            WallSegment(right_wall_middle_x, right_wall_bottom_x, p.Ly/2, 0.0, p.wall_width)
        ]
        
        return left_segs, right_segs

    def _walls_to_array(self):
        """Convert wall segments to a JAX-friendly array format"""
        # Format: [top_x, bottom_x, top_y, bottom_y, width, is_left_wall]
        # is_left_wall: 1.0 for left, -1.0 for right (affects normal vector direction)
        walls = []
        for w in self.left_wall_segments:
            walls.append([w.top_x, w.bottom_x, w.top_y, w.bottom_y, w.width, 1.0])
        for w in self.right_wall_segments:
            walls.append([w.top_x, w.bottom_x, w.top_y, w.bottom_y, w.width, -1.0])
        return jnp.array(walls)

    def initialize_random_falling_particles(self) -> SimulationState:
        """Initialize particles randomly at the top"""
        p = self.params
        
        # Use numpy for initialization (run once on CPU)
        r = np.ones(p.N) * 0.1 # Using fixed radius for now based on default
        
        # Define spawn area
        top_y_min = p.Ly * 0.75
        width_margin = p.Lx * 0.1
        spawn_width = p.Lx - 2 * width_margin
        
        # Simple random placement
        # Note: A proper non-overlapping initialization is harder in pure JAX/Numpy without loops
        # For now, we'll just place them randomly and let the physics resolve overlaps (explosively!)
        # Or better: grid placement
        
        rows = int(np.ceil(np.sqrt(p.N * p.Lx / (p.Ly * 0.25))))
        cols = int(np.ceil(p.N / rows))
        
        x = []
        y = []
        
        dx = spawn_width / cols
        dy = (p.Ly - top_y_min) / rows
        
        count = 0
        for i in range(rows):
            for j in range(cols):
                if count < p.N:
                    x.append(width_margin + j * dx + dx/2 + np.random.uniform(-0.1, 0.1)*dx)
                    y.append(top_y_min + i * dy + dy/2 + np.random.uniform(-0.1, 0.1)*dy)
                    count += 1
                    
        x = jnp.array(x[:p.N])
        y = jnp.array(y[:p.N])
        vx = jnp.zeros(p.N)
        vy = jnp.zeros(p.N)
        
        return SimulationState(
            x=x, y=y, vx=vx, vy=vy, r=jnp.array(r),
            time=0.0, step_count=0
        )

@jit
def compute_pairwise_forces(state: SimulationState, params: SimulationParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute particle-particle forces"""
    N = params.N
    
    # Broadcast positions to form matrices of differences
    # Shape: (N, N)
    dx = state.x[:, None] - state.x[None, :]
    dy = state.y[:, None] - state.y[None, :]
    
    # Distance matrix
    dist_sq = dx**2 + dy**2
    dist = jnp.sqrt(dist_sq + 1e-10) # Avoid division by zero
    
    # Sum of radii matrix
    r_sum = state.r[:, None] + state.r[None, :]
    
    # Check overlap
    overlap = r_sum - dist
    mask = (overlap > 0) & (dist > 0) # Exclude self-interaction (dist=0)
    
    # Normal vectors
    nx = jnp.where(dist > 0, dx / dist, 0.0)
    ny = jnp.where(dist > 0, dy / dist, 0.0)
    
    # Relative velocities
    dvx = state.vx[:, None] - state.vx[None, :]
    dvy = state.vy[:, None] - state.vy[None, :]
    
    # Normal velocity component
    vn = dvx * nx + dvy * ny
    
    # Tangential velocity components
    vtx = dvx - vn * nx
    vty = dvy - vn * ny
    vt_mag = jnp.sqrt(vtx**2 + vty**2 + 1e-10)
    
    # Normal force (Hertzian: k * overlap^1.5 approx, or linear k * overlap)
    # Original code used k * sqrt(overlap) which is weird for Hertzian (usually overlap^1.5)
    # But let's stick to the original code's logic: k * sqrt(overlap)
    # Wait, original code: normal_force_mag = k * np.sqrt(overlap)
    fn_mag = params.k * jnp.sqrt(jnp.maximum(0.0, overlap))
    
    # Damping (only if moving towards each other)
    damping = params.gamma * jnp.minimum(0.0, vn)
    fn_total = jnp.maximum(0.0, fn_mag - damping) # Normal force must be repulsive
    
    # Tangential friction
    # Friction magnitude limited by Coulomb friction
    friction_mag = jnp.minimum(
        params.friction_coef * fn_total,
        params.gamma * vt_mag
    )
    
    # Direction is opposite to tangential velocity
    tx = jnp.where(vt_mag > 1e-6, vtx / vt_mag, 0.0)
    ty = jnp.where(vt_mag > 1e-6, vty / vt_mag, 0.0)
    
    ftx = -friction_mag * tx
    fty = -friction_mag * ty
    
    # Total forces
    fx = (fn_total * nx + ftx) * mask
    fy = (fn_total * ny + fty) * mask
    
    # Sum forces on each particle
    ax = jnp.sum(fx, axis=1)
    ay = jnp.sum(fy, axis=1)
    
    return ax, ay

@jit
def compute_wall_forces(state: SimulationState, params: SimulationParams, walls: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute particle-wall forces using broadcasting"""
    # walls shape: (num_walls, 6)
    # [top_x, bottom_x, top_y, bottom_y, width, side_sign]
    
    # Expand particle data: (N, 1)
    px = state.x[:, None]
    py = state.y[:, None]
    pvx = state.vx[:, None]
    pvy = state.vy[:, None]
    pr = state.r[:, None]
    
    # Expand wall data: (1, M)
    wx1 = walls[:, 0][None, :]
    wx2 = walls[:, 1][None, :]
    wy1 = walls[:, 2][None, :]
    wy2 = walls[:, 3][None, :]
    width = walls[:, 4][None, :]
    side = walls[:, 5][None, :]
    
    # Check y-range
    in_y_range = (py <= wy1) & (py >= wy2)
    
    # Wall vector
    wall_vec_x = wx1 - wx2
    wall_vec_y = wy1 - wy2
    wall_len = jnp.sqrt(wall_vec_x**2 + wall_vec_y**2)
    
    # Normal vector
    nx = jnp.where(side > 0, wall_vec_y / wall_len, -wall_vec_y / wall_len)
    ny = jnp.where(side > 0, -wall_vec_x / wall_len, wall_vec_x / wall_len)
    
    # Tangent vector
    tx = wall_vec_x / wall_len
    ty = wall_vec_y / wall_len
    
    # Calculate wall x at particle y
    # Avoid division by zero if wall is horizontal (shouldn't happen for hourglass walls)
    y_frac = (py - wy2) / (wy1 - wy2 + 1e-10)
    wall_x_at_y = wx2 + y_frac * (wx1 - wx2)
    
    # Wall inner edge x
    wall_inner_x = jnp.where(side > 0, wall_x_at_y + width, wall_x_at_y - width)
    
    # Distance to wall
    dist = jnp.where(side > 0, px - wall_inner_x, wall_inner_x - px)
    
    # Penetration
    penetration = pr - dist
    
    # Force calculation
    is_contact = (penetration > 0) & in_y_range
    
    # Relative velocity
    vn = pvx * nx + pvy * ny
    vt = pvx * tx + pvy * ty
    
    # Normal force
    fn_mag = params.k * jnp.sqrt(jnp.maximum(0.0, penetration))
    damping = params.gamma * jnp.minimum(0.0, vn)
    fn_total = jnp.maximum(0.0, fn_mag - damping)
    
    # Friction
    friction_mag = jnp.minimum(
        params.friction_coef * fn_total,
        params.gamma * jnp.abs(vt)
    )
    friction_dir = jnp.where(vt > 0, -1.0, 1.0)
    
    fx_matrix = (fn_total * nx + friction_mag * friction_dir * tx) * is_contact
    fy_matrix = (fn_total * ny + friction_mag * friction_dir * ty) * is_contact
    
    # Sum over walls (axis 1)
    ax = jnp.sum(fx_matrix, axis=1)
    ay = jnp.sum(fy_matrix, axis=1)
    
    return ax, ay

@jit
def compute_boundary_forces(state: SimulationState, params: SimulationParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute forces from the bounding box (floor)"""
    # Floor is at y=0
    penetration = state.r - state.y
    is_contact = penetration > 0
    
    vn = -state.vy # Normal velocity (relative to floor)
    
    fn_mag = params.k * jnp.sqrt(jnp.maximum(0.0, penetration))
    damping = params.gamma * jnp.minimum(0.0, vn)
    fn_total = jnp.maximum(0.0, fn_mag - damping)
    
    # Friction
    vt = state.vx
    friction_mag = jnp.minimum(
        params.friction_coef * fn_total,
        params.gamma * jnp.abs(vt)
    )
    friction_dir = jnp.where(vt > 0, -1.0, 1.0)
    
    ay = fn_total * is_contact
    ax = friction_mag * friction_dir * is_contact
    
    return ax, ay

@jit
def update_step(state: SimulationState, params: SimulationParams, walls: jnp.ndarray) -> SimulationState:
    """Perform one simulation step (Velocity Verlet)"""
    
    # 1. Calculate forces at current position
    ax_p, ay_p = compute_pairwise_forces(state, params)
    ax_w, ay_w = compute_wall_forces(state, params, walls)
    ax_b, ay_b = compute_boundary_forces(state, params)
    
    ax = ax_p + ax_w + ax_b
    ay = ay_p + ay_w + ay_b - params.gravity
    
    # 2. First half of velocity update
    vx_half = state.vx + 0.5 * params.dt * ax
    vy_half = state.vy + 0.5 * params.dt * ay
    
    # 3. Update positions
    x_new = state.x + params.dt * vx_half
    y_new = state.y + params.dt * vy_half
    
    # Create temporary state for force calculation
    temp_state = SimulationState(
        x=x_new, y=y_new, vx=vx_half, vy=vy_half, r=state.r,
        time=state.time + params.dt, step_count=state.step_count + 1
    )
    
    # 4. Calculate forces at new position
    ax_p_new, ay_p_new = compute_pairwise_forces(temp_state, params)
    ax_w_new, ay_w_new = compute_wall_forces(temp_state, params, walls)
    ax_b_new, ay_b_new = compute_boundary_forces(temp_state, params)
    
    ax_new = ax_p_new + ax_w_new + ax_b_new
    ay_new = ay_p_new + ay_w_new + ay_b_new - params.gravity
    
    # 5. Second half of velocity update
    vx_new = vx_half + 0.5 * params.dt * ax_new
    vy_new = vy_half + 0.5 * params.dt * ay_new
    
    # 6. Return new state
    return SimulationState(
        x=x_new, y=y_new, vx=vx_new, vy=vy_new, r=state.r,
        time=state.time + params.dt, step_count=state.step_count + 1
    )

import argparse
import os

def parse_arguments():
    parser = argparse.ArgumentParser(description='Run JAX granular hourglass simulation')
    
    # Simulation parameters
    parser.add_argument('--particles', type=int, default=1000, help='Number of particles')
    parser.add_argument('--width', type=float, default=20.0, help='Box width')
    parser.add_argument('--height', type=float, default=20.0, help='Box height')
    parser.add_argument('--dt', type=float, default=0.005, help='Time step')
    parser.add_argument('--gravity', type=float, default=5.0, help='Gravitational acceleration')
    
    # Physics parameters
    parser.add_argument('--radius', type=float, default=0.1, help='Particle radius')
    parser.add_argument('--k', type=float, default=100.0, help='Spring constant')
    parser.add_argument('--gamma', type=float, default=20.0, help='Damping coefficient')
    parser.add_argument('--friction', type=float, default=0.5, help='Coefficient of friction')
    parser.add_argument('--restitution', type=float, default=0.3, help='Coefficient of restitution')
    parser.add_argument('--neck-width', type=float, default=1.0, help='Width of hourglass neck')
    
    # Execution parameters
    parser.add_argument('--steps', type=int, default=1000, help='Total number of simulation steps')
    parser.add_argument('--output', type=str, default='jax_simulation.h5', help='Output file name')
    parser.add_argument('--output-dir', type=str, default='../output', help='Directory to save outputs')
    
    return parser.parse_args()

def run_simulation(args):
    """Driver function to run the simulation"""
    print(f"Initializing JAX simulation with {args.particles} particles...")
    
    # Ensure output directory exists
    # Handle relative paths correctly
    if not os.path.isabs(args.output_dir):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(script_dir, args.output_dir)
    else:
        output_dir = args.output_dir
        
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    output_path = os.path.join(output_dir, args.output)
    
    sim = GranularHourglassSimulatorJAX(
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
        neck_width=args.neck_width
    )
    
    state = sim.initialize_random_falling_particles()
    
    # Warmup JIT
    print("Compiling JAX functions...")
    _ = update_step(state, sim.params, sim.walls_array)
    print("Compilation complete.")
    
    # Setup output
    import h5py
    f = h5py.File(output_path, 'w')
    # Create datasets
    dset_x = f.create_dataset('x', (args.steps, args.particles), dtype='f4')
    dset_y = f.create_dataset('y', (args.steps, args.particles), dtype='f4')
    f.attrs['dt'] = sim.params.dt
    f.attrs['Lx'] = sim.params.Lx
    f.attrs['Ly'] = sim.params.Ly
    f.attrs['N'] = args.particles
    
    # Main loop
    import time
    from tqdm import tqdm
    
    start_time = time.time()
    
    print(f"Running {args.steps} steps...")
    for i in tqdm(range(args.steps)):
        state = update_step(state, sim.params, sim.walls_array)
        
        # Transfer to CPU for saving
        dset_x[i] = np.array(state.x)
        dset_y[i] = np.array(state.y)
            
    end_time = time.time()
    duration = end_time - start_time
    print(f"Simulation completed in {duration:.2f} seconds")
    print(f"Speed: {args.steps/duration:.1f} steps/second")
    
    f.close()
    print(f"Data saved to {output_path}")
        
    return duration

if __name__ == "__main__":
    args = parse_arguments()
    run_simulation(args)

