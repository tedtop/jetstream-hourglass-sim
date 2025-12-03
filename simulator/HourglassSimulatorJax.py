import jax
import jax.numpy as jnp
from jax import jit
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

@jit
def compute_pairwise_forces(state: SimulationState, params: SimulationParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute particle-particle forces"""
    # Broadcast positions to form matrices of differences
    dx = state.x[:, None] - state.x[None, :]
    dy = state.y[:, None] - state.y[None, :]
    
    # Distance matrix
    dist_sq = dx**2 + dy**2
    dist = jnp.sqrt(dist_sq + 1e-10)
    
    # Sum of radii matrix
    r_sum = state.r[:, None] + state.r[None, :]
    
    # Check overlap
    overlap = r_sum - dist
    mask = (overlap > 0) & (dist > 0)
    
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
    
    # Normal force (Hertzian-like: k * sqrt(overlap))
    fn_mag = params.k * jnp.sqrt(jnp.maximum(0.0, overlap))
    
    # Damping
    damping = params.gamma * jnp.minimum(0.0, vn)
    fn_total = jnp.maximum(0.0, fn_mag - damping)
    
    # Tangential friction
    friction_mag = jnp.minimum(
        params.friction_coef * fn_total,
        params.gamma * vt_mag
    )
    
    tx = jnp.where(vt_mag > 1e-6, vtx / vt_mag, 0.0)
    ty = jnp.where(vt_mag > 1e-6, vty / vt_mag, 0.0)
    
    ftx = -friction_mag * tx
    fty = -friction_mag * ty
    
    # Total forces
    fx = (fn_total * nx + ftx) * mask
    fy = (fn_total * ny + fty) * mask
    
    return jnp.sum(fx, axis=1), jnp.sum(fy, axis=1)

@jit
def compute_wall_forces(state: SimulationState, params: SimulationParams, walls: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute particle-wall forces"""
    # walls shape: (num_walls, 6) -> [top_x, bottom_x, top_y, bottom_y, width, side_sign]
    
    px = state.x[:, None]
    py = state.y[:, None]
    pvx = state.vx[:, None]
    pvy = state.vy[:, None]
    pr = state.r[:, None]
    
    wx1 = walls[:, 0][None, :]
    wx2 = walls[:, 1][None, :]
    wy1 = walls[:, 2][None, :]
    wy2 = walls[:, 3][None, :]
    width = walls[:, 4][None, :]
    side = walls[:, 5][None, :]
    
    in_y_range = (py <= wy1) & (py >= wy2)
    
    wall_vec_x = wx1 - wx2
    wall_vec_y = wy1 - wy2
    wall_len = jnp.sqrt(wall_vec_x**2 + wall_vec_y**2)
    
    nx = jnp.where(side > 0, wall_vec_y / wall_len, -wall_vec_y / wall_len)
    ny = jnp.where(side > 0, -wall_vec_x / wall_len, wall_vec_x / wall_len)
    
    tx = wall_vec_x / wall_len
    ty = wall_vec_y / wall_len
    
    y_frac = (py - wy2) / (wy1 - wy2 + 1e-10)
    wall_x_at_y = wx2 + y_frac * (wx1 - wx2)
    
    wall_inner_x = jnp.where(side > 0, wall_x_at_y + width, wall_x_at_y - width)
    dist = jnp.where(side > 0, px - wall_inner_x, wall_inner_x - px)
    
    penetration = pr - dist
    is_contact = (penetration > 0) & in_y_range
    
    vn = pvx * nx + pvy * ny
    vt = pvx * tx + pvy * ty
    
    fn_mag = params.k * jnp.sqrt(jnp.maximum(0.0, penetration))
    damping = params.gamma * jnp.minimum(0.0, vn)
    fn_total = jnp.maximum(0.0, fn_mag - damping)
    
    friction_mag = jnp.minimum(
        params.friction_coef * fn_total,
        params.gamma * jnp.abs(vt)
    )
    friction_dir = jnp.where(vt > 0, -1.0, 1.0)
    
    fx_matrix = (fn_total * nx + friction_mag * friction_dir * tx) * is_contact
    fy_matrix = (fn_total * ny + friction_mag * friction_dir * ty) * is_contact
    
    return jnp.sum(fx_matrix, axis=1), jnp.sum(fy_matrix, axis=1)

@jit
def compute_boundary_forces(state: SimulationState, params: SimulationParams) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute forces from the bounding box (floor)"""
    penetration = state.r - state.y
    is_contact = penetration > 0
    
    vn = -state.vy
    
    fn_mag = params.k * jnp.sqrt(jnp.maximum(0.0, penetration))
    damping = params.gamma * jnp.minimum(0.0, vn)
    fn_total = jnp.maximum(0.0, fn_mag - damping)
    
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
    ax_p, ay_p = compute_pairwise_forces(state, params)
    ax_w, ay_w = compute_wall_forces(state, params, walls)
    ax_b, ay_b = compute_boundary_forces(state, params)
    
    ax = ax_p + ax_w + ax_b
    ay = ay_p + ay_w + ay_b - params.gravity
    
    vx_half = state.vx + 0.5 * params.dt * ax
    vy_half = state.vy + 0.5 * params.dt * ay
    
    x_new = state.x + params.dt * vx_half
    y_new = state.y + params.dt * vy_half
    
    temp_state = SimulationState(
        x=x_new, y=y_new, vx=vx_half, vy=vy_half, r=state.r,
        time=state.time + params.dt, step_count=state.step_count + 1
    )
    
    ax_p_new, ay_p_new = compute_pairwise_forces(temp_state, params)
    ax_w_new, ay_w_new = compute_wall_forces(temp_state, params, walls)
    ax_b_new, ay_b_new = compute_boundary_forces(temp_state, params)
    
    ax_new = ax_p_new + ax_w_new + ax_b_new
    ay_new = ay_p_new + ay_w_new + ay_b_new - params.gravity
    
    vx_new = vx_half + 0.5 * params.dt * ax_new
    vy_new = vy_half + 0.5 * params.dt * ay_new
    
    return SimulationState(
        x=x_new, y=y_new, vx=vx_new, vy=vy_new, r=state.r,
        time=state.time + params.dt, step_count=state.step_count + 1
    )

class HourglassSimulatorJax:
    """
    JAX-based implementation of the Hourglass Simulator.
    Designed to be interface-compatible with HourglassSimulator.
    """
    def __init__(self, N=1000, Lx=20.0, Ly=20.0, dt=0.005, gravity=9.8,
                 particle_radius=0.05, k=800.0, gamma=65.0, 
                 friction_coef=0.5, restitution_coef=0.05,
                 neck_width=1.5, wall_width=0.5,
                 contact_model="hertzian", # Ignored, JAX uses Hertzian-like
                 snapshot_interval=10, # Ignored for now
                 respawn_particles=False):
        
        self.params = SimulationParams(
            N=N, Lx=Lx, Ly=Ly, dt=dt, gravity=gravity,
            k=k, gamma=gamma, friction_coef=friction_coef,
            restitution_coef=restitution_coef,
            neck_width=neck_width, wall_width=wall_width
        )
        
        self.N = N
        self.Lx = Lx
        self.Ly = Ly
        self.dt = dt
        self.particle_radius = particle_radius
        self.neck_width = neck_width
        self.respawn_particles = respawn_particles
        
        # Initialize wall segments
        self.left_wall_segments, self.right_wall_segments = self._create_hourglass_walls()
        self.walls_array = self._walls_to_array()
        
        # Initialize state (empty for now, call initialize_lattice)
        self.state = None
        
        # For visualization compatibility
        self.snapshots = []
        
    def _create_hourglass_walls(self) -> Tuple[List[Dict], List[Dict]]:
        """Creates the hourglass geometry (compatible dict format)"""
        p = self.params
        left_wall_top_x = 0.0
        left_wall_middle_x = (p.Lx - p.neck_width) / 2
        left_wall_bottom_x = 0.0

        right_wall_top_x = p.Lx
        right_wall_middle_x = p.Lx - left_wall_middle_x
        right_wall_bottom_x = p.Lx

        # Return as dicts to match HourglassSimulator structure for Visualizer
        left_segs = [
            {'top_x': left_wall_top_x, 'bottom_x': left_wall_middle_x, 'top_y': p.Ly, 'bottom_y': p.Ly/2, 'width': p.wall_width},
            {'top_x': left_wall_middle_x, 'bottom_x': left_wall_bottom_x, 'top_y': p.Ly/2, 'bottom_y': 0.0, 'width': p.wall_width}
        ]
        
        right_segs = [
            {'top_x': right_wall_top_x, 'bottom_x': right_wall_middle_x, 'top_y': p.Ly, 'bottom_y': p.Ly/2, 'width': p.wall_width},
            {'top_x': right_wall_middle_x, 'bottom_x': right_wall_bottom_x, 'top_y': p.Ly/2, 'bottom_y': 0.0, 'width': p.wall_width}
        ]
        
        return left_segs, right_segs

    def _walls_to_array(self):
        """Convert wall segments to JAX array"""
        walls = []
        for w in self.left_wall_segments:
            walls.append([w['top_x'], w['bottom_x'], w['top_y'], w['bottom_y'], w['width'], 1.0])
        for w in self.right_wall_segments:
            walls.append([w['top_x'], w['bottom_x'], w['top_y'], w['bottom_y'], w['width'], -1.0])
        return jnp.array(walls)

    def draw_hourglass(self):
        """Stub for compatibility - walls are created in init"""
        pass

    def initialize_lattice(self):
        """Initialize particles in a hexagonal lattice"""
        p = self.params
        
        # Lattice parameters
        spacing = 2.1 * self.particle_radius
        start_y = p.Ly / 2 + 2 * self.particle_radius
        
        x_list = []
        y_list = []
        
        count = 0
        current_y = start_y
        row_index = 0
        
        left_top_x = 0.0
        left_bottom_x = (p.Lx - p.neck_width) / 2
        right_top_x = p.Lx
        right_bottom_x = p.Lx - left_bottom_x
        top_y = p.Ly
        bottom_y = p.Ly / 2
        
        while count < p.N:
            if current_y >= bottom_y and current_y <= top_y:
                y_frac = (current_y - bottom_y) / (top_y - bottom_y)
                left_x = left_bottom_x + y_frac * (left_top_x - left_bottom_x) + p.wall_width
                right_x = right_bottom_x + y_frac * (right_top_x - right_bottom_x) - p.wall_width
            else:
                left_x = 0
                right_x = p.Lx
            
            available_width = right_x - left_x
            
            if available_width < spacing:
                current_y += spacing * 0.866
                continue
                
            cols = int(available_width / spacing)
            row_width = (cols - 1) * spacing
            start_x = left_x + (available_width - row_width) / 2
            
            if row_index % 2 == 1:
                start_x += spacing / 2
                cols -= 1
            
            for i in range(cols):
                if count < p.N:
                    x_list.append(start_x + i * spacing)
                    y_list.append(current_y)
                    count += 1
            
            current_y += spacing * 0.866
            row_index += 1
            
            if current_y > p.Ly:
                print(f"Warning: Could only fit {count} particles in the container.")
                break
                
        while len(x_list) < p.N:
            x_list.append(p.Lx/2)
            y_list.append(p.Ly + len(x_list)*0.1)
            
        x = jnp.array(x_list[:p.N])
        y = jnp.array(y_list[:p.N])
        vx = jnp.zeros(p.N)
        vy = jnp.zeros(p.N)
        r = jnp.ones(p.N) * self.particle_radius
        
        self.state = SimulationState(
            x=x, y=y, vx=vx, vy=vy, r=r,
            time=0.0, step_count=0
        )
        
        # Trigger JIT compilation
        print("Compiling JAX functions...")
        _ = update_step(self.state, self.params, self.walls_array)
        print("Compilation complete.")

    def step(self):
        """Perform one simulation step"""
        if self.state is None:
            raise RuntimeError("Simulation not initialized. Call initialize_lattice() first.")
        
        self.state = update_step(self.state, self.params, self.walls_array)

    # Properties for compatibility with Visualizer
    @property
    def x(self):
        return np.array(self.state.x) # Convert to numpy for matplotlib
    
    @property
    def y(self):
        return np.array(self.state.y)
    
    @property
    def r(self):
        return np.array(self.state.r)
        
    @property
    def time(self):
        return float(self.state.time)
        
    @property
    def total_energy(self):
        return self.kinetic_energy + self.potential_energy
        
    @property
    def kinetic_energy(self):
        v_sq = self.state.vx**2 + self.state.vy**2
        return 0.5 * float(jnp.sum(v_sq)) # Mass = 1
        
    @property
    def potential_energy(self):
        return self.params.gravity * float(jnp.sum(self.state.y))
        
    @property
    def temperature(self):
        # Mean kinetic energy
        return self.kinetic_energy / self.N

    def get_respawn_stats(self):
        return {"total_respawns": 0}

    def calculate_flow_rate(self, time_window=1.0, y_threshold=None):
        # Stub
        return {"times": [], "flow_rates": [], "cumulative_times": [], "cumulative_counts": []}

    def calculate_force_statistics(self):
        # Stub
        return {"times": [], "max_forces": [], "mean_forces": []}
