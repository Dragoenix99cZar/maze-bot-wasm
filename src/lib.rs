use std::cmp::Ordering;
use std::collections::BinaryHeap;
use wasm_bindgen::prelude::*;

const TURN_PENALTY: u32 = 500;

// Grid cell representation for rendering on JS side
#[wasm_bindgen]
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellType {
    Empty = 0,
    Wall = 1,
    Start = 2,
    Goal = 3,
    Path = 4,
    Visited = 5,
}

// Internal state machine for step-by-step frame animations
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AnimationPhase {
    Idle,
    ExploringClosedSet,
    DrawingPath,
    MovingBot,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Axis {
    None,
    Horizontal, // Moving left/right (x-1, x+1)
    Vertical,   // Moving up/down (y-1, y+1)
}

#[derive(Copy, Clone, Eq, PartialEq)]
struct AStarNode {
    cost: u32,
    position: usize,
    axis: Axis,
    straight_count: u8, // Tracks consecutive steps along the same axis
}

impl Ord for AStarNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other.cost.cmp(&self.cost)
    }
}

impl PartialOrd for AStarNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[wasm_bindgen]
pub struct MazeEngine {
    width: usize,
    height: usize,
    grid: Vec<u8>,        // Base grid: Empty (0) or Wall (1)
    render_grid: Vec<u8>, // Visual overlay grid containing Path, Visited, etc.
    start: (usize, usize),
    goal: (usize, usize),
    closed_set: Vec<(usize, usize)>,
    path: Vec<(usize, usize)>,
    enable_turn_penalty: bool,

    // Animation progress control
    phase: AnimationPhase,
    anim_index: usize,
}

#[wasm_bindgen]
impl MazeEngine {
    /// Creates and initializes a new MazeEngine instance
    #[wasm_bindgen(constructor)]
    pub fn new(width: usize, height: usize) -> MazeEngine {
        let size = width * height;
        MazeEngine {
            width,
            height,
            grid: vec![CellType::Empty as u8; size],
            render_grid: vec![CellType::Empty as u8; size],
            start: (0, 0),
            goal: (width - 1, height - 1),
            closed_set: Vec::new(),
            path: Vec::new(),
            enable_turn_penalty: false,
            phase: AnimationPhase::Idle,
            anim_index: 0,
        }
    }

    /// Generates a random world grid based on obstacle density
    pub fn generate_world(&mut self, obstacle_density: f32) {
        let size = self.width * self.height;

        // 1. HARD RESET: Explicitly set every cell back to Empty (0)
        self.grid = vec![CellType::Empty as u8; size];

        // 2. Only generate obstacles if density > 0
        if obstacle_density > 0.0 {
            for i in 0..size {
                if js_sys::Math::random() > (1.0 - obstacle_density) as f64 {
                    self.grid[i] = CellType::Wall as u8;
                }
            }
        }

        // 3. Randomize Start and Goal positions on clean cells
        loop {
            let sx = (js_sys::Math::random() * self.width as f64) as usize;
            let sy = (js_sys::Math::random() * self.height as f64) as usize;
            let gx = (js_sys::Math::random() * self.width as f64) as usize;
            let gy = (js_sys::Math::random() * self.height as f64) as usize;

            if (sx, sy) != (gx, gy) {
                self.start = (sx, sy);
                self.goal = (gx, gy);
                self.grid[sy * self.width + sx] = CellType::Empty as u8;
                self.grid[gy * self.width + gx] = CellType::Empty as u8;
                break;
            }
        }

        self.reset_render_grid();
    }

    /// Sets target goal manually (e.g. via canvas click event)
    pub fn set_goal(&mut self, goal_x: usize, goal_y: usize) -> bool {
        let idx = goal_y * self.width + goal_x;

        // Reject if target is a wall
        if self.grid[idx] == CellType::Wall as u8 {
            return false;
        }

        self.start = self.goal;
        self.goal = (goal_x, goal_y);
        self.reset_render_grid();
        true
    }

    /// Resets the visual grid buffer and clears previous algorithm runs
    fn reset_render_grid(&mut self) {
        // Force render_grid to match base grid state completely
        self.render_grid = self.grid.clone();

        // Set start & goal markers
        self.render_grid[self.start.1 * self.width + self.start.0] = CellType::Start as u8;
        self.render_grid[self.goal.1 * self.width + self.goal.0] = CellType::Goal as u8;

        self.closed_set.clear();
        self.path.clear();
        self.phase = AnimationPhase::Idle;
        self.anim_index = 0;
    }

    /// A* Pathfinding implementation using binary heap priority queue
    pub fn compute_path(&mut self, use_dijkstra: bool, enable_turn_penalty: bool) -> bool {
        self.reset_render_grid();

        let size = self.width * self.height;

        // Track g_score, parent, axis, and straight_count for each cell
        let mut g_score = vec![u32::MAX; size];
        let mut parent = vec![usize::MAX; size];
        let mut node_axis = vec![Axis::None; size];
        let mut node_straight_count = vec![0u8; size];

        let mut open_set = BinaryHeap::new();

        let start_idx = self.start.1 * self.width + self.start.0;
        let goal_idx = self.goal.1 * self.width + self.goal.0;

        self.enable_turn_penalty = enable_turn_penalty;
        let turn_penalty = if self.enable_turn_penalty {
            TURN_PENALTY
        } else {
            0
        };

        g_score[start_idx] = 0;
        open_set.push(AStarNode {
            cost: self.heuristic(self.start.0, self.start.1, use_dijkstra),
            position: start_idx,
            axis: Axis::None,
            straight_count: 0,
        });

        let mut found = false;

        while let Some(AStarNode {
            cost: _,
            position,
            axis: current_axis,
            straight_count,
        }) = open_set.pop()
        {
            if position == goal_idx {
                found = true;
                break;
            }

            let curr_x = position % self.width;
            let curr_y = position / self.width;

            self.closed_set.push((curr_x, curr_y));

            // Neighbor definitions with their respective movement axis
            let neighbors = [
                (curr_x as isize, curr_y as isize - 1, Axis::Vertical), // Up
                (curr_x as isize + 1, curr_y as isize, Axis::Horizontal), // Right
                (curr_x as isize, curr_y as isize + 1, Axis::Vertical), // Down
                (curr_x as isize - 1, curr_y as isize, Axis::Horizontal), // Left
            ];

            for (nx, ny, move_axis) in neighbors {
                if nx >= 0 && nx < self.width as isize && ny >= 0 && ny < self.height as isize {
                    let nx = nx as usize;
                    let ny = ny as usize;
                    let n_idx = ny * self.width + nx;

                    // Skip wall obstacles
                    if self.grid[n_idx] == CellType::Wall as u8 {
                        continue;
                    }

                    // Base movement cost between adjacent grid cells
                    let mut step_cost = 1u32;
                    let next_straight_count: u8;

                    if current_axis != Axis::None {
                        if move_axis == current_axis {
                            // Continuing along the same axis
                            next_straight_count = straight_count + 1;
                        } else {
                            // Turning onto a different axis
                            next_straight_count = 1;

                            // Case 1 & Case 2: Apply penalty if the bot moved 2 or more steps on previous axis
                            if straight_count >= 2 {
                                step_cost += turn_penalty;
                            }
                        }
                    } else {
                        // First movement step from start position
                        next_straight_count = 1;
                    }

                    let tentative_g = g_score[position] + step_cost;

                    if tentative_g < g_score[n_idx] {
                        parent[n_idx] = position;
                        g_score[n_idx] = tentative_g;
                        node_axis[n_idx] = move_axis;
                        node_straight_count[n_idx] = next_straight_count;

                        let f_score = tentative_g + self.heuristic(nx, ny, use_dijkstra);

                        open_set.push(AStarNode {
                            cost: f_score,
                            position: n_idx,
                            axis: move_axis,
                            straight_count: next_straight_count,
                        });
                    }
                }
            }
        }

        if found {
            let mut curr = goal_idx;
            while curr != usize::MAX {
                let x = curr % self.width;
                let y = curr / self.width;
                self.path.push((x, y));
                curr = parent[curr];
            }
            self.path.reverse();
            self.phase = AnimationPhase::ExploringClosedSet;
            self.anim_index = 0;
            true
        } else {
            false
        }
    }

    /// Computes the path instantly without animation state sequence
    pub fn compute_path_instant(&mut self, use_dijkstra: bool, enable_turn_penalty: bool) -> bool {
        // 1. First, reset render_grid to match the core world grid
        // (this clears old paths, visited cells, etc.)
        for i in 0..self.grid.len() {
            self.render_grid[i] = self.grid[i];
        }

        // 2. Ensure start and goal positions are correctly marked in render_grid
        let start_idx = self.start.1 * self.width + self.start.0;
        let goal_idx = self.goal.1 * self.width + self.goal.0;
        self.render_grid[start_idx] = CellType::Start as u8;
        self.render_grid[goal_idx] = CellType::Goal as u8;

        // 3. Compute path via standard logic
        let path_found = self.compute_path(use_dijkstra, enable_turn_penalty);

        if path_found {
            // 4. Instantly mark explored nodes
            for &(cx, cy) in &self.closed_set {
                let idx = cy * self.width + cx;
                if self.grid[idx] == CellType::Empty as u8
                    && (cx, cy) != self.start
                    && (cx, cy) != self.goal
                {
                    self.render_grid[idx] = CellType::Visited as u8;
                }
            }

            // 5. Instantly mark shortest path nodes
            for &(px, py) in &self.path {
                let idx = py * self.width + px;
                if (px, py) != self.start && (px, py) != self.goal {
                    self.render_grid[idx] = CellType::Path as u8;
                }
            }

            // Skip animation phase
            self.phase = AnimationPhase::Idle;
        }

        path_found
    }

    /// Manhattan distance heuristic h(n) (returns 0 for Dijkstra)
    fn heuristic(&self, x: usize, y: usize, use_dijkstra: bool) -> u32 {
        if use_dijkstra {
            return 0;
        }

        let dx = (self.goal.0 as isize - x as isize).abs() as u32;
        let dy = (self.goal.1 as isize - y as isize).abs() as u32;

        let mut h = dx + dy;

        // Add estimated turn cost if the path requires both X and Y movement
        if dx > 0 && dy > 0 && self.enable_turn_penalty {
            h += TURN_PENALTY; // Admissible heuristic adjustment
        }

        h
    }

    /// Advances internal step state machine for requestAnimationFrame loop
    pub fn update_animation_step(&mut self) -> bool {
        match self.phase {
            AnimationPhase::ExploringClosedSet => {
                if self.anim_index < self.closed_set.len() {
                    let (cx, cy) = self.closed_set[self.anim_index];
                    let idx = cy * self.width + cx;

                    // Ensure we ONLY draw 'Visited' on Empty tiles (not Wall, Start, or Goal)
                    if self.grid[idx] == CellType::Empty as u8
                        && (cx, cy) != self.start
                        && (cx, cy) != self.goal
                    {
                        self.render_grid[idx] = CellType::Visited as u8;
                    }
                    self.anim_index += 1;
                } else {
                    self.phase = AnimationPhase::DrawingPath;
                    self.anim_index = 0;
                }
            }
            AnimationPhase::DrawingPath => {
                if self.anim_index < self.path.len() {
                    let (px, py) = self.path[self.anim_index];
                    let idx = py * self.width + px;

                    if (px, py) != self.start && (px, py) != self.goal {
                        self.render_grid[idx] = CellType::Path as u8;
                    }
                    self.anim_index += 1;
                } else {
                    self.phase = AnimationPhase::MovingBot;
                    self.anim_index = 0;
                }
            }
            AnimationPhase::MovingBot => {
                if self.anim_index < self.path.len() {
                    let (bx, by) = self.path[self.anim_index];

                    // Clear previous bot position off render_grid to empty/path
                    let prev_idx = self.start.1 * self.width + self.start.0;
                    if self.start != self.goal {
                        self.render_grid[prev_idx] = CellType::Path as u8;
                    }

                    self.start = (bx, by);
                    let current_idx = by * self.width + bx;
                    self.render_grid[current_idx] = CellType::Start as u8;

                    self.anim_index += 1;
                } else {
                    self.phase = AnimationPhase::Idle;
                }
            }
            AnimationPhase::Idle => return false,
        }
        true
    }

    // --- Direct Memory Accessors for JavaScript Interop ---

    /// Pointer to the render grid raw slice in Wasm memory
    pub fn render_grid_ptr(&self) -> *const u8 {
        self.render_grid.as_ptr()
    }

    pub fn path_length(&self) -> usize {
        if self.path.is_empty() {
            0
        } else {
            self.path.len() - 1
        }
    }

    pub fn closed_set_count(&self) -> usize {
        self.closed_set.len()
    }

    pub fn start_x(&self) -> usize {
        self.start.0
    }
    pub fn start_y(&self) -> usize {
        self.start.1
    }
    pub fn goal_x(&self) -> usize {
        self.goal.0
    }
    pub fn goal_y(&self) -> usize {
        self.goal.1
    }
    pub fn is_animating(&self) -> bool {
        self.phase != AnimationPhase::Idle
    }
}

// $ cargo check                        # Verify Rust code compilation
// $ wasm-pack build --target web       # Compile Wasm & auto-generate pkg/
