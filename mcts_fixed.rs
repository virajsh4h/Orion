// ============================================================
// MCTS FOR LLM REASONING — RUST IMPLEMENTATION (Production-Ready)
// ============================================================
// Compile: rustc -C opt-level=3 -C target-cpu=apple-m1 mcts.rs -o mcts
// Or: RUSTFLAGS="-C target-cpu=apple-m1" cargo run --release

use std::time::Instant;

// ------------------------------------------------------------------
// CONFIGURATION
// ------------------------------------------------------------------
const VOCAB_SIZE: usize = 1000;
const SEQ_LENGTH: usize = 5;
const C_PUCT: f32 = 1.414;
const OPTIMAL_SEQ: [u16; 5] = [7, 23, 41, 55, 89];

// ------------------------------------------------------------------
// RANDOM NUMBER GENERATOR (LCG)
// ------------------------------------------------------------------
static mut RAND_STATE: u32 = 42;

fn rand_f32() -> f32 {
    unsafe {
        RAND_STATE = RAND_STATE.wrapping_mul(1103515245).wrapping_add(12345);
        (RAND_STATE as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

fn rand_u32(max: u32) -> u32 {
    unsafe {
        RAND_STATE = RAND_STATE.wrapping_mul(1103515245).wrapping_add(12345);
        RAND_STATE % max
    }
}

// ------------------------------------------------------------------
// REWARD FUNCTION (synthetic, matches Python version)
// ------------------------------------------------------------------
fn compute_reward(seq: &[u16]) -> f32 {
    let mut reward = 0.0f32;
    for (i, &token) in seq.iter().enumerate() {
        if i < OPTIMAL_SEQ.len() && token == OPTIMAL_SEQ[i] {
            reward += 10.0 * (i as f32 + 1.0);
        } else {
            reward += rand_f32() * 2.0;
        }
    }
    reward += rand_f32() * 5.0;
    reward
}

// ------------------------------------------------------------------
// NODE (Arena-allocated)
// ------------------------------------------------------------------
#[derive(Clone, Copy)]
struct Node {
    parent: usize,
    first_child: usize,
    n_children: usize,
    token: u16,
    depth: u8,
    q: f32,
    n: f32,
}

impl Node {
    fn new(parent: usize, token: u16, depth: u8) -> Self {
        Node {
            parent,
            first_child: 0,
            n_children: 0,
            token,
            depth,
            q: 0.0,
            n: 0.0,
        }
    }
}

// ------------------------------------------------------------------
// ARENA
// ------------------------------------------------------------------
struct Arena {
    nodes: Vec<Node>,
}

impl Arena {
    fn new(capacity: usize) -> Self {
        let mut nodes = Vec::with_capacity(capacity);
        nodes.push(Node::new(0, 0, 0));
        Arena { nodes }
    }

    fn alloc(&mut self, parent: usize, token: u16, depth: u8) -> usize {
        let idx = self.nodes.len();
        self.nodes.push(Node::new(parent, token, depth));
        idx
    }

    fn get(&self, idx: usize) -> &Node {
        &self.nodes[idx]
    }

    fn get_mut(&mut self, idx: usize) -> &mut Node {
        &mut self.nodes[idx]
    }
}

// ------------------------------------------------------------------
// UCB1 — SCALAR VERSION
// ------------------------------------------------------------------
fn select_best_child_scalar(arena: &Arena, parent_idx: usize, c: f32) -> usize {
    let parent = arena.get(parent_idx);
    let parent_n = parent.n.max(1.0);
    let ln_parent = parent_n.ln();

    let first = parent.first_child;
    let n_children = parent.n_children;

    let mut best_idx = first;
    let mut best_score = f32::NEG_INFINITY;

    for i in 0..n_children {
        let child_idx = first + i;
        let child = arena.get(child_idx);

        let score = if child.n == 0.0 {
            f32::INFINITY
        } else {
            let exploitation = child.q / child.n;
            let exploration = c * (ln_parent / child.n).sqrt();
            exploitation + exploration
        };

        if score > best_score {
            best_score = score;
            best_idx = child_idx;
        }
    }

    best_idx
}

// ------------------------------------------------------------------
// MCTS ENGINE
// ------------------------------------------------------------------
struct MCTS {
    arena: Arena,
    root: usize,
    vocab_size: usize,
    seq_length: usize,
    c_puct: f32,
}

impl MCTS {
    fn new(vocab_size: usize, seq_length: usize, c_puct: f32) -> Self {
        let capacity = 1 + vocab_size * seq_length * 100;
        MCTS {
            arena: Arena::new(capacity),
            root: 0,
            vocab_size,
            seq_length,
            c_puct,
        }
    }

    fn select(&self, node_idx: usize) -> usize {
        select_best_child_scalar(&self.arena, node_idx, self.c_puct)
    }

    fn expand(&mut self, node_idx: usize) {
        let node = self.arena.get(node_idx);
        let depth = node.depth;
        let first_child = self.arena.nodes.len();

        if depth as usize >= self.seq_length {
            return;
        }

        for token in 0..self.vocab_size {
            self.arena.alloc(node_idx, token as u16, depth + 1);
        }

        let node = self.arena.get_mut(node_idx);
        node.first_child = first_child;
        node.n_children = self.vocab_size;
    }

    fn simulate(&self, node_idx: usize) -> f32 {
        let mut seq = [0u16; SEQ_LENGTH];
        let mut pos = 0;
        let mut idx = node_idx;

        while idx != 0 {
            let node = self.arena.get(idx);
            seq[pos] = node.token;
            pos += 1;
            idx = node.parent;
        }

        let mut full_seq = [0u16; SEQ_LENGTH];
        for i in 0..pos {
            full_seq[i] = seq[pos - 1 - i];
        }

        while pos < self.seq_length {
            full_seq[pos] = rand_u32(self.vocab_size as u32) as u16;
            pos += 1;
        }

        compute_reward(&full_seq)
    }

    fn backpropagate(&mut self, mut node_idx: usize, reward: f32) {
        while node_idx != 0 {
            let node = self.arena.get_mut(node_idx);
            node.n += 1.0;
            node.q += reward;
            node_idx = node.parent;
        }
        let root = self.arena.get_mut(0);
        root.n += 1.0;
    }

    fn search(&mut self, n_iterations: usize) -> Vec<u16> {
        if self.arena.get(self.root).n_children == 0 {
            self.expand(self.root);
        }

        for _ in 0..n_iterations {
            let mut node_idx = self.root;
            loop {
                let node = self.arena.get(node_idx);
                if node.n_children == 0 || (node.depth as usize) >= self.seq_length {
                    break;
                }
                node_idx = self.select(node_idx);
            }

            let node = self.arena.get(node_idx);
            if (node.depth as usize) < self.seq_length && node.n > 0.0 {
                if node.n_children == 0 {
                    self.expand(node_idx);
                }
                let first_child = self.arena.get(node_idx).first_child;
                node_idx = first_child;
            }

            let reward = self.simulate(node_idx);
            self.backpropagate(node_idx, reward);
        }

        let mut best_seq = Vec::with_capacity(self.seq_length);
        let mut node_idx = self.root;
        loop {
            let node = self.arena.get(node_idx);
            if node.n_children == 0 {
                break;
            }
            let mut best_child = node.first_child;
            let mut best_n = self.arena.get(best_child).n;
            for i in 1..node.n_children {
                let child_idx = node.first_child + i;
                let child_n = self.arena.get(child_idx).n;
                if child_n > best_n {
                    best_n = child_n;
                    best_child = child_idx;
                }
            }
            best_seq.push(self.arena.get(best_child).token);
            node_idx = best_child;
        }

        best_seq
    }
}

// ------------------------------------------------------------------
// BENCHMARKS
// ------------------------------------------------------------------
fn benchmark(vocab_size: usize, seq_length: usize, n_iterations: usize) -> f64 {
    let mut mcts = MCTS::new(vocab_size, seq_length, C_PUCT);
    let start = Instant::now();
    let _best_seq = mcts.search(n_iterations);
    start.elapsed().as_secs_f64()
}

fn main() {
    println!("{}", "=".repeat(60));
    println!("MCTS FOR LLM REASONING — RUST IMPLEMENTATION");
    println!("{}", "=".repeat(60));
    println!("Vocab size: {}, Sequence length: {}", VOCAB_SIZE, SEQ_LENGTH);
    println!("Optimal sequence: {:?}", OPTIMAL_SEQ);
    println!();

    // Warmup
    let _ = benchmark(VOCAB_SIZE, SEQ_LENGTH, 100);

    // Benchmark
    println!("BENCHMARKS");
    println!("{}", "-".repeat(40));
    for n_iter in [100, 500, 1000, 2000, 5000] {
        let elapsed = benchmark(VOCAB_SIZE, SEQ_LENGTH, n_iter);
        println!("Iter {:5}: {:.4f}s | {:.1f} iter/s", 
                 n_iter, elapsed, n_iter as f64 / elapsed);
    }

    // Verification
    println!();
    println!("VERIFICATION");
    println!("{}", "-".repeat(40));
    let mut mcts = MCTS::new(VOCAB_SIZE, SEQ_LENGTH, C_PUCT);
    let best_seq = mcts.search(5000);
    println!("Best sequence found: {:?}", best_seq);
    println!("Optimal sequence:    {:?}", OPTIMAL_SEQ);
    let match_first_3 = best_seq.len() >= 3 
        && best_seq[0] == OPTIMAL_SEQ[0] 
        && best_seq[1] == OPTIMAL_SEQ[1] 
        && best_seq[2] == OPTIMAL_SEQ[2];
    println!("Match first 3: {}", match_first_3);
}
