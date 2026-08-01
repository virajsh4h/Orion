// ============================================================
// DETERMINISTIC TRACED MCTS — RUST VERSION
// ============================================================
// Must produce IDENTICAL traces to Python version.
// Compile: rustc -C opt-level=3 -C target-cpu=apple-m1 mcts_traced.rs -o mcts_traced

use std::fs::File;
use std::io::Write;

// ------------------------------------------------------------------
// CONFIGURATION
// ------------------------------------------------------------------
const VOCAB_SIZE: usize = 4;
const SEQ_LENGTH: usize = 3;
const C_PUCT: f32 = 1.414;
const OPTIMAL_SEQ: [u16; 3] = [2, 1, 3];

// ------------------------------------------------------------------
// LCG RNG — MUST MATCH PYTHON EXACTLY
// ------------------------------------------------------------------
static mut RAND_STATE: u32 = 42;

fn reset_rng(seed: u32) {
    unsafe { RAND_STATE = seed; }
}

fn rand_u32(max_val: u32) -> u32 {
    unsafe {
        RAND_STATE = RAND_STATE.wrapping_mul(1103515245).wrapping_add(12345);
        RAND_STATE % max_val
    }
}

// ------------------------------------------------------------------
// DETERMINISTIC REWARD
// ------------------------------------------------------------------
fn compute_reward(sequence: &[u16]) -> f32 {
    let mut reward = 0.0f32;
    for (i, &token) in sequence.iter().enumerate() {
        if i < OPTIMAL_SEQ.len() && token == OPTIMAL_SEQ[i] {
            reward += 10.0;
        }
    }
    reward
}

fn deterministic_rollout(partial_seq: &[u16], seq_length: usize) -> Vec<u16> {
    let mut seq = partial_seq.to_vec();
    while seq.len() < seq_length {
        seq.push(0);
    }
    seq
}

// ------------------------------------------------------------------
// NODE + ARENA
// ------------------------------------------------------------------
#[derive(Clone, Copy, Debug)]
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

struct Arena {
    nodes: Vec<Node>,
}

impl Arena {
    fn new() -> Self {
        let mut nodes = Vec::with_capacity(1000);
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
// UCB1 SELECTION
// ------------------------------------------------------------------
fn select_best_child(arena: &Arena, parent_idx: usize, c: f32) -> usize {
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
// TRACE STRUCTURES
// ------------------------------------------------------------------
#[derive(Debug)]
struct TraceEntry {
    iteration: usize,
    selection_path: Vec<usize>,
    expanded: bool,
    simulation_node: usize,
    rollout_sequence: Vec<u16>,
    reward: f32,
    updated_nodes: Vec<UpdatedNode>,
}

#[derive(Debug)]
struct UpdatedNode {
    node_idx: usize,
    token: u16,
    n: f32,
    q: f32,
}

// ------------------------------------------------------------------
// MCTS WITH TRACE LOGGING
// ------------------------------------------------------------------
struct TracedMCTS {
    arena: Arena,
    root: usize,
    vocab_size: usize,
    seq_length: usize,
    c_puct: f32,
    trace: Vec<TraceEntry>,
    trace_limit: usize,
}

impl TracedMCTS {
    fn new(vocab_size: usize, seq_length: usize, c_puct: f32, trace_limit: usize) -> Self {
        TracedMCTS {
            arena: Arena::new(),
            root: 0,
            vocab_size,
            seq_length,
            c_puct,
            trace: Vec::new(),
            trace_limit,
        }
    }

    fn select(&self, node_idx: usize) -> usize {
        select_best_child(&self.arena, node_idx, self.c_puct)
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

    fn simulate(&self, node_idx: usize) -> (f32, Vec<u16>) {
        let mut seq = Vec::new();
        let mut idx = node_idx;

        while idx != 0 {
            let node = self.arena.get(idx);
            seq.push(node.token);
            idx = node.parent;
        }

        seq.reverse();
        let full_seq = deterministic_rollout(&seq, self.seq_length);
        let reward = compute_reward(&full_seq);
        (reward, full_seq)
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

        for iter_num in 0..n_iterations {
            // SELECTION
            let mut node_idx = self.root;
            let mut path = vec![0usize];

            loop {
                let node = self.arena.get(node_idx);
                if node.n_children == 0 || (node.depth as usize) >= self.seq_length {
                    break;
                }
                node_idx = self.select(node_idx);
                path.push(node_idx);
            }

            // EXPANSION
            let node = self.arena.get(node_idx);
            let mut expanded = false;
            if (node.depth as usize) < self.seq_length && node.n > 0.0 {
                if node.n_children == 0 {
                    self.expand(node_idx);
                    expanded = true;
                }
                node_idx = self.arena.get(node_idx).first_child;
                path.push(node_idx);
            }

            // SIMULATION
            let (reward, rollout_seq) = self.simulate(node_idx);

            // BACKPROP
            self.backpropagate(node_idx, reward);

            // TRACE
            if iter_num < self.trace_limit {
                let mut updated_nodes = Vec::new();
                for &nidx in &path {
                    let n = self.arena.get(nidx);
                    updated_nodes.push(UpdatedNode {
                        node_idx: nidx,
                        token: n.token,
                        n: n.n,
                        q: n.q,
                    });
                }
                self.trace.push(TraceEntry {
                    iteration: iter_num,
                    selection_path: path,
                    expanded,
                    simulation_node: node_idx,
                    rollout_sequence: rollout_seq,
                    reward,
                    updated_nodes,
                });
            }
        }

        // Extract best sequence
        let mut best_seq = Vec::new();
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
// JSON OUTPUT
// ------------------------------------------------------------------
fn write_trace_json(mcts: &TracedMCTS, best_seq: &[u16], filename: &str) {
    let mut output = String::new();
    output.push_str("{\n");
    output.push_str("  \"config\": {\n");
    output.push_str(&format!("    \"vocab_size\": {},\n", VOCAB_SIZE));
    output.push_str(&format!("    \"seq_length\": {},\n", SEQ_LENGTH));
    output.push_str(&format!("    \"c_puct\": {},\n", C_PUCT));
    output.push_str("    \"optimal_seq\": [2, 1, 3],\n");
    output.push_str("    \"rng_seed\": 42\n");
    output.push_str("  },\n");
    output.push_str("  \"best_sequence\": [");
    for (i, &token) in best_seq.iter().enumerate() {
        if i > 0 { output.push_str(", "); }
        output.push_str(&token.to_string());
    }
    output.push_str("],\n");
    output.push_str("  \"trace\": [\n");

    for (i, entry) in mcts.trace.iter().enumerate() {
        if i > 0 { output.push_str(",\n"); }
        output.push_str("    {\n");
        output.push_str(&format!("      \"iteration\": {},\n", entry.iteration));

        output.push_str("      \"selection_path\": [");
        for (j, &idx) in entry.selection_path.iter().enumerate() {
            if j > 0 { output.push_str(", "); }
            output.push_str(&idx.to_string());
        }
        output.push_str("],\n");

        output.push_str(&format!("      \"expanded\": {},\n", entry.expanded));
        output.push_str(&format!("      \"simulation_node\": {},\n", entry.simulation_node));

        output.push_str("      \"rollout_sequence\": [");
        for (j, &token) in entry.rollout_sequence.iter().enumerate() {
            if j > 0 { output.push_str(", "); }
            output.push_str(&token.to_string());
        }
        output.push_str("],\n");

        output.push_str(&format!("      \"reward\": {},\n", entry.reward));

        output.push_str("      \"updated_nodes\": [\n");
        for (j, node) in entry.updated_nodes.iter().enumerate() {
            if j > 0 { output.push_str(",\n"); }
            output.push_str("        {\n");
            output.push_str(&format!("          \"node_idx\": {},\n", node.node_idx));
            output.push_str(&format!("          \"token\": {},\n", node.token));
            output.push_str(&format!("          \"n\": {},\n", node.n));
            output.push_str(&format!("          \"q\": {}\n", node.q));
            output.push_str("        }");
        }
        output.push_str("\n      ]\n");
        output.push_str("    }");
    }

    output.push_str("\n  ]\n");
    output.push_str("}\n");

    let mut file = File::create(filename).unwrap();
    file.write_all(output.as_bytes()).unwrap();
}

// ------------------------------------------------------------------
// MAIN
// ------------------------------------------------------------------
fn main() {
    println!("{}", "=".repeat(60));
    println!("DETERMINISTIC TRACED MCTS — RUST");
    println!("{}", "=".repeat(60));
    println!("Vocab size: {}, Sequence length: {}", VOCAB_SIZE, SEQ_LENGTH);
    println!("Optimal sequence: {:?}", OPTIMAL_SEQ);
    println!();

    reset_rng(42);
    let mut mcts = TracedMCTS::new(VOCAB_SIZE, SEQ_LENGTH, C_PUCT, 10);
    let best_seq = mcts.search(100);

    println!("Best sequence found: {:?}", best_seq);
    println!("Optimal sequence:    {:?}", OPTIMAL_SEQ);
    println!("Found optimal: {}", best_seq == OPTIMAL_SEQ.to_vec());
    println!();

    // Print trace
    for entry in &mcts.trace {
        println!("\n--- Iteration {} ---", entry.iteration);
        println!("  Selection path: {:?}", entry.selection_path);
        println!("  Expanded: {}", entry.expanded);
        println!("  Rollout: {:?} → reward = {}", entry.rollout_sequence, entry.reward);
        println!("  Updated nodes (first 3):");
        for node_info in entry.updated_nodes.iter().take(3) {
            println!("    Node {} (token={}): n={:.0}, q={:.1}", 
                     node_info.node_idx, node_info.token, node_info.n, node_info.q);
        }
    }

    // Write JSON
    write_trace_json(&mcts, &best_seq, "trace_rust.json");
    println!("\n✓ Rust trace saved to: trace_rust.json");
    println!("  Trace entries: {}", mcts.trace.len());
}
