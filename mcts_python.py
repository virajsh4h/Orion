#!/usr/bin/env python3
"""
MCTS FOR LLM REASONING — PYTHON IMPLEMENTATION
===============================================
Save this as mcts_python.py and run:
    python3 mcts_python.py

This is the EXACT same algorithm as mcts_fixed.rs, in Python.
Compare the benchmark numbers to see the speedup.
"""

import numpy as np
import time
import math

# ------------------------------------------------------------------
# CONFIGURATION (must match Rust version)
# ------------------------------------------------------------------
VOCAB_SIZE = 1000
SEQ_LENGTH = 5
C_PUCT = 1.414
OPTIMAL_SEQ = [7, 23, 41, 55, 89]

np.random.seed(42)

# ------------------------------------------------------------------
# REWARD FUNCTION (must match Rust version)
# ------------------------------------------------------------------
def compute_reward(sequence):
    """Synthetic reward — same logic as Rust version."""
    reward = 0.0
    for i, token in enumerate(sequence):
        if i < len(OPTIMAL_SEQ) and token == OPTIMAL_SEQ[i]:
            reward += 10.0 * (i + 1)
        else:
            reward += np.random.randn() * 2.0
    reward += np.random.randn() * 5.0
    return reward

# ------------------------------------------------------------------
# MCTS NODE
# ------------------------------------------------------------------
class Node:
    __slots__ = ['parent', 'first_child', 'n_children', 'token', 'depth', 'q', 'n']

    def __init__(self, parent=0, token=0, depth=0):
        self.parent = parent
        self.first_child = 0
        self.n_children = 0
        self.token = token
        self.depth = depth
        self.q = 0.0
        self.n = 0.0

# ------------------------------------------------------------------
# ARENA (list-based, simulating Rust Vec)
# ------------------------------------------------------------------
class Arena:
    def __init__(self):
        self.nodes = [Node(0, 0, 0)]  # Root at index 0

    def alloc(self, parent, token, depth):
        idx = len(self.nodes)
        self.nodes.append(Node(parent, token, depth))
        return idx

    def get(self, idx):
        return self.nodes[idx]

# ------------------------------------------------------------------
# UCB1 SELECTION
# ------------------------------------------------------------------
def select_best_child(arena, parent_idx, c):
    parent = arena.get(parent_idx)
    parent_n = max(parent.n, 1.0)
    ln_parent = math.log(parent_n)

    first = parent.first_child
    n_children = parent.n_children

    best_idx = first
    best_score = float('-inf')

    for i in range(n_children):
        child_idx = first + i
        child = arena.get(child_idx)

        if child.n == 0.0:
            score = float('inf')
        else:
            exploitation = child.q / child.n
            exploration = c * math.sqrt(ln_parent / child.n)
            score = exploitation + exploration

        if score > best_score:
            best_score = score
            best_idx = child_idx

    return best_idx

# ------------------------------------------------------------------
# MCTS ENGINE
# ------------------------------------------------------------------
class MCTS:
    def __init__(self, vocab_size, seq_length, c_puct):
        self.arena = Arena()
        self.root = 0
        self.vocab_size = vocab_size
        self.seq_length = seq_length
        self.c_puct = c_puct

    def select(self, node_idx):
        return select_best_child(self.arena, node_idx, self.c_puct)

    def expand(self, node_idx):
        node = self.arena.get(node_idx)
        depth = node.depth
        first_child = len(self.arena.nodes)

        if depth >= self.seq_length:
            return

        for token in range(self.vocab_size):
            self.arena.alloc(node_idx, token, depth + 1)

        node = self.arena.nodes[node_idx]  # Re-get (Python objects are references)
        node.first_child = first_child
        node.n_children = self.vocab_size

    def simulate(self, node_idx):
        seq = []
        idx = node_idx
        while idx != 0:
            node = self.arena.get(idx)
            seq.append(node.token)
            idx = node.parent
        seq = list(reversed(seq))

        while len(seq) < self.seq_length:
            seq.append(np.random.randint(0, self.vocab_size))

        return compute_reward(seq)

    def backpropagate(self, node_idx, reward):
        while node_idx != 0:
            node = self.arena.nodes[node_idx]
            node.n += 1.0
            node.q += reward
            node_idx = node.parent
        self.arena.nodes[0].n += 1.0

    def search(self, n_iterations):
        if self.arena.get(self.root).n_children == 0:
            self.expand(self.root)

        for _ in range(n_iterations):
            node_idx = self.root
            while True:
                node = self.arena.get(node_idx)
                if node.n_children == 0 or node.depth >= self.seq_length:
                    break
                node_idx = self.select(node_idx)

            node = self.arena.get(node_idx)
            if node.depth < self.seq_length and node.n > 0.0:
                if node.n_children == 0:
                    self.expand(node_idx)
                node_idx = self.arena.get(node_idx).first_child

            reward = self.simulate(node_idx)
            self.backpropagate(node_idx, reward)

        best_seq = []
        node_idx = self.root
        while True:
            node = self.arena.get(node_idx)
            if node.n_children == 0:
                break
            best_child = node.first_child
            best_n = self.arena.get(best_child).n
            for i in range(1, node.n_children):
                child_idx = node.first_child + i
                child_n = self.arena.get(child_idx).n
                if child_n > best_n:
                    best_n = child_n
                    best_child = child_idx
            best_seq.append(self.arena.get(best_child).token)
            node_idx = best_child

        return best_seq

# ------------------------------------------------------------------
# BENCHMARK
# ------------------------------------------------------------------
def benchmark(vocab_size, seq_length, n_iterations):
    mcts = MCTS(vocab_size, seq_length, C_PUCT)
    start = time.perf_counter()
    best_seq = mcts.search(n_iterations)
    elapsed = time.perf_counter() - start
    return elapsed, best_seq

if __name__ == "__main__":
    print("=" * 60)
    print("MCTS FOR LLM REASONING — PYTHON IMPLEMENTATION")
    print("=" * 60)
    print(f"Vocab size: {VOCAB_SIZE}, Sequence length: {SEQ_LENGTH}")
    print(f"Optimal sequence: {OPTIMAL_SEQ}")
    print()

    # Warmup
    _, _ = benchmark(VOCAB_SIZE, SEQ_LENGTH, 100)

    # Benchmarks
    print("BENCHMARKS")
    print("-" * 40)
    for n_iter in [100, 500, 1000, 2000, 5000]:
        elapsed, best_seq = benchmark(VOCAB_SIZE, SEQ_LENGTH, n_iter)
        print(f"Iter {n_iter:5d}: {elapsed:.4f}s | {n_iter/elapsed:8.1f} iter/s")

    # Verification
    print()
    print("VERIFICATION")
    print("-" * 40)
    elapsed, best_seq = benchmark(VOCAB_SIZE, SEQ_LENGTH, 5000)
    print(f"Best sequence found: {best_seq}")
    print(f"Optimal sequence:    {OPTIMAL_SEQ}")
    match_first_3 = len(best_seq) >= 3 and best_seq[0] == OPTIMAL_SEQ[0] and best_seq[1] == OPTIMAL_SEQ[1] and best_seq[2] == OPTIMAL_SEQ[2]
    print(f"Match first 3: {match_first_3}")
