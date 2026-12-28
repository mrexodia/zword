//! Unified typed Call-Graph SCC fixed-point interprocedural engine.
//!
//! Replaces ad-hoc bounded-depth walks (`NESTED_DEPTH = 2`, 2-pass loops) with
//! an iterative Tarjan Strongly Connected Components decomposition over the
//! whole-image direct call graph, solving arbitrary monotonic per-function
//! summaries in callee-first (reverse topological) order to a fixed point
//! inside each SCC.

use std::collections::{HashMap, HashSet};

use crate::analysis::FunctionGraph;

/// Architecture-independent typed summary of a function's interprocedural
/// ABI and control-flow behavior.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FunctionSummary {
    /// Proven never to return to its caller on any reachable path.
    pub noreturn: bool,
    /// Callee stack-pointer adjustment on return (e.g. `ret N` on i386).
    pub stack_delta: Option<i16>,
    /// Bitmask of integer parameter registers read before written (slot 0 = bit 0).
    pub gpr_param_mask: u16,
    /// Bitmask of floating-point parameter registers read before written.
    pub float_param_mask: u8,
    /// Number of incoming stack argument words observed read.
    pub stack_param_words: u16,
    /// Bitmask of ABI-volatile registers proven preserved across the callee.
    pub kept_regs_mask: u16,
    /// Whether the function returns no value (`Some(true)` = void, `Some(false)` = non-void).
    pub returns_void: Option<bool>,
    /// Whether the function returns a floating-point value.
    pub returns_float: Option<bool>,
    /// Whether the function returns a 2-register integer pair (e.g. `edx:eax`).
    pub returns_pair: bool,
    /// Number of `st(0)` x87 stack entries consumed on entry.
    pub consumes_st0: u8,
    /// Whether the function exits via a tail-jump forwarder.
    pub tail_forwarder: bool,
}

/// Directed whole-program direct call graph over a set of analyzed functions.
#[derive(Debug, Clone, Default)]
pub struct CallGraph {
    nodes: Vec<u64>,
    index: HashMap<u64, usize>,
    edges: Vec<Vec<usize>>,
}

impl CallGraph {
    /// Build a direct call graph from analyzed `(entry_addr, FunctionGraph)`
    /// pairs, extracting both explicit `call_targets` and external direct
    /// branch/tail-call targets that land on another known function entry.
    pub fn from_graphs(graphs: &[(u64, FunctionGraph)]) -> Self {
        let mut nodes = Vec::with_capacity(graphs.len());
        let mut index = HashMap::with_capacity(graphs.len());
        for (addr, _) in graphs {
            if !index.contains_key(addr) {
                index.insert(*addr, nodes.len());
                nodes.push(*addr);
            }
        }
        let mut edges: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        for (addr, graph) in graphs {
            let Some(&u) = index.get(addr) else {
                continue;
            };
            let mut seen = HashSet::new();
            for &target in &graph.call_targets {
                if let Some(&v) = index.get(&target)
                    && seen.insert(v)
                {
                    edges[u].push(v);
                }
            }
            // Also pick up direct tail-jumps to another known function entry
            // (and PowerPC `bl` / `b` instructions whose targets aren't in
            // `call_targets`).
            let own_blocks: HashSet<u64> = graph.blocks.iter().map(|b| b.start).collect();
            for block in &graph.blocks {
                for &succ in &block.successors {
                    if !own_blocks.contains(&succ)
                        && let Some(&v) = index.get(&succ)
                        && seen.insert(v)
                    {
                        edges[u].push(v);
                    }
                }
                for rec in &block.instructions {
                    if rec.flow == "call" || rec.flow == "jump" {
                        for &succ in &rec.successors {
                            if !own_blocks.contains(&succ)
                                && let Some(&v) = index.get(&succ)
                                && seen.insert(v)
                            {
                                edges[u].push(v);
                            }
                        }
                    }
                }
            }
        }
        Self {
            nodes,
            index,
            edges,
        }
    }

    /// Build a call graph directly from an explicit adjacency list `(caller, callees)`.
    pub fn from_edges(adj: &[(u64, &[u64])]) -> Self {
        let mut nodes = Vec::with_capacity(adj.len());
        let mut index = HashMap::with_capacity(adj.len());
        for &(caller, callees) in adj {
            if !index.contains_key(&caller) {
                index.insert(caller, nodes.len());
                nodes.push(caller);
            }
            for &callee in callees {
                if !index.contains_key(&callee) {
                    index.insert(callee, nodes.len());
                    nodes.push(callee);
                }
            }
        }
        let mut edges: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        for &(caller, callees) in adj {
            let u = index[&caller];
            for &callee in callees {
                let v = index[&callee];
                if !edges[u].contains(&v) {
                    edges[u].push(v);
                }
            }
        }
        Self {
            nodes,
            index,
            edges,
        }
    }

    /// Number of function nodes in the call graph.
    #[allow(dead_code)]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// Compute Strongly Connected Components in **callee-first (reverse
    /// topological)** order using iterative Tarjan's algorithm (never overflows
    /// the host stack even on 200k-node call graphs).
    pub fn sccs_bottom_up(&self) -> Vec<Vec<u64>> {
        let n = self.nodes.len();
        let mut disc = vec![0u32; n];
        let mut low = vec![0u32; n];
        let mut on_stack = vec![false; n];
        let mut tarjan_stack: Vec<usize> = Vec::with_capacity(n.min(1024));
        let mut dfs_stack: Vec<(usize, usize)> = Vec::with_capacity(n.min(1024));
        let mut next_disc = 1u32;
        let mut sccs: Vec<Vec<u64>> = Vec::new();

        for start in 0..n {
            if disc[start] != 0 {
                continue;
            }
            disc[start] = next_disc;
            low[start] = next_disc;
            next_disc += 1;
            tarjan_stack.push(start);
            on_stack[start] = true;
            dfs_stack.push((start, 0));

            while let Some((u, edge_idx)) = dfs_stack.last_mut() {
                let u = *u;
                if *edge_idx < self.edges[u].len() {
                    let v = self.edges[u][*edge_idx];
                    *edge_idx += 1;
                    if disc[v] == 0 {
                        disc[v] = next_disc;
                        low[v] = next_disc;
                        next_disc += 1;
                        tarjan_stack.push(v);
                        on_stack[v] = true;
                        dfs_stack.push((v, 0));
                    } else if on_stack[v] {
                        low[u] = low[u].min(disc[v]);
                    }
                } else {
                    dfs_stack.pop();
                    if let Some(&(parent, _)) = dfs_stack.last() {
                        low[parent] = low[parent].min(low[u]);
                    }
                    if low[u] == disc[u] {
                        let mut comp = Vec::new();
                        while let Some(w) = tarjan_stack.pop() {
                            on_stack[w] = false;
                            comp.push(self.nodes[w]);
                            if w == u {
                                break;
                            }
                        }
                        sccs.push(comp);
                    }
                }
            }
        }
        // Tarjan naturally emits components in reverse topological order
        // (callees before callers).
        sccs
    }

    /// Whether node `addr` has a self-edge (`addr -> addr`).
    pub fn is_self_recursive(&self, addr: u64) -> bool {
        self.index
            .get(&addr)
            .is_some_and(|&u| self.edges[u].contains(&u))
    }

    /// Solve a monotonic summary `S` bottom-up across every SCC to a fixed
    /// point. Entries in `seeds` are treated as authoritative (never overwritten
    /// by `transfer`). Non-cyclic singleton SCCs are evaluated once; cyclic
    /// SCCs iterate up to `max_scc_rounds` until no member changes.
    pub fn solve_bottom_up<S, F>(
        &self,
        seeds: HashMap<u64, S>,
        max_scc_rounds: usize,
        mut transfer: F,
    ) -> HashMap<u64, S>
    where
        S: PartialEq,
        F: FnMut(u64, &HashMap<u64, S>) -> Option<S>,
    {
        let seeded: HashSet<u64> = seeds.keys().copied().collect();
        let mut results = seeds;
        let rounds_cap = max_scc_rounds.max(1);

        for scc in self.sccs_bottom_up() {
            let cyclic = scc.len() > 1 || (scc.len() == 1 && self.is_self_recursive(scc[0]));
            let max_rounds = if cyclic { rounds_cap } else { 1 };
            for _ in 0..max_rounds {
                let mut changed = false;
                for &addr in &scc {
                    if seeded.contains(&addr) {
                        continue;
                    }
                    if let Some(next) = transfer(addr, &results) {
                        let differs = results.get(&addr).is_none_or(|prev| prev != &next);
                        if differs {
                            results.insert(addr, next);
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tarjan_emits_callees_before_callers_and_groups_cycles() {
        // A(1) -> B(2) <-> C(3) -> D(4) -> E(5)
        let cg = CallGraph::from_edges(&[(1, &[2]), (2, &[3]), (3, &[2, 4]), (4, &[5]), (5, &[])]);
        let sccs = cg.sccs_bottom_up();
        let pos = |node: u64| {
            sccs.iter()
                .position(|c| c.contains(&node))
                .expect("node in scc")
        };
        assert!(pos(5) < pos(4));
        assert!(pos(4) < pos(2));
        assert_eq!(pos(2), pos(3), "mutual recursion must share an SCC");
        assert!(pos(2) < pos(1));
    }

    #[test]
    fn bottom_up_fixed_point_propagates_across_deep_chains_and_mutual_recursion() {
        // 5-hop forwarding chain: 1 -> 2 -> 3 -> 4 -> 5 -> 6 (seeded with mask 0x1f),
        // plus mutually recursive 10 <-> 11 where 11 reads bit 0 and calls 10,
        // and 10 reads bit 1 and calls 11 -> both converge to mask 0x3!
        let cg = CallGraph::from_edges(&[
            (1, &[2]),
            (2, &[3]),
            (3, &[4]),
            (4, &[5]),
            (5, &[6]),
            (6, &[]),
            (10, &[11]),
            (11, &[10]),
        ]);
        let mut seeds = HashMap::new();
        seeds.insert(6u64, 0x1fu16);

        let local_bits = |addr: u64| match addr {
            10 => 0b10u16,
            11 => 0b01u16,
            _ => 0u16,
        };
        let solved = cg.solve_bottom_up(seeds, 8, |addr, cur| {
            let mut mask = local_bits(addr);
            if let Some(&u) = cg.index.get(&addr) {
                for &v in &cg.edges[u] {
                    if let Some(&cm) = cur.get(&cg.nodes[v]) {
                        mask |= cm;
                    }
                }
            }
            Some(mask)
        });
        assert_eq!(
            solved[&1], 0x1f,
            "5-hop forwarding chain must fully converge"
        );
        assert_eq!(solved[&10], 0b11, "mutually recursive SCC must converge");
        assert_eq!(solved[&11], 0b11, "mutually recursive SCC must converge");
    }
}
