from abc import ABC, abstractmethod


class BaseGraphBuilder(ABC):
    """Common builder contract. Graph semantics belong in subclasses."""

    def __init__(self):
        self.nodes = []
        self.edges = []
        self.counter = 0
        self.reset_statistics()

    @abstractmethod
    def build(self, sample):
        raise NotImplementedError

    def reset_statistics(self):
        self.quality_stats = {
            "total_files": 0,
            "parse_success": 0,
            "parse_fail": 0,
            "empty_graph": 0,
        }
        # Retain every graph/pruning statistic used by the existing CFG pipeline.
        self.graph_stats = {
            "total_nodes": 0,
            "total_edges": 0,
            "max_nodes": 0,
            "max_edges": 0,
            "min_nodes": float("inf"),
            "min_edges": float("inf"),
            "total_target_nodes": 0,
            "target_detection_fail": 0,
            "total_pruned_nodes": 0,
            "total_pruned_edges": 0,
        }

    def update_graph_statistics(self):
        n_nodes, n_edges = len(self.nodes), len(self.edges)
        g = self.graph_stats
        g["total_nodes"] += n_nodes
        g["total_edges"] += n_edges
        g["max_nodes"] = max(g["max_nodes"], n_nodes)
        g["max_edges"] = max(g["max_edges"], n_edges)
        g["min_nodes"] = min(g["min_nodes"], n_nodes)
        g["min_edges"] = min(g["min_edges"], n_edges)

    def get_graph_stats(self):
        success = max(self.quality_stats["parse_success"], 1)
        g = self.graph_stats
        avg_nodes = g["total_nodes"] / success
        avg_edges = g["total_edges"] / success
        avg_pruned_nodes = g["total_pruned_nodes"] / success
        avg_pruned_edges = g["total_pruned_edges"] / success
        return {
            **g,
            "avg_nodes": avg_nodes,
            "avg_edges": avg_edges,
            "avg_pruned_nodes": avg_pruned_nodes,
            "avg_pruned_edges": avg_pruned_edges,
            "avg_target_nodes": g["total_target_nodes"] / success,
            "target_detection_rate": 1 - g["target_detection_fail"] / success,
            "node_reduction_ratio": avg_pruned_nodes / max(avg_nodes, 1),
            "edge_reduction_ratio": avg_pruned_edges / max(avg_edges, 1),
        }

    def get_quality_stats(self):
        total = max(self.quality_stats["total_files"], 1)
        return {
            **self.quality_stats,
            "parse_success_rate": self.quality_stats["parse_success"] / total,
            "parse_failure_rate": self.quality_stats["parse_fail"] / total,
        }

    def update_target_statistics(self, target_nodes):
        self.graph_stats["total_target_nodes"] += len(target_nodes)
        if not target_nodes:
            self.graph_stats["target_detection_fail"] += 1

    def update_pruning_statistics(self, before_nodes, after_nodes, before_edges, after_edges):
        self.graph_stats["total_pruned_nodes"] += before_nodes - after_nodes
        self.graph_stats["total_pruned_edges"] += before_edges - after_edges

    def visualize(self, graph):
        print("=" * 60, "\nNodes\n", "=" * 60, sep="")
        for node in graph["nodes"]:
            print(f"[{node.node_id}] {node.node_type:<20} line={node.lineno}")
        print("\n" + "=" * 60 + "\nEdges\n" + "=" * 60)
        for src, dst in graph["edges"]:
            print(f"{src} -> {dst}")

    def to_dot(self, graph):
        lines = ["digraph GRAPH {"]
        for node in graph["nodes"]:
            label = f"{node.node_id}\\n{node.node_type}\\nL{node.lineno}"
            lines.append(f'{node.node_id} [label="{label}"];')
        for src, dst in graph["edges"]:
            lines.append(f"{src} -> {dst};")
        lines.append("}")
        return "\n".join(lines)
