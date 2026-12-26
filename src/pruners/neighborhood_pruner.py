from src.pruners.utils import prune_cfg_preserving_virtual_paths
from src.pruners.base_pruner import BasePruner
from src.pruners.cfg_traversal import (
    apply_seed_connection_mode,
    source_interval_block_and_boundaries,
    traverse_cfg,
)

class NeighborhoodPruner(BasePruner):
    """Bounded directional neighborhood around the seed nodes.

    `hops` remains the backwards-compatible shorthand for a symmetric
    neighborhood. `forward_hops` and `backward_hops` can be set independently.
    """

    def __init__(
        self,
        hops=2,
        seed_connection="independent",
        max_extra_nodes=None,
        forward_hops=None,
        backward_hops=None,
    ):
        if type(hops) is not int or hops < 0:
            raise ValueError("hops must be a non-negative integer")
        if forward_hops is None:
            forward_hops = hops
        if backward_hops is None:
            backward_hops = hops
        self._validate_hops(forward_hops, "forward_hops")
        self._validate_hops(backward_hops, "backward_hops")

        if seed_connection == "boundary_block_bounded":
            if type(max_extra_nodes) is not int or max_extra_nodes < 0:
                raise ValueError("max_extra_nodes must be a non-negative integer")

        self.hops = hops
        self.forward_hops = forward_hops
        self.backward_hops = backward_hops
        self.seed_connection = seed_connection
        self.max_extra_nodes = max_extra_nodes

        if forward_hops == backward_hops:
            self.export_name = "neighborhood_{}hop".format(forward_hops)
        else:
            self.export_name = "neighborhood_f{}_b{}".format(forward_hops, backward_hops)
        if seed_connection != "independent":
            self.export_name += "__{}".format(seed_connection)
        if seed_connection == "boundary_block_bounded":
            self.export_name += "_{}".format(max_extra_nodes)

    @staticmethod
    def _validate_hops(value, name):
        if type(value) is not int or value < 0:
            raise ValueError("{} must be a non-negative integer".format(name))

    def prune(self, sample):
        seed_nodes = list(sample.seed_nodes or ())

        if self.seed_connection == "source_interval_block":
            block_nodes, first_boundary, last_boundary = source_interval_block_and_boundaries(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
            )
            traversal_seeds = {last_boundary} if last_boundary is not None else set()
            forward_nodes = traverse_cfg(
                cfg=sample.cfg,
                seed_nodes=traversal_seeds,
                function_nodes=sample.function_nodes,
                direction="forward",
                max_ast_hops=self.forward_hops,
            )
            backward_nodes = traverse_cfg(
                cfg=sample.cfg,
                seed_nodes=traversal_seeds,
                function_nodes=sample.function_nodes,
                direction="backward",
                max_ast_hops=self.backward_hops,
            )
            keep_nodes = set(block_nodes) | forward_nodes | backward_nodes
            connection_info = {
                "mode": self.seed_connection,
                "boundary_found": last_boundary is not None,
                "block_node_count": len(block_nodes),
                "traversal_seed_count": len(traversal_seeds),
                "extra_nodes": len(set(block_nodes) - set(seed_nodes)),
                "fallback_reason": None if block_nodes else "no_valid_source_order_seeds",
                "seed_policy": "retain_block_traverse_from_last_boundary",
                "first_boundary": first_boundary,
                "last_boundary": last_boundary,
                "forward_node_count": len(forward_nodes),
                "backward_node_count": len(backward_nodes),
            }
        else:
            forward_nodes = traverse_cfg(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
                direction="forward",
                max_ast_hops=self.forward_hops,
            )
            backward_nodes = traverse_cfg(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
                direction="backward",
                max_ast_hops=self.backward_hops,
            )
            base_keep_nodes = forward_nodes | backward_nodes
            keep_nodes, connection_info = apply_seed_connection_mode(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
                base_keep_nodes=base_keep_nodes,
                mode=self.seed_connection,
                max_extra_nodes=self.max_extra_nodes,
            )
            connection_info["forward_node_count"] = len(forward_nodes)
            connection_info["backward_node_count"] = len(backward_nodes)

        sample.pruned_cfg = prune_cfg_preserving_virtual_paths(sample.cfg, keep_nodes)
        try:
            sample.pruning_info = {
                "pruner": "neighborhood",
                "hops": self.hops,
                "forward_hops": self.forward_hops,
                "backward_hops": self.backward_hops,
                "seed_connection": self.seed_connection,
                "max_extra_nodes": self.max_extra_nodes,
                "kept_node_count": len(keep_nodes),
                **connection_info,
            }
        except (AttributeError, TypeError):
            pass
        return sample
