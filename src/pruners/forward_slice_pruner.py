from src.pruners.utils import prune_cfg_preserving_virtual_paths
from src.pruners.base_pruner import BasePruner
from src.pruners.cfg_traversal import (
    apply_seed_connection_mode,
    source_interval_block_and_boundaries,
    traverse_cfg,
)

class ForwardSlicePruner(BasePruner):
    """Directional reachability pruning with optional hop/context limits.

    max_hops=None preserves the previous unlimited primary traversal.
    backward_context_hops=0 preserves the previous behavior; positive values add
    bounded context from the opposite direction, measured from the seeds.
    """

    def __init__(
        self,
        seed_connection="independent",
        max_extra_nodes=None,
        max_hops=None,
        backward_context_hops=0,
    ):
        self._validate_hops(max_hops, "max_hops")
        self._validate_hops(backward_context_hops, "backward_context_hops")

        if seed_connection == "boundary_block_bounded":
            if type(max_extra_nodes) is not int or max_extra_nodes < 0:
                raise ValueError("max_extra_nodes must be a non-negative integer")

        self.seed_connection = seed_connection
        self.max_extra_nodes = max_extra_nodes
        self.max_hops = max_hops
        self.backward_context_hops = backward_context_hops

        self.export_name = "forward_slicing"
        if max_hops is not None:
            self.export_name += "__hops_{}".format(max_hops)
        if backward_context_hops:
            self.export_name += "__backward_context_hops_{}".format(backward_context_hops)
        if seed_connection != "independent":
            self.export_name += "__{}".format(seed_connection)
        if seed_connection == "boundary_block_bounded":
            self.export_name += "_{}".format(max_extra_nodes)

    @staticmethod
    def _validate_hops(value, name):
        if value is None:
            return
        if type(value) is not int or value < 0:
            raise ValueError("{} must be a non-negative integer or None".format(name))

    def prune(self, sample):
        seed_nodes = list(sample.seed_nodes or ())

        if self.seed_connection == "source_interval_block":
            block_nodes, first_boundary, last_boundary = source_interval_block_and_boundaries(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
            )
            traversal_seeds = {last_boundary} if last_boundary is not None else set()
            primary_nodes = traverse_cfg(
                cfg=sample.cfg,
                seed_nodes=traversal_seeds,
                function_nodes=sample.function_nodes,
                direction="forward",
                max_ast_hops=self.max_hops,
            )
            context_nodes = set()
            if self.backward_context_hops > 0:
                context_nodes = traverse_cfg(
                    cfg=sample.cfg,
                    seed_nodes=traversal_seeds,
                    function_nodes=sample.function_nodes,
                    direction="backward",
                    max_ast_hops=self.backward_context_hops,
                )
            keep_nodes = set(block_nodes) | primary_nodes | context_nodes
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
                "primary_node_count": len(primary_nodes),
                "context_node_count": len(context_nodes),
            }
        else:
            primary_nodes = traverse_cfg(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
                direction="forward",
                max_ast_hops=self.max_hops,
            )
            context_nodes = set()
            if self.backward_context_hops > 0:
                context_nodes = traverse_cfg(
                    cfg=sample.cfg,
                    seed_nodes=seed_nodes,
                    function_nodes=sample.function_nodes,
                    direction="backward",
                    max_ast_hops=self.backward_context_hops,
                )
            base_keep_nodes = primary_nodes | context_nodes
            keep_nodes, connection_info = apply_seed_connection_mode(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
                base_keep_nodes=base_keep_nodes,
                mode=self.seed_connection,
                max_extra_nodes=self.max_extra_nodes,
            )
            connection_info["primary_node_count"] = len(primary_nodes)
            connection_info["context_node_count"] = len(context_nodes)

        sample.pruned_cfg = prune_cfg_preserving_virtual_paths(sample.cfg, keep_nodes)
        try:
            sample.pruning_info = {
                "pruner": "forward_slice",
                "seed_connection": self.seed_connection,
                "max_extra_nodes": self.max_extra_nodes,
                "max_hops": self.max_hops,
                "backward_context_hops": self.backward_context_hops,
                "kept_node_count": len(keep_nodes),
                **connection_info,
            }
        except (AttributeError, TypeError):
            pass
        return sample
