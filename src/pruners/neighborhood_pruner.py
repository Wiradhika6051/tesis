from src.pruners.utils import prune_cfg_preserving_virtual_paths
from dataset.pruners.base_pruner import BasePruner
from src.pruners.cfg_traversal import (
    apply_seed_connection_mode,
    source_interval_block_nodes,
    traverse_cfg,
)


class NeighborhoodPruner(BasePruner):

    def __init__(
        self,
        hops=2,
        seed_connection="independent",
        max_extra_nodes=None,
    ):
        if type(hops) is not int or hops < 0:
            raise ValueError(
                "hops must be a non-negative integer"
            )

        if seed_connection == "boundary_block_bounded":
            if (
                type(max_extra_nodes) is not int
                or max_extra_nodes < 0
            ):
                raise ValueError(
                    "max_extra_nodes must be a non-negative integer"
                )

        self.hops = hops
        self.seed_connection = seed_connection
        self.max_extra_nodes = max_extra_nodes

        self.export_name = "neighborhood_{}hop".format(hops)

        if seed_connection != "independent":
            self.export_name += "__{}".format(seed_connection)

        if seed_connection == "boundary_block_bounded":
            self.export_name += "_{}".format(max_extra_nodes)

    def prune(self, sample):
        # Keep the seed collection intact for boundary selection.
        seed_nodes = list(sample.seed_nodes or ())

        # source_interval_block changes the traversal's starting region:
        # the interval is one block, not a post-hoc addition to the result.
        if self.seed_connection == "source_interval_block":
            traversal_seeds = source_interval_block_nodes(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
            )
            reachable = traverse_cfg(
                cfg=sample.cfg,
                seed_nodes=traversal_seeds,
                function_nodes=sample.function_nodes,
                direction="undirected",
                max_ast_hops=self.hops,
            )
            keep_nodes = reachable
            connection_info = {
                "mode": self.seed_connection,
                "boundary_found": bool(traversal_seeds),
                "block_seed_count": len(traversal_seeds),
                "extra_nodes": len(set(traversal_seeds) - set(seed_nodes)),
                "fallback_reason": (
                    None if traversal_seeds else "no_valid_source_order_seeds"
                ),
                "seed_policy": "traversal_start_block",
            }
        else:
            # Preserve the original traversal and post-hoc modes unchanged.
            reachable = traverse_cfg(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
                direction="undirected",
                max_ast_hops=self.hops,
            )
            keep_nodes, connection_info = apply_seed_connection_mode(
                cfg=sample.cfg,
                seed_nodes=seed_nodes,
                function_nodes=sample.function_nodes,
                base_keep_nodes=reachable,
                mode=self.seed_connection,
                max_extra_nodes=self.max_extra_nodes,
            )

        # Step 3: reconstruct the pruned CFG as before.
        sample.pruned_cfg = prune_cfg_preserving_virtual_paths(
            sample.cfg,
            keep_nodes,
        )

        # Preserve experiment diagnostics where the sample permits it.
        try:
            sample.pruning_info = {
                "pruner": "neighborhood",
                "hops": self.hops,
                "seed_connection": self.seed_connection,
                "max_extra_nodes": self.max_extra_nodes,
                "kept_node_count": len(keep_nodes),
                **connection_info
            }
        except (AttributeError, TypeError):
            pass

        return sample