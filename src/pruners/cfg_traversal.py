from collections import deque


VALID_DIRECTIONS = {"forward", "backward", "undirected"}
VALID_SEED_CONNECTION_MODES = {
    "independent",
    "boundary_block",
    "boundary_block_bounded",
    "source_interval_block",
}

def traverse_cfg(
    cfg,
    seed_nodes,
    function_nodes,
    direction="forward",
    max_ast_hops=None,
):
    """
    Traverse a CFG within a target function's scope.

    Virtual nodes may be traversed as zero-cost intermediates but are
    excluded from the returned set.

    Args:
        cfg: Dictionary containing "nodes" and "edges".
             Nodes must expose node_id and lineno attributes.
        seed_nodes: Starting CFG node IDs.
        function_nodes: AST node IDs belonging to the target function.
        direction: "forward", "backward", or "undirected".
        max_ast_hops: Maximum number of AST-node hops, or None for
                      unlimited traversal. Virtual nodes cost zero hops.

    Returns:
        Set of reachable AST node IDs within function_nodes.

    Raises:
        ValueError: If direction or max_ast_hops is invalid.
    """
    _validate_direction(direction)
    _validate_hop_budget(max_ast_hops)

    node_by_id = _index_nodes(cfg)
    function_nodes = set(function_nodes or ())

    # Seeds must exist in the CFG and belong to the target function.
    seeds = set(seed_nodes or ()) & function_nodes & set(node_by_id)

    if not seeds:
        return set()

    adjacency = _build_adjacency(
        cfg["edges"],
        node_by_id,
        direction,
    )

    distances = {seed: 0 for seed in seeds}
    queue = deque(seeds)

    while queue:
        current = queue.popleft()
        current_distance = distances[current]

        for neighbor in adjacency[current]:
            next_distance = _next_distance(
                neighbor=neighbor,
                current_distance=current_distance,
                node_by_id=node_by_id,
                function_nodes=function_nodes,
            )

            # None means this node is outside the traversable scope.
            if next_distance is None:
                continue

            if (
                max_ast_hops is not None
                and next_distance > max_ast_hops
            ):
                continue

            previous_distance = distances.get(neighbor)

            if (
                previous_distance is not None
                and previous_distance <= next_distance
            ):
                continue

            distances[neighbor] = next_distance
            queue.append(neighbor)

    return set(distances) & function_nodes


def _validate_direction(direction):
    if direction not in VALID_DIRECTIONS:
        raise ValueError(
            "Unsupported direction: {!r}. Expected one of: {}".format(
                direction,
                ", ".join(sorted(VALID_DIRECTIONS)),
            )
        )


def _validate_hop_budget(max_ast_hops):
    if max_ast_hops is None:
        return

    # bool is a subclass of int, so require an actual integer.
    if type(max_ast_hops) is not int or max_ast_hops < 0:
        raise ValueError(
            "max_ast_hops must be a non-negative integer or None"
        )


def _index_nodes(cfg):
    if not isinstance(cfg, dict):
        raise ValueError("cfg must be a dictionary")

    nodes = cfg.get("nodes")
    edges = cfg.get("edges")

    if not isinstance(nodes, list):
        raise ValueError("cfg['nodes'] must be a list")

    if not isinstance(edges, list):
        raise ValueError("cfg['edges'] must be a list")

    node_by_id = {}

    for node in nodes:
        node_id = getattr(node, "node_id", None)
        lineno = getattr(node, "lineno", None)

        if node_id is None or not isinstance(lineno, int):
            continue

        node_by_id[node_id] = node

    return node_by_id


def _build_adjacency(edges, node_by_id, direction):
    adjacency = {
        node_id: set()
        for node_id in node_by_id
    }

    for edge in edges:
        if not isinstance(edge, (tuple, list)) or len(edge) != 2:
            continue

        src, dst = edge

        # Ignore edges that reference nonexistent nodes.
        if src not in node_by_id or dst not in node_by_id:
            continue

        if direction in {"forward", "undirected"}:
            adjacency[src].add(dst)

        if direction in {"backward", "undirected"}:
            adjacency[dst].add(src)

    return adjacency


def _next_distance(
    neighbor,
    current_distance,
    node_by_id,
    function_nodes,
):
    node = node_by_id[neighbor]

    # Virtual nodes are zero-cost intermediates.
    if node.lineno < 1:
        return current_distance

    # Ordinary AST nodes outside the target function are boundaries.
    if neighbor not in function_nodes:
        return None

    return current_distance + 1

def source_interval_block_and_boundaries(cfg, seed_nodes, function_nodes):
    """Return (source_interval_block, first_seed, last_seed).

    The block contains in-function AST nodes whose starting lines fall within
    the source-order interval from the earliest valid seed through the end of
    the latest valid seed. The returned boundaries are the valid seed nodes
    that define that interval; they are not themselves the whole traversal
    starting set.

    Returns (set(), None, None) when no valid non-virtual seed exists.
    """
    node_by_id = _index_nodes(cfg)
    function_nodes = set(function_nodes or ())
    valid_seeds = (
        set(seed_nodes or ())
        & function_nodes
        & set(node_by_id)
    )

    ordered_seeds = sorted(
        (
            seed_id for seed_id in valid_seeds
            if node_by_id[seed_id].lineno >= 1
        ),
        key=lambda seed_id: (node_by_id[seed_id].lineno, seed_id),
    )

    if not ordered_seeds:
        return set(), None, None

    first_seed = ordered_seeds[0]
    last_seed = ordered_seeds[-1]
    if first_seed == last_seed:
        return {first_seed}, first_seed, last_seed

    start_line = node_by_id[first_seed].lineno
    last_node = node_by_id[last_seed]
    end_line = getattr(last_node, "end_lineno", None)
    if not isinstance(end_line, int) or end_line < last_node.lineno:
        end_line = last_node.lineno

    block_nodes = {
        node_id
        for node_id in function_nodes
        if node_id in node_by_id
        and node_by_id[node_id].lineno >= start_line
        and node_by_id[node_id].lineno >= 1
        and node_by_id[node_id].lineno <= end_line
    }
    return block_nodes, first_seed, last_seed


def source_interval_block_nodes(cfg, seed_nodes, function_nodes):
    """Return the AST nodes in the seeds' source-order interval.

    This helper returns block membership only. Use
    source_interval_block_and_boundaries() when traversal must start from a
    specific boundary rather than every node in the block.
    """
    block_nodes, _, _ = source_interval_block_and_boundaries(
        cfg=cfg,
        seed_nodes=seed_nodes,
        function_nodes=function_nodes,
    )
    return block_nodes


def boundary_block_nodes(cfg, seed_nodes, function_nodes):
    """
    Return AST nodes lying on at least one directed CFG path
    from the earliest source-order seed to the latest.

    Source order is determined by (lineno, node_id).
    Virtual nodes can connect paths but are not returned.

    Returns an empty set if no directed path connects the
    two boundary seeds.
    """
    node_by_id = _index_nodes(cfg)
    function_nodes = set(function_nodes or ())

    valid_seeds = (
        set(seed_nodes or ())
        & function_nodes
        & set(node_by_id)
    )

    # Ignore virtual nodes when determining source-order boundaries.
    ordered_seeds = sorted(
        (
            seed_id
            for seed_id in valid_seeds
            if node_by_id[seed_id].lineno >= 1
        ),
        key=lambda seed_id: (
            node_by_id[seed_id].lineno,
            seed_id,
        ),
    )

    if not ordered_seeds:
        return set()

    first_seed = ordered_seeds[0]
    last_seed = ordered_seeds[-1]

    if first_seed == last_seed:
        return {first_seed}

    forward = _build_adjacency(
        cfg["edges"],
        node_by_id,
        "forward",
    )

    backward = _build_adjacency(
        cfg["edges"],
        node_by_id,
        "backward",
    )

    reachable_from_first = _reachable_node_ids(
        start_nodes={first_seed},
        adjacency=forward,
        node_by_id=node_by_id,
        function_nodes=function_nodes,
    )

    can_reach_last = _reachable_node_ids(
        start_nodes={last_seed},
        adjacency=backward,
        node_by_id=node_by_id,
        function_nodes=function_nodes,
    )

    # A node is on a valid first-to-last path if both conditions hold.
    return (
        reachable_from_first
        & can_reach_last
        & function_nodes
    )

def _reachable_node_ids(
    start_nodes,
    adjacency,
    node_by_id,
    function_nodes,
):
    """Traverse CFG edges, allowing virtual nodes as intermediates."""
    visited = set()
    queue = deque(start_nodes)

    while queue:
        current = queue.popleft()

        if current in visited:
            continue

        if current not in node_by_id:
            continue

        node = node_by_id[current]

        # An ordinary AST node outside this function is a boundary.
        if node.lineno >= 1 and current not in function_nodes:
            continue

        visited.add(current)

        for neighbor in adjacency.get(current, ()):
            if neighbor not in visited:
                queue.append(neighbor)

    return visited

def apply_seed_connection_mode(
    cfg,
    seed_nodes,
    function_nodes,
    base_keep_nodes,
    mode="independent",
    max_extra_nodes=None,
):
    """
    Apply a seed-connection policy to an existing pruning result.

    Returns:
        (keep_nodes, metadata)
    """
    if mode not in VALID_SEED_CONNECTION_MODES:
        raise ValueError(
            "Unsupported seed connection mode: {!r}".format(mode)
        )

    if mode == "source_interval_block":
        raise ValueError(
            "source_interval_block must be applied before traversal; "
            "use source_interval_block_nodes() as the traversal seeds"
        )

    base_keep_nodes = set(base_keep_nodes or ())

    if mode == "independent":
        return base_keep_nodes, {
            "mode": mode,
            "boundary_found": None,
            "extra_nodes": 0,
            "fallback_reason": None,
        }

    if mode == "boundary_block_bounded":
        if (
            type(max_extra_nodes) is not int
            or max_extra_nodes < 0
        ):
            raise ValueError(
                "max_extra_nodes must be a non-negative integer"
            )

    block_nodes = boundary_block_nodes(
        cfg=cfg,
        seed_nodes=seed_nodes,
        function_nodes=function_nodes,
    )

    if not block_nodes:
        return base_keep_nodes, {
            "mode": mode,
            "boundary_found": False,
            "extra_nodes": 0,
            "fallback_reason": "no_directed_path_between_boundaries",
        }

    extra_nodes = block_nodes - base_keep_nodes

    if (
        mode == "boundary_block_bounded"
        and len(extra_nodes) > max_extra_nodes
    ):
        return base_keep_nodes, {
            "mode": mode,
            "boundary_found": True,
            "extra_nodes": len(extra_nodes),
            "fallback_reason": "extra_node_budget_exceeded",
        }

    return base_keep_nodes | block_nodes, {
        "mode": mode,
        "boundary_found": True,
        "extra_nodes": len(extra_nodes),
        "fallback_reason": None,
    }