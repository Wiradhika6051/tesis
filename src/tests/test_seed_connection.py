from types import SimpleNamespace

from src.pruners.cfg_traversal import (
    apply_seed_connection_mode,
    boundary_block_nodes,
    traverse_cfg,
)


def make_node(node_id, lineno):
    return SimpleNamespace(
        node_id=node_id,
        lineno=lineno,
        end_lineno=lineno,
        node_type="Statement",
        text="line {}".format(lineno),
    )


def make_cfg(nodes, edges):
    return {
        "nodes": nodes,
        "edges": edges,
    }


def test_boundaries_follow_source_order():
    cfg = make_cfg(
        [
            make_node(10, 10),
            make_node(20, 20),
            make_node(30, 30),
        ],
        [(10, 20), (20, 30)],
    )

    # Input order deliberately reversed.
    result = boundary_block_nodes(
        cfg,
        seed_nodes=[30, 10],
        function_nodes={10, 20, 30},
    )

    assert result == {10, 20, 30}


def test_boundary_block_includes_both_branch_paths():
    cfg = make_cfg(
        [
            make_node(1, 1),
            make_node(2, 2),
            make_node(3, 3),
            make_node(4, 4),
        ],
        [
            (1, 2),
            (1, 3),
            (2, 4),
            (3, 4),
        ],
    )

    result = boundary_block_nodes(
        cfg,
        seed_nodes=[1, 4],
        function_nodes={1, 2, 3, 4},
    )

    assert result == {1, 2, 3, 4}


def test_disconnected_boundaries_fall_back():
    cfg = make_cfg(
        [
            make_node(1, 1),
            make_node(2, 2),
            make_node(3, 3),
        ],
        [(2, 1), (2, 3)],
    )

    base_keep_nodes = {1, 2, 3}

    keep, info = apply_seed_connection_mode(
        cfg=cfg,
        seed_nodes=[1, 3],
        function_nodes={1, 2, 3},
        base_keep_nodes=base_keep_nodes,
        mode="boundary_block",
    )

    assert keep == base_keep_nodes
    assert info["fallback_reason"] == (
        "no_directed_path_between_boundaries"
    )


def test_bounded_mode_falls_back_when_over_budget():
    cfg = make_cfg(
        [
            make_node(1, 1),
            make_node(2, 2),
            make_node(3, 3),
            make_node(4, 4),
        ],
        [(1, 2), (2, 3), (3, 4)],
    )

    keep, info = apply_seed_connection_mode(
        cfg=cfg,
        seed_nodes=[1, 4],
        function_nodes={1, 2, 3, 4},
        base_keep_nodes={1, 4},
        mode="boundary_block_bounded",
        max_extra_nodes=1,
    )

    assert keep == {1, 4}
    assert info["fallback_reason"] == (
        "extra_node_budget_exceeded"
    )


def test_independent_mode_preserves_original_keep_set():
    cfg = make_cfg(
        [make_node(1, 1), make_node(2, 2)],
        [(1, 2)],
    )

    keep, _ = apply_seed_connection_mode(
        cfg=cfg,
        seed_nodes=[1, 2],
        function_nodes={1, 2},
        base_keep_nodes={1},
        mode="independent",
    )

    assert keep == {1}


def test_neighborhood_traversal_is_unchanged():
    cfg = make_cfg(
        [
            make_node(1, 1),
            make_node(2, 2),
            make_node(3, 3),
        ],
        [(1, 2), (2, 3)],
    )

    result = traverse_cfg(
        cfg=cfg,
        seed_nodes=[1],
        function_nodes={1, 2, 3},
        direction="undirected",
        max_ast_hops=1,
    )

    assert result == {1, 2}


def test_disconnected_boundaries_fall_back_to_base_keep_set():
    cfg = make_cfg(
        [
            make_node(1, 1),
            make_node(2, 2),
            make_node(3, 3),
        ],
        [(2, 1), (2, 3)],
    )

    seed_nodes = [1, 3]
    function_nodes = {1, 2, 3}
    base_keep_nodes = {1, 3}

    independent_keep, _ = apply_seed_connection_mode(
        cfg=cfg,
        seed_nodes=seed_nodes,
        function_nodes=function_nodes,
        base_keep_nodes=base_keep_nodes,
        mode="independent",
    )

    fallback_keep, info = apply_seed_connection_mode(
        cfg=cfg,
        seed_nodes=seed_nodes,
        function_nodes=function_nodes,
        base_keep_nodes=base_keep_nodes,
        mode="boundary_block",
    )

    assert fallback_keep == independent_keep
    assert info["fallback_reason"] == (
        "no_directed_path_between_boundaries"
    )
