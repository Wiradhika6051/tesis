"""Regression tests for statement-level DFG semantics.

Run from the project root with:
    python -m pytest -v src/tests/test_dfg_builder_regression.py
"""

from src.graph.dfg_builder import DFGBuilder
from src.type.Sample import Sample


def build(source):
    """Build a DFG from a source-code string."""
    builder = DFGBuilder()

    sample = Sample(
        source=source,
        repo="test-repo",
        parent_commit="parent-commit",
        commit_hash="test-commit",
        file_path="test.py",
        diff="",
        label=0,
    )

    return builder, builder.build(sample)


def describe_nodes(graph):
    """Return concise node information for assertion diagnostics."""
    return [
        (
            node.node_id,
            node.lineno,
            node.end_lineno,
            node.node_type,
            node.text,
        )
        for node in graph["nodes"]
    ]


def nodes_by_lineno(graph, lineno, node_type=None):
    """Find all nodes on a source line, optionally filtering by type."""
    return [
        node
        for node in graph["nodes"]
        if node.lineno == lineno
        and (node_type is None or node.node_type == node_type)
    ]


def node_by_lineno(graph, lineno, node_type=None):
    """Find exactly one matching node or report available candidates."""
    matches = nodes_by_lineno(graph, lineno, node_type)

    if len(matches) != 1:
        raise AssertionError(
            "Expected exactly one node at line {} with type {!r}; "
            "found {}.\nAvailable nodes:\n{}".format(
                lineno,
                node_type,
                len(matches),
                describe_nodes(graph),
            )
        )

    return matches[0]


def has_edge(graph, source, target):
    """Check whether a directed edge connects two graph nodes."""
    return (source.node_id, target.node_id) in graph["edges"]


def edge_texts(graph):
    """Return display-label pairs for convenient diagnostics only."""
    by_id = {
        node.node_id: node.text
        for node in graph["nodes"]
    }
    return {
        (by_id[source], by_id[target])
        for source, target in graph["edges"]
    }


def test_control_header_does_not_absorb_branch_accesses():
    builder, graph = build(
        "def f(flag, payload):\n"
        "    result = 'safe'\n"
        "    if flag:\n"
        "        result = payload\n"
        "    return result\n"
    )

    condition = node_by_lineno(graph, 3, "If")

    assert builder._node_reads[condition.node_id] == {(2, "flag")}
    assert builder._node_defs[condition.node_id] == set()


def test_both_branch_definitions_can_reach_merge_use():
    _, graph = build(
        "def f(flag, payload):\n"
        "    result = 'safe'\n"
        "    if flag:\n"
        "        result = payload\n"
        "    return result\n"
    )

    initial_definition = node_by_lineno(graph, 2, "Assign")
    branch_definition = node_by_lineno(graph, 4, "Assign")

    # The builder may represent variable uses as dedicated nodes rather
    # than attaching every dependency directly to the Return statement.
    return_candidates = nodes_by_lineno(graph, 5)

    assert return_candidates, (
        "Expected at least one graph node on the return line.\n"
        "Available nodes:\n{}".format(describe_nodes(graph))
    )

    # Keep the assertions focused on the actual statement-level graph
    # representation. If the builder uses separate use nodes, inspect
    # the candidate edges to identify the appropriate target.
    assert any(
        has_edge(graph, initial_definition, target)
        for target in return_candidates
    ), "Initial definition does not reach a node on the return line."

    assert any(
        has_edge(graph, branch_definition, target)
        for target in return_candidates
    ), "Branch definition does not reach a node on the return line."


def test_augmented_assignment_reads_old_value_and_loop_carried_value():
    _, graph = build(
        "def f(items):\n"
        "    total = 0\n"
        "    for item in items:\n"
        "        total += item\n"
        "    return total\n"
    )

    initial_definition = node_by_lineno(graph, 2, "Assign")
    augmented_assignment = node_by_lineno(graph, 4, "AugAssign")
    return_candidates = nodes_by_lineno(graph, 5)

    assert has_edge(graph, initial_definition, augmented_assignment), (
        "Expected the initial definition of total to reach total += item."
    )

    assert any(
        has_edge(graph, augmented_assignment, target)
        for target in return_candidates
    ), "Expected the loop-carried definition to reach the return line."


def test_dead_code_after_return_does_not_create_reaching_definitions():
    builder, graph = build(
        "def f():\n"
        "    value = 1\n"
        "    return 0\n"
        "    value = 2\n"
        "    result = value\n"
    )

    dead_assignments = nodes_by_lineno(graph, 4, "Assign")

    assert dead_assignments, (
        "Expected the dead assignment to remain represented in the graph.\n"
        "Available nodes:\n{}".format(describe_nodes(graph))
    )

    for dead_assignment in dead_assignments:
        assert dead_assignment.node_id not in builder._reachable_nodes, (
            "Dead assignment at line 4 was marked reachable."
        )

    # Dead code must not create a reaching-definition dependency to the
    # later use, even if both statements remain in the graph.
    dead_uses = nodes_by_lineno(graph, 5)

    assert not any(
        has_edge(graph, definition, use)
        for definition in dead_assignments
        for use in dead_uses
    ), "Dead assignment unexpectedly contributes a DFG edge to line 5."


def test_parameterless_function_body_is_an_analysis_root():
    _, graph = build(
        "def f():\n"
        "    source = 1\n"
        "    result = source\n"
        "    return result\n"
    )

    source_definition = node_by_lineno(graph, 2, "Assign")
    result_definition = node_by_lineno(graph, 3, "Assign")
    return_candidates = nodes_by_lineno(graph, 4)

    assert has_edge(graph, source_definition, result_definition), (
        "Expected source = 1 to reach result = source."
    )

    assert any(
        has_edge(graph, result_definition, target)
        for target in return_candidates
    ), "Expected result = source to reach a node on the return line."


def test_comprehension_target_is_not_an_outer_scope_read_or_write():
    builder, graph = build(
        "def f(source):\n"
        "    items = [item for item in source]\n"
        "    return items\n"
    )

    assignment = node_by_lineno(graph, 2, "Assign")

    assert builder._node_reads[assignment.node_id] == {(2, "source")}
    assert builder._node_defs[assignment.node_id] == {(2, "items")}


def test_exception_handler_binding_is_cleaned_up():
    builder, graph = build(
        "def f(value):\n"
        "    try:\n"
        "        result = value\n"
        "    except ValueError as err:\n"
        "        result = 0\n"
        "    return result\n"
    )

    cleanup_nodes = [
        node
        for node in graph["nodes"]
        if node.node_type == "EXCEPT_CLEANUP"
    ]

    assert len(cleanup_nodes) == 1, (
        "Expected exactly one exception-handler cleanup node; found {}.\n"
        "Available nodes:\n{}".format(
            len(cleanup_nodes),
            describe_nodes(graph),
        )
    )

    cleanup = cleanup_nodes[0]

    assert builder._node_kills[cleanup.node_id] == {(2, "err")}


def test_public_graph_schema_is_preserved():
    _, graph = build("value = 1\n")

    assert set(graph) == {"nodes", "edges"}

    required_fields = (
        "node_id",
        "lineno",
        "end_lineno",
        "node_type",
        "text",
    )

    for node in graph["nodes"]:
        for field in required_fields:
            assert hasattr(node, field), (
                "Node {} is missing required field {!r}.".format(
                    node.node_id,
                    field,
                )
            )
