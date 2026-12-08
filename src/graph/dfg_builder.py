import ast
import textwrap

from src.graph.base_graph_builder import BaseGraphBuilder
from src.graph.graph_node import GraphNode


class DFGBuilder(BaseGraphBuilder):
    """Intraprocedural, statement-level DFG for Python ASTs.

    Each source statement remains a node. An edge A -> B means B reads a variable
    whose reaching definition may be A. This starter implementation merges reaching
    definitions across if/else branches conservatively. Loop analysis is conservative
    but not a full fixed-point reaching-definitions solution yet.

    Output schema deliberately matches CFGBuilder: {'nodes': list, 'edges': list}.
    Node fields are unchanged: node_id, lineno, end_lineno, node_type, text.
    """
    def __init__(self):
        super().__init__()
        self.source = ""

    def _source(self, node):
        segment = ast.get_source_segment(self.source, node) if hasattr(ast, "get_source_segment") else None
        if not segment:
            try:
                segment = ast.unparse(node)
            except Exception:
                segment = type(node).__name__
        segment = segment.strip()
        return segment[:2048] + (" ..." if len(segment) > 2048 else "")

    def _new_node(self, ast_node, label=None):
        node_type = label or type(ast_node).__name__
        node = GraphNode(
            node_id=self.counter,
            lineno=getattr(ast_node, "lineno", -1),
            end_lineno=getattr(ast_node, "end_lineno", getattr(ast_node, "lineno", -1)),
            node_type=node_type,
            text=self._source(ast_node) if label is None else label,
        )
        self.counter += 1
        self.nodes.append(node)
        return node.node_id

    def _virtual_node(self, label):
        node = GraphNode(self.counter, -1, label, label, -1)
        self.counter += 1
        self.nodes.append(node)
        return node.node_id

    @staticmethod
    def _loads_and_stores(node):
        loads, stores = set(), set()
        # A Name in Load context is a use; Store/Del contexts are definitions/updates.
        for child in ast.walk(node):
            if isinstance(child, ast.Name):
                if isinstance(child.ctx, ast.Load):
                    loads.add(child.id)
                elif isinstance(child.ctx, (ast.Store, ast.Del)):
                    stores.add(child.id)
        # Function/class names are bindings; parameters are definitions in function scope.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            stores.add(node.name)
            loads.discard(node.name)
        return loads, stores

    @staticmethod
    def _merge_env(*envs):
        merged = {}
        for env in envs:
            for name, defs in env.items():
                merged.setdefault(name, set()).update(defs)
        return merged

    def _process_block(self, statements, env):
        env = {name: set(ids) for name, ids in env.items()}
        for stmt in statements:
            if isinstance(stmt, ast.If):
                condition_id = self._new_node(stmt)
                loads, _ = self._loads_and_stores(stmt.test)
                self._connect_uses(condition_id, loads, env)
                true_env = self._process_block(stmt.body, env)
                false_env = self._process_block(stmt.orelse, env) if stmt.orelse else {k: set(v) for k, v in env.items()}
                env = self._merge_env(true_env, false_env)
                # The if statement's own node represents the condition; branch statement
                # nodes are intentionally not connected by control-flow-only edges.
                continue

            if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                loop_id = self._new_node(stmt)
                expr = stmt.iter if isinstance(stmt, (ast.For, ast.AsyncFor)) else stmt.test
                loads, stores = self._loads_and_stores(expr)
                self._connect_uses(loop_id, loads, env)
                body_env = {k: set(v) for k, v in env.items()}
                if isinstance(stmt, (ast.For, ast.AsyncFor)):
                    target_stores = self._loads_and_stores(stmt.target)[1]
                    for name in target_stores:
                        body_env[name] = {loop_id}
                body_env = self._process_block(stmt.body, body_env)
                env = self._merge_env(env, body_env)
                if stmt.orelse:
                    env = self._merge_env(env, self._process_block(stmt.orelse, env))
                continue

            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                node_id = self._new_node(stmt)
                # Function declaration binds its name in the outer scope. Function-body
                # analysis is kept intraprocedural and seeded with parameter definitions.
                env[stmt.name] = {node_id}
                fn_env = {}
                args = list(stmt.args.posonlyargs) + list(stmt.args.args) + list(stmt.args.kwonlyargs)
                if stmt.args.vararg:
                    args.append(stmt.args.vararg)
                if stmt.args.kwarg:
                    args.append(stmt.args.kwarg)
                for arg in args:
                    param_id = self._new_node(arg, label=f"PARAM {arg.arg}")
                    fn_env[arg.arg] = {param_id}
                self._process_block(stmt.body, fn_env)
                continue

            if isinstance(stmt, ast.ClassDef):
                node_id = self._new_node(stmt)
                env[stmt.name] = {node_id}
                self._process_block(stmt.body, {})
                continue

            node_id = self._new_node(stmt)
            loads, stores = self._loads_and_stores(stmt)
            self._connect_uses(node_id, loads, env)
            for name in stores:
                env[name] = {node_id}
        return env

    def _connect_uses(self, node_id, loads, env):
        for name in loads:
            for definition_id in env.get(name, set()):
                if definition_id != node_id:
                    edge = (definition_id, node_id)
                    if edge not in self.edges:
                        self.edges.append(edge)

    def build(self, sample):
        self.source = textwrap.dedent(sample.source)
        self.nodes, self.edges, self.counter = [], [], 0
        self.quality_stats["total_files"] += 1
        try:
            tree = ast.parse(self.source)
        except SyntaxError as exc:
            self.quality_stats["parse_fail"] += 1
            print("\n[DFG PARSE FAILURE]")
            print("Filename:", getattr(sample, "file_path", None))
            print("Sample ID:", getattr(sample, "sample_id", None))
            print("Error:", exc.msg, "Line:", exc.lineno, "Column:", exc.offset)
            return None

        self.quality_stats["parse_success"] += 1
        entry = self._virtual_node("ENTRY")
        self._process_block(tree.body, {})
        exit_node = self._virtual_node("EXIT")
        # ENTRY/EXIT preserve the familiar graph schema and node categories. They do
        # not create artificial data-dependency edges.
        if not self.nodes:
            self.quality_stats["empty_graph"] += 1
        self.update_graph_statistics()
        return {"nodes": self.nodes, "edges": self.edges}
