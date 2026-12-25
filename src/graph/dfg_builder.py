import ast
import json
import textwrap
from collections import defaultdict

from src.type.Sample import Sample
from src.graph.base_graph_builder import BaseGraphBuilder
from src.graph.graph_node import GraphNode


class DFGBuilder(BaseGraphBuilder):
    """Control-flow-aware, statement-level Data Flow Graph builder.

    Public graph schema and node fields match CFGBuilder:
        {"nodes": self.nodes, "edges": self.edges}
        node fields: node_id, lineno, end_lineno, node_type, text

    Internal control-flow edges are used only to calculate reaching definitions.
    The returned edges represent data dependencies, not execution order.

    The analysis is intraprocedural for reaching definitions, with conservative
    static links between call arguments, parameters, return expressions, and
    assignment/call sites. Dynamic dispatch, reflection, aliasing through
    arbitrary heap objects, and complete Python runtime semantics are not modeled.
    """

    MAX_NODE_SOURCE_CHARS = 2048

    def __init__(self):
        super().__init__()
        self.nodes = []
        self.edges = []
        self.counter = 0
        self.source = ""

        # Internal control-flow representation: node IDs -> successor IDs.
        self._succ = defaultdict(set)
        self._pred = defaultdict(set)
        self._statement_nodes = {}
        self._node_ast = {}
        self._node_scope = {}
        self._node_reads = {}
        self._node_writes = {}
        self._node_kills = {}
        self._node_defs = {}
        self._scope_info = {}
        self._function_info = {}
        self._function_stack = []
        self._loop_stack = []
        self._scope_stack = []
        self._call_nodes = []
        self._return_nodes = []
        self._analysis_roots = set()
        self._name_resolution = {}
        self.reset_statistics()

    # ------------------------------------------------------------------
    # Node/source helpers: follow CFGBuilder's conventions.
    # ------------------------------------------------------------------

    def add_node(self, ast_node, label=None, node_type=None):
        kind = node_type or (label if label else type(ast_node).__name__)
        node = GraphNode(
            node_id=self.counter,
            lineno=getattr(ast_node, "lineno", -1),
            end_lineno=getattr(
                ast_node, "end_lineno", getattr(ast_node, "lineno", -1)
            ),
            node_type=kind,
            text=self.get_node_source(ast_node) if label is None else label,
        )
        self.counter += 1
        self.nodes.append(node)
        self._node_ast[node.node_id] = ast_node
        self._node_scope[node.node_id] = self._scope_stack[-1] if self._scope_stack else 0
        return node.node_id

    def add_virtual_node(self, node_type):
        node = GraphNode(
            node_id=self.counter,
            lineno=-1,
            end_lineno=-1,
            node_type=node_type,
            text=node_type,
        )
        self.counter += 1
        self.nodes.append(node)
        self._node_ast[node.node_id] = None
        self._node_scope[node.node_id] = self._scope_stack[-1] if self._scope_stack else 0
        return node.node_id

    def add_data_edge(self, source_id, target_id):
        if source_id is None or target_id is None or source_id == target_id:
            return
        edge = (source_id, target_id)
        if edge not in self.edges:
            self.edges.append(edge)

    def add_control_edge(self, source_id, target_id):
        if source_id is None or target_id is None:
            return
        self._succ[source_id].add(target_id)
        self._pred[target_id].add(source_id)

    def get_node_source(self, node):
        if isinstance(node, ast.FunctionDef):
            return f"def {node.name}"
        if isinstance(node, ast.AsyncFunctionDef):
            return f"async def {node.name}"
        if isinstance(node, ast.ClassDef):
            return f"class {node.name}"
        if isinstance(node, ast.If):
            return f"if {self.get_expression_source(node.test)}"
        if isinstance(node, (ast.For, ast.AsyncFor)):
            prefix = "async for" if isinstance(node, ast.AsyncFor) else "for"
            return f"{prefix} {self.get_expression_source(node.target)} in {self.get_expression_source(node.iter)}"
        if isinstance(node, ast.While):
            return f"while {self.get_expression_source(node.test)}"
        if isinstance(node, ast.Try):
            return "try"
        if isinstance(node, ast.With):
            return "with"
        if isinstance(node, ast.AsyncWith):
            return "async with"
        if isinstance(node, ast.Return):
            return "return" if node.value is None else f"return {self.get_expression_source(node.value)}"
        if isinstance(node, ast.Raise):
            return "raise"
        if isinstance(node, ast.Break):
            return "break"
        if isinstance(node, ast.Continue):
            return "continue"
        text = self.get_source_segment_compat(node)
        if not text:
            try:
                text = ast.unparse(node)
            except Exception:
                return type(node).__name__
        text = text.strip()
        return text[:self.MAX_NODE_SOURCE_CHARS] + (" ..." if len(text) > self.MAX_NODE_SOURCE_CHARS else "")
    def get_source_segment_compat(self, node):
        """Get source text for an AST node, compatible with Python 3.7+."""
        if hasattr(ast, "get_source_segment"):
            return ast.get_source_segment(self.source, node) or ""
    
        if not hasattr(node, "lineno"):
            return ""
    
        lines = self.source.splitlines(keepends=True)
    
        start_line = node.lineno - 1
        end_line = getattr(node, "end_lineno", None)
    
        if start_line < 0 or start_line >= len(lines):
            return ""
    
        if end_line is None:
            return lines[start_line].strip()
    
        start_col = getattr(node, "col_offset", 0)
        end_col = getattr(node, "end_col_offset", 0)
    
        if end_line < 1 or end_line > len(lines):
            return ""
    
        if start_line == end_line - 1:
            return lines[start_line][start_col:end_col]
    
        result = [lines[start_line][start_col:]]
        result.extend(lines[start_line + 1:end_line - 1])
        result.append(lines[end_line - 1][:end_col])
    
        return "".join(result).strip()
    
    def get_expression_source(self, expression, max_chars=512):
        if expression is None:
            return ""
        text = self.get_source_segment_compat(expression)
        if not text:
            try:
                text = ast.unparse(expression)
            except Exception:
                return type(expression).__name__
        text = text.strip()
        return text[:max_chars] + (" ..." if len(text) > max_chars else "")

    # ------------------------------------------------------------------
    # Scope collection and Python's lexical binding declarations.
    # ------------------------------------------------------------------

    def _collect_scope_symbols(self, statements, scope_kind):
        """Collect bindings declared directly in a lexical scope.

        Nested function/class bodies are not traversed. Python determines
        local bindings for a function from the whole function block.
        """
        local, globals_, nonlocals = set(), set(), set()

        class Collector(ast.NodeVisitor):
            def visit_Global(self, node):
                globals_.update(node.names)

            def visit_Nonlocal(self, node):
                nonlocals.update(node.names)

            def visit_FunctionDef(self, node):
                local.add(node.name)

            def visit_AsyncFunctionDef(self, node):
                local.add(node.name)

            def visit_ClassDef(self, node):
                local.add(node.name)

            def visit_Lambda(self, node):
                return

            def visit_Name(self, node):
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    local.add(node.id)

            def visit_Import(self, node):
                for alias in node.names:
                    local.add(alias.asname or alias.name.split(".")[0])

            def visit_ImportFrom(self, node):
                for alias in node.names:
                    if alias.name != "*":
                        local.add(alias.asname or alias.name)

            def visit_ExceptHandler(self, node):
                if node.name:
                    local.add(node.name)
                for stmt in node.body:
                    self.visit(stmt)

            def visit_ListComp(self, node):
                # Comprehension targets have their own implicit scope.
                for gen in node.generators:
                    self.visit(gen.iter)
                    for cond in gen.ifs:
                        self.visit(cond)
                self.visit(node.elt)

            def visit_SetComp(self, node):
                for gen in node.generators:
                    self.visit(gen.iter)
                    for cond in gen.ifs:
                        self.visit(cond)
                self.visit(node.elt)

            def visit_GeneratorExp(self, node):
                for gen in node.generators:
                    self.visit(gen.iter)
                    for cond in gen.ifs:
                        self.visit(cond)
                self.visit(node.elt)

            def visit_DictComp(self, node):
                for gen in node.generators:
                    self.visit(gen.iter)
                    for cond in gen.ifs:
                        self.visit(cond)
                self.visit(node.key)
                self.visit(node.value)

            def visit_Match(self, node):
                self.visit(node.subject)
                for case in node.cases:
                    local.update(self_outer._pattern_bindings(case.pattern))
                    if case.guard is not None:
                        self.visit(case.guard)
                    for stmt in case.body:
                        self.visit(stmt)

        self_outer = self
        collector = Collector()
        for stmt in statements:
            collector.visit(stmt)

        if scope_kind != "function":
            # global/nonlocal statements only have binding meaning in functions.
            globals_.clear()
            nonlocals.clear()

        local -= globals_
        local -= nonlocals
        return {"kind": scope_kind, "locals": local, "globals": globals_, "nonlocals": nonlocals}

    def _new_scope(self, kind, node, parent):
        scope_id = len(self._scope_info) + 1
        body = getattr(node, "body", [])
        info = self._collect_scope_symbols(body, kind)
        if kind == "function" and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            info["locals"].update(arg.arg for arg in self._all_arguments(node.args))
        info.update({"id": scope_id, "parent": parent, "ast": node, "name": getattr(node, "name", "<scope>")})
        self._scope_info[scope_id] = info
        return scope_id

    def _resolve_scope_for_name(self, scope_id, name, is_write=False):
        """Resolve a name to a scope ID according to Python lexical rules."""
        info = self._scope_info.get(scope_id)
        if info is None:
            return scope_id

        if name in info.get("globals", set()):
            # Module scope is ID 0.
            return 0

        if name in info.get("nonlocals", set()):
            parent = info.get("parent")
            while parent is not None:
                parent_info = self._scope_info.get(parent, {})
                if parent_info.get("kind") == "function" and name in parent_info.get("locals", set()):
                    return parent
                parent = parent_info.get("parent")
            return scope_id

        if info.get("kind") == "function":
            if name in info.get("locals", set()):
                return scope_id
            parent = info.get("parent")
            while parent is not None:
                parent_info = self._scope_info.get(parent, {})
                # Class scopes are skipped when resolving free variables in methods.
                if parent_info.get("kind") == "class":
                    parent = parent_info.get("parent")
                    continue
                if name in parent_info.get("locals", set()):
                    return parent
                parent = parent_info.get("parent")
            return 0

        if info.get("kind") == "class":
            if name in info.get("locals", set()):
                return scope_id
            return self._resolve_scope_for_name(info.get("parent") or 0, name, is_write)

        return 0

    # ------------------------------------------------------------------
    # AST variable access extraction. Attribute names are not variables;
    # base expressions such as obj and indices such as i are reads.
    # ------------------------------------------------------------------

    @staticmethod
    def _pattern_bindings(pattern):
        """Names captured by a structural pattern-match pattern."""
        names = set()
        for part in ast.walk(pattern):
            if isinstance(part, getattr(ast, "MatchAs", ())):
                if part.name:
                    names.add(part.name)
            elif isinstance(part, getattr(ast, "MatchStar", ())):
                if part.name:
                    names.add(part.name)
            elif isinstance(part, getattr(ast, "MatchMapping", ())):
                if part.rest:
                    names.add(part.rest)
        return names

    def _accesses(self, node):
        """Return variable reads, writes, and deletions for *one* AST operation.

        Crucially, control statements do not inherit accesses from their nested
        bodies. Their body statements are represented by separate graph nodes.
        This keeps reaching-definitions facts attached to the operation that
        actually performs the access.
        """
        reads, writes, deletes = set(), set(), set()

        def absorb(expr):
            if expr is None:
                return
            r, w, d = self._accesses(expr)
            reads.update(r)
            writes.update(w)
            deletes.update(d)

        # Declarations execute defaults, decorators, bases and annotations in
        # the enclosing scope; their bodies are represented separately.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for expr in list(node.decorator_list) + list(node.args.defaults):
                absorb(expr)
            for expr in node.args.kw_defaults:
                absorb(expr)
            for arg in self._all_arguments(node.args):
                absorb(getattr(arg, "annotation", None))
            absorb(getattr(node, "returns", None))
            writes.add(node.name)
            return reads, writes, deletes

        if isinstance(node, ast.ClassDef):
            for expr in list(node.bases) + list(node.decorator_list):
                absorb(expr)
            for keyword in node.keywords:
                absorb(keyword.value)
            writes.add(node.name)
            return reads, writes, deletes

        # Control headers: visit only expressions evaluated by the header.
        if isinstance(node, ast.If):
            absorb(node.test)
            return reads, writes, deletes

        if isinstance(node, (ast.For, ast.AsyncFor)):
            absorb(node.iter)
            absorb(node.target)  # Store targets become definitions; bases/indices are reads.
            return reads, writes, deletes

        if isinstance(node, ast.While):
            absorb(node.test)
            return reads, writes, deletes

        if isinstance(node, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            return reads, writes, deletes

        if isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                absorb(item.context_expr)
                absorb(item.optional_vars)
            return reads, writes, deletes

        if isinstance(node, ast.ExceptHandler):
            absorb(node.type)
            if node.name:
                writes.add(node.name)
            return reads, writes, deletes

        match_type = getattr(ast, "Match", None)
        if match_type is not None and isinstance(node, match_type):
            absorb(node.subject)
            return reads, writes, deletes

        match_case_type = getattr(ast, "match_case", None)
        if match_case_type is not None and isinstance(node, match_case_type):
            absorb(node.guard)
            writes.update(self._pattern_bindings(node.pattern))
            return reads, writes, deletes

        class AccessVisitor(ast.NodeVisitor):
            def visit_Name(self, n):
                if isinstance(n.ctx, ast.Load):
                    reads.add(n.id)
                elif isinstance(n.ctx, ast.Store):
                    writes.add(n.id)
                elif isinstance(n.ctx, ast.Del):
                    deletes.add(n.id)

            def visit_FunctionDef(self, n):
                if n is node:
                    # The declaration's evaluated expressions were handled above.
                    return
                writes.add(n.name)

            def visit_AsyncFunctionDef(self, n):
                if n is node:
                    return
                writes.add(n.name)

            def visit_ClassDef(self, n):
                if n is node:
                    return
                writes.add(n.name)

            def visit_Lambda(self, n):
                # Lambda body executes later in a distinct scope; defaults do not exist.
                return

            def visit_Attribute(self, n):
                # obj.attr accesses obj; attr is not a lexical variable.
                self.visit(n.value)
                # Store/Del to obj.attr is a heap mutation, not a rebinding of obj.

            def visit_Subscript(self, n):
                # obj[index] reads both obj and index. A store still reads the
                # container/index expressions before mutating the selected item.
                self.visit(n.value)
                self.visit(n.slice)

            def __init__(self):
                self.comp_locals = []

            @staticmethod
            def target_names(target):
                return {
                    child.id for child in ast.walk(target)
                    if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
                }

            def visit_Name(self, n):
                if isinstance(n.ctx, ast.Load):
                    if not any(n.id in names for names in reversed(self.comp_locals)):
                        reads.add(n.id)
                elif isinstance(n.ctx, ast.Store):
                    writes.add(n.id)
                elif isinstance(n.ctx, ast.Del):
                    deletes.add(n.id)

            def _visit_comprehension(self, node, result_nodes):
                # The first iterable is evaluated in the enclosing scope.
                # Each target becomes local before its filters and later
                # generators are evaluated.
                if not node.generators:
                    for result in result_nodes:
                        self.visit(result)
                    return
                self.visit(node.generators[0].iter)
                pushed = []
                try:
                    for index, gen in enumerate(node.generators):
                        if index > 0:
                            self.visit(gen.iter)
                        local_names = self.target_names(gen.target)
                        self.comp_locals.append(local_names)
                        pushed.append(local_names)
                        for cond in gen.ifs:
                            self.visit(cond)
                    for result in result_nodes:
                        self.visit(result)
                finally:
                    for _ in pushed:
                        self.comp_locals.pop()

            def visit_ListComp(self, n):
                self._visit_comprehension(n, [n.elt])

            def visit_SetComp(self, n):
                self._visit_comprehension(n, [n.elt])

            def visit_GeneratorExp(self, n):
                self._visit_comprehension(n, [n.elt])

            def visit_DictComp(self, n):
                self._visit_comprehension(n, [n.key, n.value])

        AccessVisitor().visit(node)

        # Augmented assignment reads the old value before defining the new one.
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            reads.add(node.target.id)
            writes.add(node.target.id)

        return reads, writes, deletes

    def _bind_accesses(self, node_id, ast_node):
        reads, writes, deletes = self._accesses(ast_node)
        scope_id = self._node_scope.get(node_id, 0)
        resolved_reads = {(self._resolve_scope_for_name(scope_id, n), n) for n in reads}
        resolved_writes = {(self._resolve_scope_for_name(scope_id, n, True), n) for n in writes}
        resolved_deletes = {(self._resolve_scope_for_name(scope_id, n, True), n) for n in deletes}

        self._node_reads[node_id] = resolved_reads
        self._node_writes[node_id] = resolved_writes
        self._node_kills[node_id] = resolved_deletes
        self._node_defs[node_id] = resolved_writes

    # ------------------------------------------------------------------
    # Build an internal CFG. This mirrors CFGBuilder's handlers, but these
    # edges are never returned as DFG edges.
    # ------------------------------------------------------------------

    def _new_statement(self, stmt):
        node_id = self.add_node(stmt)
        self._statement_nodes[id(stmt)] = node_id
        self._bind_accesses(node_id, stmt)
        return node_id

    def _block(self, statements):
        first = None
        exits = []
        for stmt in statements:
            entry, stmt_exits = self._stmt(stmt)
            if entry is None:
                continue
            if first is None:
                first = entry
            for prev in exits:
                self.add_control_edge(prev, entry)
            exits = list(stmt_exits)
        return first, exits

    def _stmt(self, stmt):
        if isinstance(stmt, ast.If):
            return self._if(stmt)
        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            return self._for(stmt)
        if isinstance(stmt, ast.While):
            return self._while(stmt)
        if isinstance(stmt, (ast.Try, getattr(ast, "TryStar", ast.Try))):
            return self._try(stmt)
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            return self._with(stmt)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return self._function(stmt)
        if isinstance(stmt, ast.ClassDef):
            return self._class(stmt)
        match_type = getattr(ast, "Match", None)
        if match_type is not None and isinstance(stmt, match_type):
            return self._match(stmt)
        if isinstance(stmt, ast.Return):
            node = self._new_statement(stmt)
            self._return_nodes.append(node)
            return node, []
        if isinstance(stmt, ast.Raise):
            node = self._new_statement(stmt)
            return node, []
        if isinstance(stmt, ast.Break):
            node = self._new_statement(stmt)
            if self._loop_stack:
                self.add_control_edge(node, self._loop_stack[-1]["break_target"])
            return node, []
        if isinstance(stmt, ast.Continue):
            node = self._new_statement(stmt)
            if self._loop_stack:
                self.add_control_edge(node, self._loop_stack[-1]["continue_target"])
            return node, []
        node = self._new_statement(stmt)
        return node, [node]

    def _if(self, stmt):
        cond = self._new_statement(stmt)
        merge = self.add_virtual_node("MERGE")
        body_entry, body_exits = self._block(stmt.body)
        else_entry, else_exits = self._block(stmt.orelse)

        if body_entry is not None:
            self.add_control_edge(cond, body_entry)
        else:
            self.add_control_edge(cond, merge)
        for end in body_exits:
            self.add_control_edge(end, merge)

        if else_entry is not None:
            self.add_control_edge(cond, else_entry)
        else:
            self.add_control_edge(cond, merge)
        for end in else_exits:
            self.add_control_edge(end, merge)

        return cond, [merge]

    def _loop(self, stmt, iterator_or_test, target=None):
        loop = self._new_statement(stmt)
        normal_exit = self.add_virtual_node("LOOP_NORMAL_EXIT")
        loop_exit = self.add_virtual_node("LOOP_EXIT")
        self.add_control_edge(loop, normal_exit)

        # A loop's continue target is the loop condition/iterator node.
        self._loop_stack.append({"break_target": loop_exit, "continue_target": loop})
        try:
            body_entry, body_exits = self._block(stmt.body)
        finally:
            self._loop_stack.pop()

        if body_entry is not None:
            self.add_control_edge(loop, body_entry)
        for end in body_exits:
            self.add_control_edge(end, loop)

        else_entry, else_exits = self._block(stmt.orelse)
        if else_entry is not None:
            self.add_control_edge(normal_exit, else_entry)
            for end in else_exits:
                self.add_control_edge(end, loop_exit)
        else:
            self.add_control_edge(normal_exit, loop_exit)

        return loop, [loop_exit]

    def _for(self, stmt):
        return self._loop(stmt, stmt.iter, stmt.target)

    def _while(self, stmt):
        return self._loop(stmt, stmt.test)

    def _try(self, stmt):
        node = self._new_statement(stmt)
        merge = self.add_virtual_node("TRY_MERGE")

        body_entry, body_exits = self._block(stmt.body)
        if body_entry is not None:
            self.add_control_edge(node, body_entry)

        # `else` is reachable only from normal completion of the try body.
        if stmt.orelse:
            else_entry, else_exits = self._block(stmt.orelse)
            if else_entry is not None:
                for end in body_exits:
                    self.add_control_edge(end, else_entry)
                for end in else_exits:
                    self.add_control_edge(end, merge)
            else:
                for end in body_exits:
                    self.add_control_edge(end, merge)
        else:
            for end in body_exits:
                self.add_control_edge(end, merge)

        # Represent each handler header explicitly so its exception-type reads
        # and `except ... as name` binding do not get attributed to the try node.
        for handler in stmt.handlers:
            handler_node = self._new_statement(handler)
            self.add_control_edge(node, handler_node)
            handler_entry, handler_exits = self._block(handler.body)
            if handler_entry is not None:
                self.add_control_edge(handler_node, handler_entry)
                exits = handler_exits
            else:
                exits = [handler_node]

            if handler.name:
                cleanup = self.add_virtual_node("EXCEPT_CLEANUP")
                scope_id = self._node_scope.get(handler_node, 0)
                binding = (self._resolve_scope_for_name(scope_id, handler.name, True), handler.name)
                self._node_reads[cleanup] = set()
                self._node_writes[cleanup] = set()
                self._node_defs[cleanup] = set()
                self._node_kills[cleanup] = {binding}
                for end in exits:
                    self.add_control_edge(end, cleanup)
                self.add_control_edge(cleanup, merge)
            else:
                for end in exits:
                    self.add_control_edge(end, merge)

        if stmt.finalbody:
            final_entry, final_exits = self._block(stmt.finalbody)
            if final_entry is not None:
                self.add_control_edge(merge, final_entry)
                return node, final_exits
        return node, [merge]

    def _with(self, stmt):
        node = self._new_statement(stmt)
        body_entry, body_exits = self._block(stmt.body)
        if body_entry is not None:
            self.add_control_edge(node, body_entry)
            return node, body_exits
        return node, [node]

    def _function(self, stmt):
        node = self._new_statement(stmt)
        parent_scope = self._node_scope.get(node, 0)
        scope_id = self._new_scope("function", stmt, parent_scope)
        self._function_info[id(stmt)] = {
            "ast": stmt, "node": node, "scope": scope_id,
            "params": {}, "returns": [], "calls": []
        }

        parent_stack = self._scope_stack[:]
        self._scope_stack.append(scope_id)
        try:
            for arg in self._all_arguments(stmt.args):
                param_node = self.add_node(arg, label=f"PARAM {arg.arg}", node_type="PARAM")
                self._node_scope[param_node] = scope_id
                self._node_reads[param_node] = set()
                self._node_writes[param_node] = {(scope_id, arg.arg)}
                self._node_kills[param_node] = set()
                self._node_defs[param_node] = {(scope_id, arg.arg)}
                self._function_info[id(stmt)]["params"][arg.arg] = param_node
                self._analysis_roots.add(param_node)

            # A separate execution entry is essential: a function with no
            # parameters must still have a reachable body for data-flow analysis.
            function_entry = self.add_virtual_node("FUNCTION_ENTRY")
            self._node_scope[function_entry] = scope_id
            self._node_reads[function_entry] = set()
            self._node_writes[function_entry] = set()
            self._node_kills[function_entry] = set()
            self._node_defs[function_entry] = set()
            if not self._function_info[id(stmt)]["params"]:
                self._analysis_roots.add(function_entry)
            for param_node in self._function_info[id(stmt)]["params"].values():
                self.add_control_edge(param_node, function_entry)

            body_entry, _ = self._block(stmt.body)
            if body_entry is not None:
                self.add_control_edge(function_entry, body_entry)
            self._function_info[id(stmt)]["entry"] = body_entry or function_entry
        finally:
            self._scope_stack = parent_stack
        return node, [node]

    def _class(self, stmt):
        node = self._new_statement(stmt)
        parent_scope = self._node_scope.get(node, 0)
        scope_id = self._new_scope("class", stmt, parent_scope)
        self._scope_stack.append(scope_id)
        try:
            body_entry, _ = self._block(stmt.body)
            if body_entry is not None:
                # Class bodies execute when the class statement is evaluated,
                # but their exits must not become the enclosing block's exits.
                self.add_control_edge(node, body_entry)
        finally:
            self._scope_stack.pop()
        return node, [node]

    def _match(self, stmt):
        node = self._new_statement(stmt)
        merge = self.add_virtual_node("MATCH_MERGE")
        for case in stmt.cases:
            case_node = self._new_statement(case)
            self.add_control_edge(node, case_node)
            entry, exits = self._block(case.body)
            if entry is not None:
                self.add_control_edge(case_node, entry)
                for end in exits:
                    self.add_control_edge(end, merge)
            else:
                self.add_control_edge(case_node, merge)
        # The subject may fail to match any case.
        self.add_control_edge(node, merge)
        return node, [merge]

    @staticmethod
    def _all_arguments(args):
        result = (
            list(getattr(args, "posonlyargs", []))
            + list(args.args)
            + list(args.kwonlyargs)
        )
        if args.vararg:
            result.append(args.vararg)
        if args.kwarg:
            result.append(args.kwarg)
        return result

    # ------------------------------------------------------------------
    # Fixed-point reaching definitions over the internal CFG.
    # ------------------------------------------------------------------

    def _solve_reaching_definitions(self, entry):
        node_ids = [n.node_id for n in self.nodes]

        # The module and each function body are independent execution roots.
        # Do not let dead code after return/raise/break/continue generate facts
        # that flow into later statements merely because it has no predecessor.
        roots = set(self._analysis_roots) | {entry}
        reachable = set()
        pending = list(roots)
        while pending:
            current = pending.pop()
            if current in reachable:
                continue
            reachable.add(current)
            pending.extend(self._succ.get(current, set()) - reachable)

        gen = {nid: set(self._node_defs.get(nid, set())) for nid in node_ids}
        kill = {nid: set() for nid in node_ids}

        # For each variable binding, a new definition kills other definitions
        # of that same binding. Keep definition identity as (scope_id, name, node_id).
        defs_by_binding = defaultdict(set)
        for nid in node_ids:
            for binding in gen[nid]:
                defs_by_binding[binding].add(nid)

        for nid in node_ids:
            for binding in gen[nid]:
                kill[nid].update(
                    (binding_scope, binding_name, other)
                    for (binding_scope, binding_name), ids in defs_by_binding.items()
                    if (binding_scope, binding_name) == binding
                    for other in ids if other != nid
                )

        # Store sets of (scope_id, variable_name, definition_node_id).
        in_state = {nid: set() for nid in node_ids}
        out_state = {nid: set() for nid in node_ids}

        changed = True
        max_iterations = max(1, len(node_ids) * 4)
        iteration = 0
        while changed and iteration < max_iterations:
            changed = False
            iteration += 1
            for nid in node_ids:
                if nid not in reachable:
                    continue
                incoming = set()
                for pred in self._pred.get(nid, set()):
                    if pred in reachable:
                        incoming |= out_state[pred]

                generated = {
                    (scope_id, name, nid)
                    for scope_id, name in gen[nid]
                }
                killed_bindings = set(gen[nid]) | set(self._node_kills.get(nid, set()))
                outgoing = {
                    item for item in incoming
                    if (item[0], item[1]) not in killed_bindings
                } | generated

                if incoming != in_state[nid] or outgoing != out_state[nid]:
                    in_state[nid] = incoming
                    out_state[nid] = outgoing
                    changed = True

        # Add data edges for each read from every reaching definition.
        for nid in node_ids:
            if nid not in reachable:
                continue
            reads = self._node_reads.get(nid, set())
            incoming = in_state[nid]
            for scope_id, name in reads:
                for def_scope, def_name, def_node in incoming:
                    if (def_scope, def_name) == (scope_id, name):
                        self.add_data_edge(def_node, nid)

        self._reaching_in = in_state
        self._reaching_out = out_state
        self._reachable_nodes = reachable
        self._fixed_point_iterations = iteration

    # ------------------------------------------------------------------
    # Interprocedural static links: call arguments -> parameters and
    # return expressions -> call/assignment site.
    # ------------------------------------------------------------------

    def _link_calls_and_returns(self):
        function_by_name = defaultdict(list)
        for info in self._function_info.values():
            function_by_name[info["ast"].name].append(info)

        # Collect returns without accidentally including returns from nested
        # functions/classes in their enclosing function.
        returns_by_name = defaultdict(list)

        class ReturnCollector(ast.NodeVisitor):
            def __init__(self, root):
                self.root = root
                self.found = []

            def visit_Return(self, node):
                self.found.append(node)

            def visit_FunctionDef(self, node):
                if node is self.root:
                    for child in node.body:
                        self.visit(child)

            def visit_AsyncFunctionDef(self, node):
                if node is self.root:
                    for child in node.body:
                        self.visit(child)

            def visit_ClassDef(self, node):
                return

            def visit_Lambda(self, node):
                return

        for info in self._function_info.values():
            collector = ReturnCollector(info["ast"])
            for child in info["ast"].body:
                collector.visit(child)
            for ret in collector.found:
                return_id = self._statement_nodes.get(id(ret))
                if return_id is not None:
                    returns_by_name[info["ast"].name].append(return_id)

        # A statement node may contain one or more calls (e.g. x = foo(a)).
        for stmt_id, stmt_ast in list(self._node_ast.items()):
            if stmt_ast is None:
                continue

            calls = []
            if isinstance(stmt_ast, ast.Call):
                calls = [stmt_ast]
            else:
                class CallCollector(ast.NodeVisitor):
                    def __init__(self):
                        self.calls = []

                    def visit_FunctionDef(self, node):
                        return

                    def visit_AsyncFunctionDef(self, node):
                        return

                    def visit_ClassDef(self, node):
                        return

                    def visit_Lambda(self, node):
                        return

                    def visit_Call(self, node):
                        self.calls.append(node)
                        self.generic_visit(node)

                collector = CallCollector()
                collector.visit(stmt_ast)
                calls = collector.calls

            for call in calls:
                name = self._call_name(call.func)
                if not name:
                    continue

                for info in function_by_name.get(name, []):
                    params = info["params"]
                    param_names = list(params.keys())

                    # Positional argument -> matching parameter.
                    for index, arg_expr in enumerate(call.args):
                        if index >= len(param_names):
                            break
                        param_node = params[param_names[index]]
                        self.add_data_edge(stmt_id, param_node)
                        # Preserve dependencies of names used in the argument.
                        for read_scope, read_name in self._reads_for_expression(
                            arg_expr, self._node_scope.get(stmt_id, 0)
                        ):
                            for def_scope, def_name, def_node in self._reaching_in.get(stmt_id, set()):
                                if (def_scope, def_name) == (read_scope, read_name):
                                    self.add_data_edge(def_node, param_node)

                    # Keyword argument -> named parameter.
                    for keyword in call.keywords:
                        if keyword.arg in params:
                            param_node = params[keyword.arg]
                            self.add_data_edge(stmt_id, param_node)
                            for read_scope, read_name in self._reads_for_expression(
                                keyword.value, self._node_scope.get(stmt_id, 0)
                            ):
                                for def_scope, def_name, def_node in self._reaching_in.get(stmt_id, set()):
                                    if (def_scope, def_name) == (read_scope, read_name):
                                        self.add_data_edge(def_node, param_node)

                    # Function return -> statement containing the call.
                    for return_id in returns_by_name.get(name, []):
                        self.add_data_edge(return_id, stmt_id)

    @staticmethod
    def _call_name(func):
        if isinstance(func, ast.Name):
            return func.id
        if isinstance(func, ast.Attribute):
            return func.attr
        return None

    def _reads_for_expression(self, expr, scope_id):
        reads, _, _ = self._accesses(expr)
        return {(self._resolve_scope_for_name(scope_id, name), name) for name in reads}

    # ------------------------------------------------------------------
    # Public build API and CFG-compatible statistics/reporting.
    # ------------------------------------------------------------------

    def build(self, sample: Sample):
        source = getattr(sample, "function_source", None)
        
        if not source:
            source = sample.source or ""
        
        self.source = textwrap.dedent(source)
        self.nodes = []
        self.edges = []
        self.counter = 0

        self._succ = defaultdict(set)
        self._pred = defaultdict(set)
        self._statement_nodes = {}
        self._node_ast = {}
        self._node_scope = {}
        self._node_reads = {}
        self._node_writes = {}
        self._node_kills = {}
        self._node_defs = {}
        self._scope_info = {
            0: {
                "id": 0, "kind": "module", "parent": None,
                "name": "<module>", "ast": None,
                "locals": set(), "globals": set(), "nonlocals": set()
            }
        }
        self._function_info = {}
        self._function_stack = []
        self._loop_stack = []
        self._scope_stack = [0]
        self._call_nodes = []
        self._return_nodes = []
        self._analysis_roots = set()
        self._name_resolution = {}
        self._reaching_in = {}
        self._reaching_out = {}
        self._reachable_nodes = set()
        self._fixed_point_iterations = 0

        self.quality_stats["total_files"] += 1

        try:
            tree = ast.parse(self.source)
        except SyntaxError as exc:
            self.quality_stats["parse_fail"] += 1
            print("\n[DFG PARSE FAILURE]")
            print("Filename:", getattr(sample, "file_path", None))
            print("Sample ID:", getattr(sample, "sample_id", None))
            print("Error:", exc.msg)
            print("Line:", exc.lineno)
            print("Column:", exc.offset)
            print("Source line:", repr(exc.text))
            print("Full source:")
            print(repr(self.source))
            return None

        self.quality_stats["parse_success"] += 1

        # Collect module-level bindings before name resolution.
        self._scope_info[0].update(
            self._collect_scope_symbols(tree.body, "module")
        )

        entry = self.add_virtual_node("ENTRY")
        self._analysis_roots.add(entry)
        self._node_scope[entry] = 0
        self._node_reads[entry] = set()
        self._node_writes[entry] = set()
        self._node_kills[entry] = set()
        self._node_defs[entry] = set()

        self._scope_stack = [0]
        first, exits = self._block(tree.body)
        exit_node = self.add_virtual_node("EXIT")
        self._node_scope[exit_node] = 0
        self._node_reads[exit_node] = set()
        self._node_writes[exit_node] = set()
        self._node_kills[exit_node] = set()
        self._node_defs[exit_node] = set()

        if first is not None:
            self.add_control_edge(entry, first)
        else:
            self.add_control_edge(entry, exit_node)
        for end in exits:
            self.add_control_edge(end, exit_node)

        # Resolve scope IDs for module/function/class names after scopes have
        # been registered. Node access sets were initially bound while walking;
        # normalize them against the completed scope table.
        for nid, node_ast in list(self._node_ast.items()):
            if node_ast is None or nid not in self._node_reads:
                continue
            reads, writes, deletes = self._accesses(node_ast)
            scope_id = self._node_scope.get(nid, 0)
            self._node_reads[nid] = {
                (self._resolve_scope_for_name(scope_id, name), name)
                for name in reads
            }
            self._node_writes[nid] = {
                (self._resolve_scope_for_name(scope_id, name, True), name)
                for name in writes
            }
            self._node_kills[nid] = {
                (self._resolve_scope_for_name(scope_id, name, True), name)
                for name in deletes
            }
            self._node_defs[nid] = set(self._node_writes[nid])

        # Parameter nodes are definitions in their function scope.
        for info in self._function_info.values():
            for param_name, param_id in info["params"].items():
                scope_id = info["scope"]
                self._node_defs[param_id] = {(scope_id, param_name)}
                self._node_writes[param_id] = {(scope_id, param_name)}
                self._node_reads.setdefault(param_id, set())
                self._node_kills.setdefault(param_id, set())

        self._solve_reaching_definitions(entry)
        self._link_calls_and_returns()

        if len(self.nodes) <= 2:
            self.quality_stats["empty_dfg"] += 1

        self.update_graph_statistics()

        return {"nodes": self.nodes, "edges": self.edges}

    def reset_statistics(self):
        self.quality_stats = {
            "total_files": 0,
            "parse_success": 0,
            "parse_fail": 0,
            "empty_dfg": 0,
        }
        self.graph_stats = {
            "total_nodes": 0, "total_edges": 0,
            "max_nodes": 0, "max_edges": 0,
            "min_nodes": float("inf"), "min_edges": float("inf"),
            "total_target_nodes": 0, "target_detection_fail": 0,
            "total_pruned_nodes": 0, "total_pruned_edges": 0,
        }

    def update_graph_statistics(self):
        n_nodes, n_edges = len(self.nodes), len(self.edges)
        self.graph_stats["total_nodes"] += n_nodes
        self.graph_stats["total_edges"] += n_edges
        self.graph_stats["max_nodes"] = max(self.graph_stats["max_nodes"], n_nodes)
        self.graph_stats["max_edges"] = max(self.graph_stats["max_edges"], n_edges)
        self.graph_stats["min_nodes"] = min(self.graph_stats["min_nodes"], n_nodes)
        self.graph_stats["min_edges"] = min(self.graph_stats["min_edges"], n_edges)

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

    def print_report(self, use_pruning=True):
        q, g = self.get_quality_stats(), self.get_graph_stats()
        print("=" * 50)
        print("DFG Report")
        print("=" * 50)
        print("\nDFG Quality")
        for key, value in q.items():
            print(f"{key}: {value}")
        print("\nGraph Statistics")
        for key in (
            "total_nodes", "total_edges", "avg_nodes", "avg_edges",
            "max_nodes", "max_edges", "min_nodes", "min_edges"
        ):
            print(f"{key}: {g[key]}")
        if use_pruning:
            print("\nTarget Detection and Pruning")
            for key in (
                "total_target_nodes", "target_detection_fail",
                "target_detection_rate", "total_pruned_nodes",
                "total_pruned_edges", "avg_pruned_nodes",
                "avg_pruned_edges", "node_reduction_ratio",
                "edge_reduction_ratio"
            ):
                print(f"{key}: {g[key]}")

    def save_report(self, output_file, use_pruning=True):
        graph = self.get_graph_stats()
        report = {
            "quality": self.get_quality_stats(),
            "graph": {
                key: graph[key] for key in (
                    "total_nodes", "total_edges", "avg_nodes", "avg_edges",
                    "max_nodes", "max_edges", "min_nodes", "min_edges"
                )
            }
        }
        if use_pruning:
            report["target_detection"] = {
                key: graph[key] for key in (
                    "total_target_nodes", "target_detection_fail",
                    "target_detection_rate"
                )
            }
            report["pruning"] = {
                key: graph[key] for key in (
                    "total_pruned_nodes", "total_pruned_edges",
                    "avg_pruned_nodes", "avg_pruned_edges",
                    "node_reduction_ratio", "edge_reduction_ratio"
                )
            }
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4)
        print(f"DFG report saved to {output_file}")

    def update_target_statistics(self, target_nodes):
        self.graph_stats["total_target_nodes"] += len(target_nodes)
        if not target_nodes:
            self.graph_stats["target_detection_fail"] += 1

    def update_pruning_statistics(self, before_nodes, after_nodes, before_edges, after_edges):
        self.graph_stats["total_pruned_nodes"] += before_nodes - after_nodes
        self.graph_stats["total_pruned_edges"] += before_edges - after_edges

    def visualize(self, dfg):
        print("=" * 60)
        print("DFG Nodes")
        print("=" * 60)
        for node in dfg["nodes"]:
            print(f"[{node.node_id}] {node.node_type:<20} line={node.lineno} text={node.text!r}")
        print("\n" + "=" * 60)
        print("Data Dependency Edges")
        print("=" * 60)
        for src, dst in dfg["edges"]:
            print(f"{src} -> {dst}")

    def to_dot(self, dfg):
        lines = ["digraph DFG {"]
        for node in dfg["nodes"]:
            label = f"{node.node_id}\\n{node.node_type}\\nL{node.lineno}"
            label = label.replace('"', '\\"')
            lines.append(f'{node.node_id} [label="{label}"];')
        for src, dst in dfg["edges"]:
            lines.append(f"{src} -> {dst};")
        lines.append("}")
        return "\n".join(lines)
