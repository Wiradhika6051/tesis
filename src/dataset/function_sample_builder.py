import ast
import copy
import textwrap

from src.cfg.cfg_builder import CFGBuilder


class FunctionSampleBuilder:

    def build(self, sample):
        source = sample.source or ""
    
        # Normalize indentation in extracted function/method snippets.
        source = textwrap.dedent(source)
    
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return []
    
        functions = self._find_functions(tree, source)
        changed_seed_lines = set(sample.seed_lines or [])
        function_samples = []
        # print("SOURCE:\n", sample.source)
        # print("SAMPLE SEED LINES:", sample.seed_lines)
        # print("FUNCTIONS:")
        # for function in functions:
        #     print(
        #         function["qualified_name"],
        #         function["start"],
        #         function["end"],
        #         function["body_lines"],
        #     )
        for function in functions:
            print(
                "FILE:", sample.file_path,
                "REVISION:", sample.revision,
                "LABEL:", sample.label,
            )
            print("Original seeds:", sorted(changed_seed_lines))
            print(
                "Function:", function["qualified_name"],
                "range:", function["start"], function["end"],
            )
            print("Region contains seeds:", sorted(
                changed_seed_lines & function["region_lines"]
            ))
            changed_lines = sorted(
                changed_seed_lines & function["region_lines"]
            )

            function_sample = copy.deepcopy(sample)

            # May be empty: retained so pairing can find the counterpart.
            function_sample.seed_lines = changed_lines
            
            function_sample.function_name = function["name"]
            function_sample.qualified_name = function["qualified_name"]
            function_sample.function_start = function["start"]
            function_sample.function_end = function["end"]
            function_sample.function_source = function["source"]
            function_sample.function_is_async = function["is_async"]
            function_sample.function_body_lines = sorted(
                function["body_lines"]
            )
            
            # Translate original-file lines to extracted-function lines.
            function_sample.relative_seed_lines = sorted({
                line - function_sample.function_start + 1
                for line in changed_lines
            })

            function_sample.parent_sample_id = self._sample_id(sample)
            function_sample.sample_id = self._function_sample_id(
                sample, function
            )

            function_samples.append(function_sample)

        return function_samples

    @staticmethod
    def _find_functions(tree, source):
        functions = []

        def visit(node, scope):
            for child in ast.iter_child_nodes(node):

                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = child.lineno
                    
                    end = max(
                        (
                            getattr(descendant, "lineno", start)
                            for descendant in ast.walk(child)
                            if hasattr(descendant, "lineno")
                        ),
                        default=start,
                    )


                    nested_spans = []

                    for descendant in ast.walk(child):
                        if descendant is child:
                            continue

                        if isinstance(
                            descendant,
                            (
                                ast.FunctionDef,
                                ast.AsyncFunctionDef,
                                ast.ClassDef,
                            ),
                        ):
                            nested_end = max(
                                (
                                    getattr(node, "lineno", descendant.lineno)
                                    for node in ast.walk(descendant)
                                    if hasattr(node, "lineno")
                                ),
                                default=descendant.lineno,
                            )

                            nested_spans.append((
                                descendant.lineno,
                                nested_end,
                            ))


                    # The complete function region, including the def declaration.
                    region_lines = set(range(start, end + 1))

                    # The function body excludes the def declaration itself.
                    body_lines = region_lines.copy()
                    body_lines.discard(start)

                    # Exclude nested functions and classes from the outer function body.
                    for nested_start, nested_end in nested_spans:
                        body_lines.difference_update(
                            range(nested_start, nested_end + 1)
                        )
                    builder = CFGBuilder()
                    builder.source = source
                    functions.append({
                        "name": child.name,
                        "qualified_name": ".".join(scope + [child.name]),
                        "start": start,
                        "end": end,
                        "region_lines": region_lines,
                        "body_lines": body_lines,
                        # "source": ast.get_source_segment(source, child) or "",
                        "source": builder.get_source_segment_compat(child) or "",
                        "is_async": isinstance(child, ast.AsyncFunctionDef),
                    })

                    visit(child, scope + [child.name])

                elif isinstance(child, ast.ClassDef):
                    visit(child, scope + [child.name])

                else:
                    visit(child, scope)

        visit(tree, [])
        return functions

    @staticmethod
    def _sample_id(sample):
        return "{}:{}:{}".format(
            sample.repo,
            sample.commit_hash,
            sample.file_path,
        )

    @staticmethod
    def _function_sample_id(sample, function):
        return "{}:{}:{}:{}:{}".format(
            sample.repo,
            sample.commit_hash,
            sample.file_path,
            function["qualified_name"],
            function["start"],
        )