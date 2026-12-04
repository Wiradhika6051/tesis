
import difflib
import json
from pathlib import Path
from typing import List, Optional

from src.loader.DatasetLoader import DatasetLoader
from src.type.Sample import Sample
from src.type.GitChange import GitChange


class CVEFixesDatasetLoader(DatasetLoader):
    def __init__(self, jsonl_path):
        self.jsonl_path = Path(jsonl_path)

    @staticmethod
    def generate_diff(
        previous_source: str,
        current_source: str,
    ) -> str:
        """Generate a unified diff between vulnerable and fixed method code."""
        old_lines = previous_source.splitlines(keepends=True)
        new_lines = current_source.splitlines(keepends=True)

        # Ensure the final line is newline-terminated so diff output
        # remains well-formed even when the source lacks a trailing newline.
        if old_lines and not old_lines[-1].endswith(("\n", "\r")):
            old_lines[-1] += "\n"

        if new_lines and not new_lines[-1].endswith(("\n", "\r")):
            new_lines[-1] += "\n"

        return "".join(
            difflib.unified_diff(
                old_lines,
                new_lines,
                fromfile="before",
                tofile="after",
                n=3,
            )
        )

    def load_samples(self) -> List[Sample]:
        samples = []

        total_records = 0
        skipped_records = 0
        generated_changes = 0
        unchanged_records = 0

        for record in self.read_cvefixes_records():
            total_records += 1

            previous_source = record.get("code_before")
            current_source = record.get("code_after")

            if (
                not isinstance(previous_source, str)
                or not previous_source.strip()
                or not isinstance(current_source, str)
                or not current_source.strip()
            ):
                skipped_records += 1
                continue

            repo_url = record.get("repo_url")
            commit_hash = record.get("fix_commit_hash")
            filename = (
                record.get("filename")
                or record.get("new_path")
                or record.get("old_path")
            )

            if not repo_url or not commit_hash or not filename:
                skipped_records += 1
                continue

            # Exclude genuinely unchanged method pairs.
            if previous_source == current_source:
                unchanged_records += 1
                continue

            # CVEFixes supplies before/after method source, so derive
            # the diff directly rather than relying on a file-level diff.
            diff = self.generate_diff(
                previous_source,
                current_source,
            )

            if not diff:
                unchanged_records += 1
                continue

            change = GitChange(
                repo=repo_url,
                parent_commit=None,
                commit_hash=commit_hash,
                file_path=filename,
                previous_source=previous_source,
                current_source=current_source,
                diff=diff,
            )

            samples.extend(self.build_samples(change, record))
            generated_changes += 1

        print("=" * 50)
        print("CVEFixes Dataset Loading Report")
        print("=" * 50)
        print(f"Records read          : {total_records}")
        print(f"Changes generated     : {generated_changes}")
        print(f"Unchanged records     : {unchanged_records}")
        print(f"Records skipped       : {skipped_records}")
        print(f"Samples generated     : {len(samples)}")

        return samples

    def read_cvefixes_records(self):
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON at line {line_number}"
                    ) from exc

                yield record

    def build_samples(
        self,
        change: GitChange,
        record: Optional[dict] = None,
    ) -> List[Sample]:
        fix_commit_hash = change.commit_hash

        # CVEFixes provides the fix commit, but we do not infer its
        # parent commit from the method-pair record.
        unknown_parent = change.parent_commit

        vulnerable = Sample(
            repo=change.repo,
            parent_commit=unknown_parent,
            commit_hash=unknown_parent,
            file_path=change.file_path,
            source=change.previous_source,
            diff=change.diff,
            label=1,
            fix_commit_hash=fix_commit_hash,
            revision="vulnerable",
        )

        fixed = Sample(
            repo=change.repo,
            parent_commit=unknown_parent,
            commit_hash=fix_commit_hash,
            file_path=change.file_path,
            source=change.current_source,
            diff=change.diff,
            label=0,
            fix_commit_hash=fix_commit_hash,
            revision="fixed",
        )

        return [vulnerable, fixed]
