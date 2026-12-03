
import json
from pathlib import Path
from typing import List, Optional

from src.loader.DatasetLoader import DatasetLoader
from src.type.Sample import Sample
from src.type.GitChange import GitChange


class CVEFixesDatasetLoader(DatasetLoader):
    def __init__(self, jsonl_path):
        self.jsonl_path = Path(jsonl_path)

    def load_samples(self) -> List[Sample]:
        samples = []

        total_records = 0
        skipped_records = 0
        generated_changes = 0

        for record in self.read_cvefixes_records():
            total_records += 1

            # Skip records without usable source code.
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

            # CVEFixes supplies method code, not necessarily
            # a complete file-level diff.
            change = GitChange(
                repo=repo_url,
                parent_commit=None,
                commit_hash=commit_hash,
                file_path=filename,
                previous_source=previous_source,
                current_source=current_source,
                diff="",
            )

            samples.extend(self.build_samples(change, record))
            generated_changes += 1

        print("=" * 50)
        print("CVEFixes Dataset Loading Report")
        print("=" * 50)
        print(f"Records read          : {total_records}")
        print(f"Changes generated     : {generated_changes}")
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

        vulnerable = Sample(
            repo=change.repo,
            parent_commit=change.parent_commit,
            commit_hash=change.parent_commit,
            file_path=change.file_path,
            source=change.previous_source,
            diff=change.diff,
            label=1,
            fix_commit_hash=fix_commit_hash,
            revision="vulnerable",
        )

        fixed = Sample(
            repo=change.repo,
            parent_commit=change.parent_commit,
            commit_hash=change.commit_hash,
            file_path=change.file_path,
            source=change.current_source,
            diff=change.diff,
            label=0,
            fix_commit_hash=fix_commit_hash,
            revision="fixed",
        )

        return [vulnerable, fixed]
