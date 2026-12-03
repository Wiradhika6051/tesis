
from abc import ABC
from pathlib import Path


class DatasetLoader(ABC):
    def __init__(self, jsonl_path):
        self.jsonl_path = Path(jsonl_path)

    def load_samples(self):
        pass