from __future__ import annotations
from pathlib import Path
import orjson as json

class Cfg:
    def __init__(self, d: dict):
        self._d = d

    def get(self, path: str, default=None):
        cur = self._d
        for part in path.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                return default
        return cur

    @staticmethod
    def load(path: str | Path) -> "Cfg":
        import yaml
        with open(path, "r", encoding="utf-8") as f:
            d = yaml.safe_load(f)
        return Cfg(d)
