import json
from pathlib import Path


class Registry:
    """One atomic manifest per run. Accepted adapters are immutable."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "registry.json"
        self.state = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {
                "rounds": [],
                "best": 0,
                "active": 0,
                "replay": [],
                "seen": [],
                "stale": 0,
                "elapsed": 0,
            }
        )

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=2))
        tmp.replace(self.path)

    def version(self, index):
        if not 0 <= index < len(self.state["rounds"]):
            raise ValueError("Unknown round")
        row = self.state["rounds"][index]
        if not row["kept"]:
            raise ValueError("Discarded version")
        if not index:
            return None
        path = self.folder / row["adapter"]
        if not path.is_dir():
            raise FileNotFoundError(path)
        return path

    def best(self):
        return self.version(self.state["best"])

    def restore(self, index=None):
        index = self.state["best"] if index is None else index
        path = self.version(index)
        self.state["active"] = index
        self.save()
        return path

    def register(self, metrics, failures, adapter, accepted, wins):
        s = self.state
        index = len(s["rounds"])
        s["rounds"].append(
            {
                "index": index,
                "metrics": metrics,
                "failures": failures,
                "adapter": adapter.name if adapter and accepted else None,
                "kept": accepted,
                "wins": len(wins),
            }
        )
        if accepted:
            s.update(best=index, active=index, stale=0)
        else:
            s["stale"] += 1
        size = s["config"]["loop"].get("replay_size", 128)
        s["replay"] = (s["replay"] + wins)[-size:] if size else []
        self.save()
