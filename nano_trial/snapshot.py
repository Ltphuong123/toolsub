"""Verify that an isolated trial leaves existing application data untouched."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    manifest = ROOT / ".runtime/nano-main-snapshot.json"
    versions = {name: importlib.metadata.version(name) for name in (
        "torch", "torchaudio", "transformers", "torchcodec", "numpy",
    )}
    if args.verify:
        before = json.loads(manifest.read_text("utf-8"))
        assert versions == before["versions"], "Main Python packages changed"
        for name, digest in before["files"].items():
            assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
        print(json.dumps({"verified": len(before["files"]), "main_versions": versions}))
    else:
        files = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                 for path in (ROOT / "data/voice_studio").rglob("*")
                 if path.is_file() and "playback_cache" not in path.parts}
        manifest.write_text(json.dumps({"versions": versions, "files": files}, indent=2), encoding="utf-8")
        print(json.dumps({"protected": len(files), "main_versions": versions}))


if __name__ == "__main__":
    main()
