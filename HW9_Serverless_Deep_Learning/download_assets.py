"""Download the frozen Homework 9 reference assets and verify asset_manifest.json."""
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json

BASE = "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle"
ASSETS = {
    "hair_classifier_v1.onnx.data": f"{BASE}/hair_classifier_v1.onnx.data",
    "hair_classifier_v1.onnx": f"{BASE}/hair_classifier_v1.onnx",
    "sample.jpeg": "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg",
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def expected_hashes(manifest_path: Path):
    if not manifest_path.exists():
        print("asset_manifest.json not found; skipping manifest comparison.")
        return {}
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    found = {}
    def walk(obj):
        if isinstance(obj, dict):
            name = obj.get("file") or obj.get("filename") or obj.get("name")
            digest = obj.get("sha256") or obj.get("checksum")
            if name and digest:
                found[name] = digest.lower()
            for k, v in obj.items():
                if isinstance(v, str) and k in ASSETS and len(v) == 64:
                    found[k] = v.lower()
                else:
                    walk(v)
        elif isinstance(obj, list):
            for item in obj:
                walk(item)
    walk(data)
    return found

def main():
    for filename, url in ASSETS.items():
        path = Path(filename)
        if not path.exists():
            print(f"Downloading {filename}...")
            with urlopen(url, timeout=60) as response:
                path.write_bytes(response.read())
        print(f"{filename}: {sha256(path)}")

    expected = expected_hashes(Path("asset_manifest.json"))
    failures = []
    for filename, digest in expected.items():
        if filename in ASSETS and Path(filename).exists():
            actual = sha256(Path(filename))
            if actual != digest:
                failures.append(f"{filename}: expected {digest}, got {actual}")
    if failures:
        raise SystemExit("Checksum mismatch:\n" + "\n".join(failures))
    if expected:
        print("Manifest checksum checks passed for the hashes found.")
    print("Assets ready. Keep the ONNX file and .onnx.data file together.")

if __name__ == "__main__":
    main()
