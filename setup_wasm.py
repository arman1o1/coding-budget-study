"""Download and verify the optional single-file CPython WASI guest."""
import hashlib
from pathlib import Path
import tempfile
from urllib.request import urlopen


def main():
    root = Path(__file__).resolve().parent / ".runtime"
    root.mkdir(exist_ok=True)
    target = root / "python.wasm"
    expected = "e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763"
    if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
        print(target)
        return
    url = ("https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/"
           "python/3.12.0%2B20231211-040d5a6/python-3.12.0.wasm")
    with urlopen(url, timeout=120) as source:
        data = source.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("CPython WASI checksum mismatch")
    with tempfile.NamedTemporaryFile(dir=root, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(target)
    print(target)


if __name__ == "__main__":
    main()
