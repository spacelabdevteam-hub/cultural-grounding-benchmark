"""Download the questions from Hugging Face into data/ and check that they are the released files.

Usage: python get_data.py
"""
import hashlib
import pathlib
import sys
import urllib.request

VERSION = "0.1.0"
REVISION = "5a05dce8334f25bf7964016bc83c4bc86bd3a411"
URL = "https://huggingface.co/datasets/spacejourney/cultural-grounding-benchmark/resolve/{}/data/{}"
SHA256 = {
    "origin.jsonl": "faf8c4671018bd6c87dc376fd87573092e607feabd70787e57e88cccadab72f4",
    "citation.jsonl": "a5226f818d9687c6b826678393390c4903c54d480c4b7b9986586849cac9f98c",
    "route.jsonl": "81ddf6490d570c54298b7a661031fa2dbb2968b8dc6e84f12a71e79538d863eb",
}

def main():
    folder = pathlib.Path(__file__).resolve().parent / "data"
    folder.mkdir(exist_ok=True)
    for name, expected in SHA256.items():
        with urllib.request.urlopen(URL.format(REVISION, name), timeout=60) as reply:
            content = reply.read()
        if hashlib.sha256(content).hexdigest() != expected:
            sys.exit(f"{name} is not the file released as version {VERSION}. Nothing was saved for it.")
        (folder / name).write_bytes(content)
        print(f"{name}: {len(content.splitlines())} items, version {VERSION}")


if __name__ == "__main__":
    main()
