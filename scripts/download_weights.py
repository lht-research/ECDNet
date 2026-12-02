"""Fetch or open the release attachment and verify each weight before installation."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/lht-research/ECDNet/releases/download"


def verify(path, metadata):
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    if path.stat().st_size != metadata["size_bytes"] or digest.hexdigest() != metadata["sha256"]:
        raise ValueError(f"SHA-256 or size mismatch for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-zip", type=Path)
    args = parser.parse_args()
    destination = ROOT / "weights"
    manifest = json.loads((destination / "MANIFEST.json").read_text())
    metadata = manifest["archive"]
    filename = metadata["filename"]
    with TemporaryDirectory(dir=destination) as temporary:
        staging = Path(temporary)
        archive = args.from_zip
        if archive is None:
            archive = staging / filename
            tag = filename.removeprefix("ECDNet_weights_").removesuffix(".zip")
            with urlopen(f"{BASE}/{tag}/{filename}", timeout=120) as connection, archive.open("wb") as file:
                copyfileobj(connection, file)
        with ZipFile(archive) as bundle:
            for name, info in manifest["files"].items():
                with bundle.open(name) as source, (staging / name).open("wb") as target:
                    copyfileobj(source, target)
                verify(staging / name, info)
        for name in manifest["files"]:
            (staging / name).replace(destination / name)
            print(f"Verified {name}")
    print(f"Installed the weights from {filename}")


if __name__ == "__main__":
    main()
