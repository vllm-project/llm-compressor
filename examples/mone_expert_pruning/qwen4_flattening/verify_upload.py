"""Verify uploaded repos against local directories: every local file (including
subfolders) exists remotely with the same size, and safetensors match by SHA-256.

usage: python verify_upload.py <repo> <dir> [<repo> <dir> ...]
"""

import hashlib
import os
import sys

from huggingface_hub import HfApi

api = HfApi()
failed = False
for repo, directory in zip(sys.argv[1::2], sys.argv[2::2]):
    info = api.model_info(repo, files_metadata=True)
    remote = {sibling.rfilename: sibling for sibling in info.siblings}
    local = [
        os.path.relpath(os.path.join(root, file), directory)
        for root, _, files in os.walk(directory)
        for file in files
    ]
    bad = []
    for name in sorted(local):
        path = os.path.join(directory, name)
        sibling = remote.get(name)
        if sibling is None or sibling.size != os.path.getsize(path):
            bad.append(name)
            continue
        if name.endswith(".safetensors"):
            digest = hashlib.sha256()
            with open(path, "rb") as file:
                for chunk in iter(lambda: file.read(1 << 24), b""):
                    digest.update(chunk)
            if sibling.lfs is None or sibling.lfs.sha256 != digest.hexdigest():
                bad.append(name)
    failed |= bool(bad)
    print(
        repo,
        "commit",
        info.sha[:8],
        "private",
        info.private,
        "files",
        len(local),
        "OK" if not bad else f"MISMATCH {bad}",
    )
sys.exit(1 if failed else 0)
