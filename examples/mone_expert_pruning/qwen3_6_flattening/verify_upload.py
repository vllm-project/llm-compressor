import hashlib
import os
import sys

from huggingface_hub import HfApi

api = HfApi()
for repo, d in zip(sys.argv[1::2], sys.argv[2::2]):
    info = api.model_info(repo, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings}
    bad = []
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        r = remote.get(f)
        if r is None or r.size != os.path.getsize(p):
            bad.append(f)
            continue
        if f.endswith(".safetensors"):
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""):
                    h.update(chunk)
            if r.lfs is None or r.lfs.sha256 != h.hexdigest():
                bad.append(f)
    print(
        repo,
        "commit",
        info.sha[:8],
        info.last_modified,
        "files",
        len(os.listdir(d)),
        "mismatched",
        bad,
    )
