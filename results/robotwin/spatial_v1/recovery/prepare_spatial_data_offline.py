"""Recover interrupted dataset transport with verified local ZIP archives."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import zipfile


def digest(path):
    value=hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            value.update(chunk)
    return value.hexdigest()


def main():
    root=Path("/data/pi_robotwin_vggt")
    run=root/"experiments/spatial_v1"
    sys.path.insert(0,str(root/"tools"))
    from fetch_checkpoint import download_ranges
    source=json.loads((run/"tools/sources.json").read_text())["huggingface"]
    archives=run/"data/verified-archives"
    archives.mkdir(exist_ok=True)
    mapping={}
    verified=[]
    if shutil.disk_usage(run).free<7*1024**3:
        raise ValueError("Insufficient space for verified archives, samples and training checkpoints")
    for item in source["files"]:
        task=Path(item["path"]).parent.name
        target=archives/(task+".zip")
        url=f"https://huggingface.co/datasets/{source['repo_id']}/resolve/{source['revision']}/{item['path']}"
        if not target.exists():
            partial=target.with_suffix(".zip.part")
            download_ranges(url,partial,item,chunk_bytes=8<<20)
            if partial.stat().st_size!=item["size_bytes"] or digest(partial)!=item["sha256"]:
                raise ValueError("A downloaded dataset archive failed its full checksum")
            partial.replace(target)
        if target.stat().st_size!=item["size_bytes"] or digest(target)!=item["sha256"]:
            raise ValueError("An existing dataset archive failed its full checksum")
        mapping[url]=target
        verified.append({**item,"local_path":str(target),"full_archive_sha256_verified":True})
    specification=importlib.util.spec_from_file_location("frozen_spatial_data_preparation",run/"tools/prepare_data.py")
    preparation=importlib.util.module_from_spec(specification)
    specification.loader.exec_module(preparation)

    def local_archive(url, **kwargs):
        if url not in mapping:
            raise ValueError("The frozen data preparation requested an unexpected dataset")
        return zipfile.ZipFile(mapping[url])

    preparation.RemoteZip=local_archive
    sys.argv=["prepare_data.py","--root",str(run/"data"),"--sources",str(run/"tools/sources.json"),
              "--protocol",str(run/"protocol.json")]
    preparation.main()
    (run/"data/archive-verification.json").write_text(json.dumps({"passed":True,"files":verified,
        "transport":"Four workers with eight-MiB ranges, partial-byte retries and full LFS SHA256 validation",
        "frozen_data_preparation_sha256":digest(run/"tools/prepare_data.py")},indent=2)+"\n")
    print(json.dumps({"passed":True,"archives_verified":len(verified),"data_manifest":str(run/"data/manifest.json")}),flush=True)


if __name__=="__main__":
    main()
