"""Optional release download with a fixed hash and allowlisted archive members."""
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

from .data import ROOT,read_json,sha256,verify_integrity


def download_images(root=ROOT):
    root = Path(root)
    verify_integrity(root)
    info = read_json(root/'data/image_archive.json')
    expected = {node['image_path']:node['image_sha256']
                for node in read_json(root/'data/collection.json')['nodes']}
    # Download outside the Git worktree. Never extract arbitrary paths/links.
    with tempfile.TemporaryDirectory(prefix='rl-images-') as work:
        archive = Path(work)/info['filename']
        with urllib.request.urlopen(info['url'],timeout=120) as response,archive.open('wb') as target:
            shutil.copyfileobj(response,target)
        if archive.stat().st_size!=info['bytes'] or sha256(archive)!=info['sha256']:
            raise ValueError('Release archive checksum mismatch')
        with tarfile.open(archive,'r:gz') as source:
            members = source.getmembers()
            if len(members)!=len(expected) or {m.name for m in members}!=set(expected):
                raise ValueError('Unexpected archive member list')
            for member in members:
                if not member.isfile() or Path(member.name).is_absolute() or '..' in Path(member.name).parts:
                    raise ValueError('Archive links or unsafe path rejected')
                path = root/'data'/member.name
                if path.exists():
                    if sha256(path)!=expected[member.name]:
                        raise ValueError('Preserve differing existing image')
                    continue
                path.parent.mkdir(parents=True,exist_ok=True)
                with source.extractfile(member) as data,path.open('xb') as target:
                    shutil.copyfileobj(data,target)
                if sha256(path)!=expected[member.name]:
                    raise ValueError('Extracted image hash mismatch')
    return verify_integrity(root,images=True)
