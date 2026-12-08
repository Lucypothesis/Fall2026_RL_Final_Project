"""Portable measured graph validation; human labels are loaded separately."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            result.update(block)
    return result.hexdigest()


def save_json(path,value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


class GraphDataset:
    def __init__(self,document):
        self.document = document
        if document.get('schema_version')!=1 or document.get('kind')!='measured_image_graph':
            raise ValueError('Only actual measured image graphs are accepted')
        self.kind = document['kind']
        self.max_edits = document['max_edits']
        if type(self.max_edits) is not int or self.max_edits not in (2,3,4):
            raise ValueError('The published budgets are2,3,4')
        self.sources = {s['source_id']:s for s in document['sources']}
        if not self.sources or len(self.sources)!=len(document['sources']):
            raise ValueError('Duplicate or empty source list')
        self.nodes = document['nodes']
        self.validate()

    @classmethod
    def load(cls,horizon,root=ROOT):
        return cls(read_json(Path(root)/f'data/graphs/horizon{horizon}.json'))

    def validate(self):
        if self.document.get('split_frozen_before_collection') is not True:
            raise ValueError('Source train/test split must be frozen before collection')
        if {s['split'] for s in self.sources.values()}!={'train','test'}:
            raise ValueError('Source-level train and test splits are required')
        seen,image_splits,physical_splits = set(),{},{}
        aliases = self.document['canonical_node_aliases']
        for sid,source in self.sources.items():
            physical = source['physical_source_id']
            if physical in physical_splits and physical_splits[physical]!=source['split']:
                raise ValueError('Replicas of one physical original cross splits')
            physical_splits[physical] = source['split']
            if source['category'] not in ('apple','mug') or source['scene'] not in ('clean','table'):
                raise ValueError('Unknown category/scene')
            if not source['goals'] or len(set(source['goals']))!=len(source['goals']):
                raise ValueError('Missing or duplicate frozen goals')
            if any(type(g) is not int or g<0 for g in source['goals']):
                raise ValueError('Goals must be nonnegative integers')
            pending = [(source['root_node'],None,None,0,0)]
            while pending:
                nid,parent,action,depth,adds = pending.pop()
                if nid in seen:
                    raise ValueError('Cycle or shared logical node')
                seen.add(nid)
                node = self.nodes[nid]
                expected = dict(source_id=sid,parent_node=parent,incoming_action=action,
                                depth=depth,additions=adds)
                if any(node.get(k)!=v for k,v in expected.items()):
                    raise ValueError('Invalid measured parent/action chain')
                count = node['predicted_count']
                if count is not None and (type(count) is not int or count<0):
                    raise ValueError('Invalid automatic count')
                if node.get('parse_error') and count is not None:
                    raise ValueError('Counter parse failure cannot be a usable count')
                digest = node['image_sha256']
                if digest in image_splits and image_splits[digest]!=source['split']:
                    raise ValueError('Identical image in Train and Test')
                image_splits[digest] = source['split']
                usable = count is not None and not node.get('parse_error')
                required = {'add','remove'} if usable and depth<self.max_edits else set()
                if set(node['children'])!=required:
                    raise ValueError('Unmeasured transition: never impute count+/-1')
                if aliases[nid]!=node['node_id']:
                    raise ValueError('Canonical image alias mismatch')
                for a,child in node['children'].items():
                    pending.append((child,nid,a,depth+1,adds+(a=='add')))
        if seen!=set(self.nodes) or seen!=set(aliases):
            raise ValueError('Orphan or missing nodes')

    def tasks(self,split):
        from .core import Task
        if split not in ('train','test'):
            raise ValueError('Unknown split')
        return [Task(f'{sid}__goal{g}',sid,g) for sid,s in sorted(self.sources.items())
                if s['split']==split for g in s['goals']]


def load_human_labels(root=ROOT):
    with (Path(root)/'data/human_review.csv').open(encoding='utf-8-sig',newline='') as stream:
        rows = list(csv.DictReader(stream))
    labels = {r['node_id']:r for r in rows}
    if len(labels)!=len(rows):
        raise ValueError('Duplicate human evaluation row')
    for row in rows:
        if (row['countable'] not in ('yes','no') or row['quality_ok'] not in ('yes','no')
            or (row['countable']=='yes' and not row['observed_count'].isascii())
            or (row['countable']=='yes' and not row['observed_count'].isdigit())
            or (row['countable']=='no' and row['observed_count'])):
            raise ValueError('Complete explicit Human evaluation required; no defaults')
    return labels


def verify_integrity(root=ROOT,images=False):
    root = Path(root).resolve()
    manifest = read_json(root/'data/integrity.json')
    for name,expected in manifest.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha256(path)!=expected:
            raise ValueError('Frozen artifact changed: '+name)
    graphs = [GraphDataset.load(h,root) for h in (2,3,4)]
    labels = load_human_labels(root)
    collection = read_json(root/'data/collection.json')['nodes']
    if len(collection)!=976 or len(labels)!=976:
        raise ValueError('Expected976 measured images and human judgments')
    if set(labels)!={n['node_id'] for n in collection}:
        raise ValueError('Human/image coverage mismatch')
    if images:
        for node in collection:
            if sha256(root/'data'/node['image_path'])!=node['image_sha256']:
                raise ValueError('Image pixels changed: '+node['node_id'])
    return dict(status='verified',horizons=[2,3,4],physical_originals=16,
        train_originals=8,test_originals=8,measured_images=976,actual_edits=960,
        tasks_per_split=len(graphs[-1].tasks('test')),image_pixels_checked=images,
        artifact_files_checked=len(manifest))
