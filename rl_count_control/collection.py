"""Optional fresh image collection, never called by CPU reproduction/training.

This reruns frozen tools, not the old development pilots. New pixels need new
human judgments and are not automatically the reported cached experiment.
"""
import csv
from pathlib import Path

from .data import ROOT,read_json,save_json,sha256
from .images import FrozenModels,action_prompt


def collect_images(output,root=ROOT,*,gpu=0,execute=False,download_models=False):
    cfg = read_json(Path(root)/'configs/experiment.json')
    plan = dict(sources=len(cfg['sources']),maximum_depth=4,replicas=2,
        maximum_source_calls=16,maximum_edit_calls=960,maximum_counter_calls=976,
        warning='Fresh outputs require fresh Human evaluation; published scores are not assumed.')
    if not execute:
        return plan | dict(status='dry_run',image_calls=0,
            execute_command='Add --execute only when you intend to spend the GPU calls.')
    out = Path(output)
    config_path = out/'collection_config.json'
    if config_path.exists():
        if read_json(config_path)!=cfg:
            raise ValueError('Collection config changed; use a different output directory')
    elif out.exists():
        raise FileExistsError('Refuse an existing output without a matching frozen config')
    save_json(config_path,cfg)
    # An interrupted inference is never silently repeated or counted as success.
    for attempt in (out/'attempts').glob('*.json'):
        if not (out/'records'/attempt.name).exists():
            raise RuntimeError('Interrupted inference; inspect before explicitly using a new directory')
    models = None
    def call(key,kind,expected,producer,destination=None):
        nonlocal models
        record,attempt = out/'records'/f'{key}.json',out/'attempts'/f'{key}.json'
        if record.exists():
            saved = read_json(record)
            if saved['expected']!=expected or not attempt.exists():
                raise ValueError('Stored call differs from frozen inputs')
            if destination is not None and sha256(destination)!=saved['result']['image_sha256']:
                raise ValueError('Stored pixels changed')
            return saved['result']
        if attempt.exists() or (destination is not None and destination.exists()):
            raise RuntimeError('Orphan/interrupted call; no automatic retry')
        if models is None:
            models = FrozenModels(cfg,gpu=gpu,download=download_models)
        save_json(attempt,dict(kind=kind,expected=expected))
        result = producer(models)
        if destination is not None:
            result['image_sha256'] = sha256(destination)
        save_json(record,dict(expected=expected,result=result))
        print(kind,key,flush=True)
        return result

    nodes,sources = {},[]
    def count_node(source,nid,path,replica,parent=None,action=None,adds=0):
        result = call(nid+'__count','count',dict(node_id=nid,category=source['category'],
            image_sha256=sha256(path)),lambda m:m.count(path,source['category']))
        node = dict(node_id=nid,source_id=source['source_id'],replica=replica,
            depth=0 if parent is None else nodes[parent]['depth']+1,additions=adds,
            parent_node=parent,incoming_action=action,children={},
            image_path=str(path.relative_to(out)),image_sha256=sha256(path),
            predicted_count=result['predicted_count'],parse_error=result['parse_error'])
        nodes[nid] = node
        return node

    # Freeze goals from every original before collecting any edit branches.
    for source in cfg['sources']:
        sid,nid = source['source_id'],source['source_id']+'__root'
        path = out/'images'/f'{nid}.png'
        expected = dict(prompt=source['prompt'],seed=source['seed'])
        call(nid+'__source','source',expected,
             lambda m,s=source,p=path:m.generate(s['prompt'],s['seed'],p),path)
        node = count_node(source,nid,path,None)
        n = node['predicted_count']
        goals = [n+d for d in cfg['goal_offsets'] if n+d>=0] if n is not None else []
        sources.append(source | dict(goals=goals,root_node=nid))
    save_json(out/'goals.json',{s['source_id']:s['goals'] for s in sources})

    def visit(source,replica,path,parent):
        action = 'add' if path[-1]=='A' else 'remove'
        nid = f"{source['source_id']}__r{replica+1:02d}__{path}"
        destination = out/'images'/f'{nid}.png'
        seed = source['edit_seeds'][f'r{replica+1:02d}'][path]
        prompt = action_prompt(action,source['category'],parent['predicted_count'],parent['additions'])
        expected = dict(parent_image_sha256=parent['image_sha256'],prompt=prompt,seed=seed)
        call(nid+'__edit','edit',expected,
             lambda m:m.generate(prompt,seed,destination,image=out/parent['image_path']),destination)
        node = count_node(source,nid,destination,replica,parent['node_id'],action,
                          parent['additions']+(action=='add'))
        if len(path)<4 and node['predicted_count'] is not None and not node['parse_error']:
            node['children'] = {a:visit(source,replica,path+c,node) for a,c in [('add','A'),('remove','D')]}
        return nid

    for source in sources:
        node = nodes[source['root_node']]
        if node['predicted_count'] is None or node['parse_error']:
            continue
        for replica in (0,1):
            for action,letter in [('add','A'),('remove','D')]:
                node['children'][f'r{replica+1:02d}_{action}'] = visit(source,replica,letter,node)
    save_json(out/'measured_collection.json',dict(sources=sources,nodes=nodes))
    review = out/'human_review.csv'
    if not review.exists():
        with review.open('w',encoding='utf-8',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=['node_id','observed_count','countable','quality_ok'])
            writer.writeheader()
            writer.writerows(dict(node_id=nid) for nid in nodes)
    from .review import write_review
    write_review(out,nodes)
    return plan | dict(status='collected_human_review_required',images=len(nodes),
        output=str(out),human_defaults='All judgments remain blank; never filled with yes.')
