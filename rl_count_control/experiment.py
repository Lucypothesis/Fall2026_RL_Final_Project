"""Published-budget training, saved-policy replay, and separate Human evaluation."""
from __future__ import annotations
import csv
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

from . import core
from .data import ROOT, GraphDataset, load_human_labels, read_json, save_json, verify_integrity

POLICIES = ('rule','random','q_count_goal','q_delta','sarsa_count_goal','sarsa_delta')
SEEDS = (11,23,37,53,71)
TRACE_FIELDS = ['horizon','policy','training_seed','task_id','source_id','goal','actions',
    'canonical_node_ids','canonical_final_node_id','final_predicted_count','proxy_count_success',
    'edit_calls_per_deployment','counter_calls_per_deployment','undiscounted_proxy_return',
    'stop_reason','unseen_feature_decisions','human_joint','human_count_success','human_quality_failure']


def number(value):
    return str(Decimal(str(value)).quantize(Decimal('.01'),rounding=ROUND_HALF_UP))


def write_csv(path,rows):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score(data,rows,policy,seed,labels):
    """Human labels are attached only after all policy actions have finished."""
    scored = []
    aliases = data.document['canonical_node_aliases']
    for row in rows:
        source = data.sources[row['source_id']]
        final = aliases[row['final_node_id']]
        label = labels[final]
        human_exact = label['countable']=='yes' and int(label['observed_count'])==row['goal']
        enriched = row | dict(horizon=data.max_edits,policy=policy,training_seed=seed,
            source_id=source['physical_source_id'],canonical_final_node_id=final,
            canonical_node_ids=[aliases[nid] for nid in row['node_ids']],
            human_joint=human_exact and label['quality_ok']=='yes',
            human_count_success=human_exact,human_quality_failure=label['quality_ok']=='no')
        scored.append({k:enriched[k] for k in TRACE_FIELDS})
    return scored


def evaluate_models(root=ROOT,model_dir=None):
    root = Path(root)
    cfg = read_json(root/'configs/experiment.json')['training']
    labels = load_human_labels(root)
    model_dir = Path(model_dir) if model_dir else root/'artifacts/models'
    rows = []
    for horizon in (2,3,4):
        data = GraphDataset.load(horizon,root)
        snapshots = read_json(model_dir/f'horizon{horizon}.json')
        for seed in cfg['seeds']:
            for name in POLICIES:
                policy = (core.rule if name=='rule' else core.random_policy if name=='random' else
                          core.QTable.restore(snapshots[f'{name}__seed{seed}']).select)
                measured = core.evaluate(data,policy,'test',seed+300000,edit_cost=cfg['edit_cost'])
                rows.extend(score(data,measured,name,seed,labels))
    return rows


def summarize(rows):
    result = []
    for horizon in (2,3,4):
        for name in POLICIES:
            group = [r for r in rows if r['horizon']==horizon and r['policy']==name]
            if len(group)!=400 or len({r['source_id'] for r in group})!=8:
                raise ValueError('Expected400 related rows from8 physical Test originals')
            result.append(dict(horizon=horizon,policy=name,related_evaluation_rows=len(group),pending_joint=0,
                human_joint_rate=core.average(group,'human_joint'),
                mean_edits=core.average(group,'edit_calls_per_deployment'),
                final_quality_failure_rate=core.average(group,'human_quality_failure'),
                source_group_interval=core.grouped_bootstrap(group,'human_joint')))
    return dict(status='human_review_complete',by_horizon_policy=result,
        warning='Exploratory reuse of 8 inspected test originals; human labels never train policies; tasks/seeds are related')


def check_reference(root,rows,summary):
    key = lambda row:(row['horizon'],row['policy'],row['training_seed'],row['task_id'])
    expected = read_json(Path(root)/'artifacts/reference_traces.json')
    if sorted(rows,key=key)!=sorted(expected,key=key):
        raise ValueError('Saved-policy traces differ from the actual reported experiment')
    reference = read_json(Path(root)/'artifacts/reference_summary.json')
    index = lambda value:{(x['horizon'],x['policy']):x for x in value['by_horizon_policy']}
    if index(summary)!=index(reference):
        raise ValueError('Human evaluation or source-group intervals differ from reported results')


def save_results(out,rows,summary):
    out = Path(out)
    save_json(out/'evaluation_traces.json',rows)
    save_json(out/'summary.json',summary)
    write_csv(out/'comparison.csv',[dict(horizon=m['horizon'],policy=m['policy'],
        human_success_percent=number(100*m['human_joint_rate']),mean_edits=number(m['mean_edits']),
        lower_95_percent=number(100*m['source_group_interval']['lower_95']),
        upper_95_percent=number(100*m['source_group_interval']['upper_95']))
        for m in summary['by_horizon_policy']])


def new_output(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory; existing results are preserved: {out}')
    out.mkdir(parents=True)
    return out


def reproduce(out,root=ROOT):
    verified = verify_integrity(root)
    rows = evaluate_models(root)
    summary = summarize(rows)
    check_reference(root,rows,summary)
    out = new_output(out)
    save_results(out,rows,summary)
    save_json(out/'verification.json',verified | dict(reported_traces_matched=len(rows),
        reported_summaries_matched=18,new_image_calls=0))
    return dict(output=str(out),matched_related_traces=len(rows),matched_horizon_policy_summaries=18)


def retrain(out,root=ROOT,episodes=None):
    verify_integrity(root)
    out = new_output(out)
    cfg = read_json(Path(root)/'configs/experiment.json')['training']
    count = cfg['episodes'] if episodes is None else episodes
    curves = []
    for horizon in (2,3,4):
        data = GraphDataset.load(horizon,root)
        models = {}
        for seed in cfg['seeds']:
            for name in POLICIES[2:]:
                algorithm = 'q_learning' if name.startswith('q_') else 'sarsa'
                mode = 'delta' if name.endswith('_delta') else 'count_goal'
                config = core.LearnerConfig(algorithm=algorithm,mode=mode,
                    episodes=count,alpha=cfg['alpha'],gamma=cfg['gamma'],
                    epsilon_start=cfg['epsilon_start'],epsilon_end=cfg['epsilon_end'])
                model,curve,_ = core.train(data,config,seed,
                    checkpoint_every=cfg['checkpoint_every'],edit_cost=cfg['edit_cost'])
                models[f'{name}__seed{seed}'] = model.snapshot()
                curves.extend(r | dict(horizon=horizon,policy=name,training_seed=seed) for r in curve)
                print(f'Trained maximum{horizon} edits / {name} / seed{seed}',flush=True)
        if count==cfg['episodes']:
            if models!=read_json(Path(root)/f'artifacts/models/horizon{horizon}.json'):
                raise ValueError(f'Retrained horizon{horizon} Q-tables did not reproduce')
        save_json(out/f'models/horizon{horizon}.json',models)
    write_csv(out/'learning_curve.csv',curves)
    rows = evaluate_models(root,out/'models')
    summary = summarize(rows)
    if count==cfg['episodes']:
        check_reference(root,rows,summary)
        with (Path(root)/'artifacts/learning_curve.csv').open(encoding='utf-8-sig',newline='') as stream:
            published = list(csv.DictReader(stream))
        key = lambda r:(int(r['horizon']),r['policy'],int(r['training_seed']),int(r['episode']))
        for actual,expected in zip(sorted(curves,key=key),sorted(published,key=key),strict=True):
            if any(str(actual[k])!=str(v) for k,v in expected.items()):
                raise ValueError('Retrained learning curves differ from the final report')
    save_results(out,rows,summary)
    save_json(out/'verification.json',dict(episodes_per_config=count,
        q_tables_saved=60,exact_report_reproduction=count==cfg['episodes'],new_image_calls=0))
    return dict(output=str(out),q_tables_saved=60,exact_report_reproduction=count==cfg['episodes'])
