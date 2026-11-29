#!/usr/bin/env python3
"""Reproduce selected E04 rollouts and measure executed clicks; no training."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import traceback
import zipfile
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

BINS = ['inside (<=1)', 'just outside (1,1.25]', 'near (1.25,2]', 'far (>2)']

def radial_bin(rho):
    return BINS[0 if rho <= 1 else 1 if rho <= 1.25 else 2 if rho <= 2 else 3]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))

def write_csv(path, rows):
    if not rows:
        path.write_text('')
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)

def summarize(events, episodes):
    bad = [e for e in events if not e['success']]
    counts = Counter(e['radial_bin'] for e in events)
    badcounts = Counter(e['radial_bin'] for e in bad)
    by_episode = defaultdict(list)
    for e in bad:
        by_episode[(e['training_seed'], e['scenario_seed'])].append(e)
    def pct(n, d): return 100*n/d if d else None
    def quantile(values, q):
        if not values: return None
        v=sorted(values); i=(len(v)-1)*q; lo=int(i); hi=min(lo+1,len(v)-1)
        return v[lo]+(v[hi]-v[lo])*(i-lo)
    ratios=[e['normalized_distance'] for e in bad]
    return {'episodes':len(episodes), 'successful_episodes':sum(e['success'] for e in episodes),
            'click_attempts':len(events), 'correct_clicks':len(events)-len(bad), 'incorrect_clicks':len(bad),
            'correct_click_pct':pct(len(events)-len(bad),len(events)),
            'episodes_with_incorrect_clicks':len(by_episode),
            'incorrect_clicks_per_episode':len(bad)/len(episodes) if episodes else None,
            'incorrect_rho_median':quantile(ratios,.5), 'incorrect_rho_p90':quantile(ratios,.9),
            'incorrect_rho_p95':quantile(ratios,.95), 'incorrect_rho_max':max(ratios,default=None),
            'incorrect_boundary_error_px_median':quantile([e['boundary_error_px'] for e in bad],.5),
            'episode_weighted_just_outside_pct':statistics.mean(100*sum(e['radial_bin']==BINS[1] for e in v)/len(v) for v in by_episode.values()) if by_episode else None,
            'episode_weighted_within_2r_pct':statistics.mean(100*sum(e['normalized_distance']<=2 for e in v)/len(v) for v in by_episode.values()) if by_episode else None,
            'bins':[{'bin':b,'attempts':counts[b],'pct_all_attempts':pct(counts[b],len(events)),
                     'incorrect_attempts':badcounts[b],'pct_incorrect_attempts':pct(badcounts[b],len(bad))} for b in BINS]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', required=True, type=Path, help='Original multiseed ZIP or extracted study directory')
    p.add_argument('--seeds', type=int,nargs='+',default=[42,43,44,45,46])
    p.add_argument('--splits', nargs='+',choices=['rollout_validation','independent_test'],default=['rollout_validation','independent_test'])
    args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds) or len(set(args.splits))!=len(args.splits): p.error('Duplicate seeds or splits')
    import yaml
    import torch
    from src.data_factory.loaders.data_catalog import DataCatalog
    from src.policies.behavior_cloning import load_checkpoint
    from src.evaluation.evaluation import EvaluationConfig,evaluate_episode,compute_evaluation_metrics
    torch.set_num_threads(1)
    root=Path.cwd()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=root/'results'/'rollout_click_analysis'/stamp; out.mkdir(parents=True,exist_ok=False)
    archive=zipfile.ZipFile(args.study) if args.study.is_file() else None
    def read(name): return json.loads(archive.read(name) if archive else (args.study/name).read_text())
    events=[]; episodes=[]; checks=[]; failures=[]; groups=[]
    try:
        scenarios=read('scenarios.json')
        study=read('study.json')
        dump(out/'source_study.json',study); dump(out/'scenarios.json',scenarios)
        catalog=DataCatalog(str(root/'data/raw'))
        for seed in args.seeds:
            for split in args.splits:
                try:
                    prefix=f'E04/seed_{seed}'
                    selection=read(prefix+'/selection.json')['test' if split=='independent_test' else 'validation']
                    name=selection['checkpoint']
                    source=read(f'{prefix}/{split}/{selection.get("alias_of",name)}.json')
                    seeds=source['scenario_seeds']
                    if seeds!=scenarios[split]: raise ValueError('Scenario list mismatch')
                    run=root/'data/processed'/selection['dataset']/'experiments'/'mlp_synthetic_click'/'runs'/selection['run']
                    ckpath=run/'checkpoints'/name
                    if digest(ckpath)!=source['checkpoint_sha256']: raise ValueError('Checkpoint SHA256 mismatch')
                    cfg=yaml.safe_load((run/'config.yaml').read_text())
                    manifest=yaml.safe_load((run/'dataset_manifest.yaml').read_text())
                    if manifest!=read('inputs/E04.json')['manifest']: raise ValueError('Dataset manifest mismatch')
                    if cfg['training']['random_seed']!=seed: raise ValueError('Training seed mismatch')
                    first=next(e for es in manifest['episodes'].values() for e in es)
                    session=catalog.get_session(first['session_id'])
                    env=deepcopy({'environment':session['environment'],'collection':session['collection'],'operator':session.get('operator',{})})
                    ev=source['evaluation']; env['collection']['episode_timeout_sec']=ev['timeout_sec']
                    model,ckpt=load_checkpoint(ckpath,device='cpu')
                    if ckpt['inference_config']!=source['inference'] or ckpt['epoch']!=selection['epoch']: raise ValueError('Checkpoint configuration mismatch')
                    local_events=[]; local_eps=[]; summaries=[]
                    print(f'E04 seed {seed} {split} {name}: {len(seeds)} scenarios',flush=True)
                    for i,scenario in enumerate(seeds):
                        summary,traj=evaluate_episode(model,EvaluationConfig(deepcopy(env)),manifest,ckpt['inference_config'],ev,scenario)
                        original=source['episodes'][i]
                        for k in ('status','click_attempts','decision_count','initial_cursor','target_position','target_radius'):
                            if summary[k]!=original[k]: raise ValueError(f'Replay mismatch scenario {scenario}: {k}: {summary[k]} != {original[k]}')
                        common={'training_seed':seed,'split':split,'run':run.name,'checkpoint':name,'epoch':ckpt['epoch'],'scenario_seed':scenario}
                        clicks=[]
                        for t in traj:
                            if not t['click_attempted']: continue
                            dx=t['cursor_x']-t['target_x']; dy=t['cursor_y']-t['target_y']; r=t['target_radius']
                            d=math.hypot(dx,dy); rho=d/r
                            if bool(t['success'])!=(d<=r): raise ValueError('Geometry and task success disagree')
                            clicks.append({**common,'step':t['step'],'timestamp_sec':t['timestamp_sec'],'success':bool(t['success']),
                                'cursor_x':t['cursor_x'],'cursor_y':t['cursor_y'],'target_x':t['target_x'],'target_y':t['target_y'],'target_radius':r,
                                'relative_cursor_x_over_radius':dx/r,'relative_cursor_y_over_radius':dy/r,
                                'distance_px':d,'normalized_distance':rho,'boundary_error_px':d-r,'radial_bin':radial_bin(rho),
                                'click_probability':t['click_probability']})
                        if len(clicks)!=summary['click_attempts']: raise ValueError('Click count mismatch')
                        local_events.extend(clicks); summaries.append(summary)
                        local_eps.append({**common,'success':summary['status']=='success','target_radius':summary['target_radius'],
                            'click_attempts':len(clicks),'incorrect_clicks':sum(not c['success'] for c in clicks),
                            'first_click_rho':clicks[0]['normalized_distance'] if clicks else None,
                            'minimum_distance_px':summary['minimum_distance_px']})
                    metrics=compute_evaluation_metrics(summaries)
                    for k in ('total_episodes','successful','episodes_reaching_target','total_click_attempts','total_policy_decisions'):
                        if metrics[k]!=selection[k]: raise ValueError(f'Aggregate replay mismatch: {k}')
                    checks.append({'seed':seed,'split':split,'run':run.name,'checkpoint':name,'sha256':digest(ckpath),'matched':True,'metrics':metrics})
                    events.extend(local_events); episodes.extend(local_eps)
                    groups.append({'training_seed':seed,'split':split,**summarize(local_events,local_eps)})
                except Exception:
                    failures.append({'seed':seed,'split':split,'error':traceback.format_exc()}); print(failures[-1]['error'],flush=True)
        for split in args.splits:
            groups.append({'training_seed':'pooled','split':split,**summarize([e for e in events if e['split']==split],[e for e in episodes if e['split']==split])})
        dump(out/'radial_summary.json',groups)
        write_csv(out/'radial_bins.csv',[{'training_seed':g['training_seed'],'split':g['split'],**b} for g in groups for b in g['bins']])
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            for split in args.splits:
                g=next(g for g in groups if g['training_seed']=='pooled' and g['split']==split)
                fig,ax=plt.subplots(figsize=(8,4)); ax.bar(['Inside','1–1.25 r','1.25–2 r','>2 r'],[b['pct_incorrect_attempts'] or 0 for b in g['bins']]); ax.set(ylabel='% of incorrect click attempts',title=f'E04 — {split}: radial error distribution'); ax.grid(axis='y',alpha=.2); fig.tight_layout(); fig.savefig(out/f'{split}_radial.png',dpi=160); plt.close(fig)
                es=[e for e in events if e['split']==split]; fig,ax=plt.subplots(figsize=(6,6))
                for good,label in [(False,'Incorrect'),(True,'Correct')]:
                    subset=[e for e in es if e['success']==good]; ax.scatter([e['relative_cursor_x_over_radius'] for e in subset],[e['relative_cursor_y_over_radius'] for e in subset],s=5,alpha=.15,label=label)
                ax.add_patch(plt.Circle((0,0),1,fill=False,linewidth=2)); ax.set_aspect('equal'); ax.set(xlabel='(cursor x − target x) / radius',ylabel='(cursor y − target y) / radius',title=f'E04 — {split}: executed clicks'); ax.legend(); fig.tight_layout(); fig.savefig(out/f'{split}_click_map.png',dpi=160); plt.close(fig)
        except Exception:
            failures.append({'plot_error':traceback.format_exc()})
    except Exception:
        failures.append({'fatal':traceback.format_exc()})
    finally:
        if archive: archive.close()
        write_csv(out/'click_events.csv',events); write_csv(out/'episodes.csv',episodes)
        dump(out/'replay_verification.json',checks); dump(out/'failures.json',failures)
        dump(out/'completion.json',{'expected_replays':len(args.seeds)*len(args.splits),'verified_replays':len(checks),'failure_count':len(failures),'note':'Repeated clicks are correlated; pooled attempt percentages weight repetitive episodes more heavily. Episode-weighted percentages condition on episodes with incorrect clicks. This is retrospective diagnosis, not a fresh independent test.'})
        shutil.copy2(Path(__file__),out/'analyze_rollout_clicks.py')
        zipped=shutil.make_archive(str(out),'zip',root_dir=out)
        print(f'Archive: {zipped}\nVerified: {len(checks)}; failures: {len(failures)}',flush=True)
    return bool(failures)

if __name__=='__main__':
    raise SystemExit(main())
