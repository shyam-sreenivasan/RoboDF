#!/usr/bin/env python3
"""RoboDF multi-seed validation. Place in repository root; see --help."""
import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = {
    'E01': ('dataset_001', 'mlp_baseline', 'run_31cb5d496ea5'),
    'E02': ('dataset_002', 'mlp_augmented_spatial', 'run_103ad6b314e0'),
    'E03': ('dataset_003', 'mlp_synthetic_click', 'run_4d9b6869dc77'),
    'E04': ('dataset_004', 'mlp_synthetic_click', 'run_53ead373bce6'),
}
METRICS = ['reach_rate', 'success_rate', 'success_given_reach', 'average_minimum_distance_px',
           'average_final_distance_px', 'average_trajectory_length_px', 'total_click_attempts',
           'unsuccessful_click_attempts', 'validation_loss']


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def csvout(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)


def aggregate(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in keys), []).append(row)
    result = []
    for key, group in sorted(groups.items()):
        out = dict(zip(keys, key)); out['runs'] = len(group)
        for m in METRICS:
            vals = [r[m] for r in group if r.get(m) is not None]
            out.update({f'{m}_n': len(vals), f'{m}_mean': statistics.mean(vals) if vals else None,
                        f'{m}_sd': statistics.stdev(vals) if len(vals) > 1 else None,
                        f'{m}_min': min(vals) if vals else None, f'{m}_max': max(vals) if vals else None})
        result.append(out)
    return result


def summarize(out, rows, selected):
    csvout(out/'all_checkpoint_metrics.csv', rows)
    csvout(out/'selected_checkpoints.csv', selected)
    fixed = [r for r in rows if r['split'] == 'rollout_validation']
    csvout(out/'checkpoint_summary.csv', aggregate(fixed, ['experiment', 'checkpoint']))
    csvout(out/'selected_summary.csv', aggregate(selected, ['experiment', 'split']))
    # Paired contrasts use the same training seed and rollout scenarios.
    test = {(r['experiment'], r['training_seed']): r for r in selected if r['split'] == 'independent_test'}
    pairs = []
    for a,b in [('E01','E02'),('E02','E03'),('E03','E04'),('E01','E04')]:
        for seed in sorted({k[1] for k in test}):
            if (a,seed) in test and (b,seed) in test:
                x,y = test[a,seed],test[b,seed]
                pairs.append({'from':a,'to':b,'training_seed':seed,
                              'reach_delta_pp':100*(y['reach_rate']-x['reach_rate']),
                              'success_delta_pp':100*(y['success_rate']-x['success_rate'])})
    csvout(out/'paired_test_differences.csv', pairs)
    if not test:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in ['reach_rate','success_rate','success_given_reach']:
        fig, ax = plt.subplots(figsize=(7,4), layout='constrained')
        for i, exp in enumerate(EXPERIMENTS):
            vals = [100*r[metric] for (e,s),r in sorted(test.items()) if e==exp and r[metric] is not None]
            if vals:
                ax.scatter([i]*len(vals),vals,alpha=.65)
                ax.errorbar(i,statistics.mean(vals),yerr=statistics.stdev(vals) if len(vals)>1 else 0,
                            fmt='s', capsize=5, color='black')
        ax.set(xticks=range(4),xticklabels=list(EXPERIMENTS),ylim=(-5,105),ylabel='Percent',
               title=f'Independent test: {metric.replace("_"," ")} (mean ± sample SD)')
        ax.grid(axis='y',alpha=.2); fig.savefig(out/f'test_{metric}.png',dpi=150); plt.close(fig)
    for metric in ['reach_rate','success_rate']:
        fig, ax = plt.subplots(figsize=(8,4),layout='constrained')
        for exp in EXPERIMENTS:
            points = []
            for epoch in [25,50,75,100]:
                vals = [100*r[metric] for r in fixed if r['experiment']==exp and r['checkpoint']==f'epoch_{epoch:04d}.pt']
                if vals: points.append((epoch,statistics.mean(vals),statistics.stdev(vals) if len(vals)>1 else 0))
            if points:
                x,y,s = zip(*points); ax.errorbar(x,y,yerr=s,marker='o',capsize=3,label=exp)
        ax.set(xlabel='Epoch',ylabel='Percent',title=f'Rollout validation: {metric.replace("_"," ")}',ylim=(-5,105))
        ax.grid(alpha=.2); ax.legend(); fig.savefig(out/f'progression_{metric}.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45,46])
    p.add_argument('--experiments',nargs='+',choices=list(EXPERIMENTS),default=list(EXPERIMENTS))
    p.add_argument('--episodes',type=int,default=100,help='Scenarios per split; use a small value only for smoke tests')
    p.add_argument('--validation-seed',type=int,default=100)
    p.add_argument('--test-seed',type=int,default=2027)
    p.add_argument('--reuse-original',action='store_true',help='Reuse historical seed-42 runs after config/manifest checks; original dataset byte hashes were not recorded')
    args=p.parse_args()
    if args.episodes<1 or len(set(args.seeds))!=len(args.seeds) or args.validation_seed==args.test_seed or len(set(args.experiments))!=len(args.experiments):
        p.error('Use positive episode count, unique seeds/experiments, distinct rollout seeds')
    if not (ROOT/'train.py').is_file(): p.error('Place script in RoboDF repository root')
    import yaml
    import torch
    from src.data_factory.loaders.data_catalog import DataCatalog
    from src.policies.behavior_cloning import load_checkpoint
    from src.evaluation.evaluation import (EvaluationConfig, generate_evaluation_seeds, evaluate_episode, compute_evaluation_metrics)
    from src.preprocessing.preprocessing import load_dataset_manifest
    torch.set_num_threads(1)
    def yload(path): return yaml.safe_load(path.read_text())
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=ROOT/'results/multiseed'/stamp; out.mkdir(parents=True,exist_ok=False)
    shutil.copy2(Path(__file__),out/'run_multiseed.py')
    def git(*cmd):
        r=subprocess.run(['git',*cmd],cwd=ROOT,capture_output=True,text=True); return r.stdout.strip() if r.returncode==0 else None
    dump(out/'study.json',{'arguments':vars(args),'git_commit':git('rev-parse','HEAD'),'git_status':git('status','--short'),
        'python':sys.version,'torch':str(torch.__version__), 'selection':'maximize validation task success, then reach, then earliest epoch; name as final tie-break',
        'test_policy':'only validation-selected checkpoint per run; no tuning on test', 'timeout_sec':10,
        'note':'Single fixed human split and synthetic dataset per experiment; equal epochs, not equal optimizer updates. Historical runs reused only if requested.'})
    rows=[]; selected=[]; failures=[]; start=time.monotonic()
    try:
        catalog=DataCatalog(str(ROOT/'data/raw'))
        inputs={}; excluded=set(); common_episodes=None; common_env=None; common_inference=None; common_training=None; common_loss=None; common_checkpoint=None; common_model=None
        for exp in args.experiments:
            dataset,experiment,old=EXPERIMENTS[exp]
            ds=ROOT/'data/processed'/dataset; ed=ds/'experiments'/experiment
            cfg=yload(ed/'config.yaml'); manifest=load_dataset_manifest(ds)
            eps={split:sorted((e['session_id'],e['episode_id']) for e in items) for split,items in manifest['episodes'].items()}
            if common_episodes is None: common_episodes=eps
            elif eps!=common_episodes: raise ValueError(f'Human episode split differs: {exp}')
            source=[e for items in manifest['episodes'].values() for e in items]
            envs=[]
            for e in source:
                session=catalog.get_session(e['session_id']); registered=catalog.get_episode(e['session_id'],e['episode_id'])
                excluded.add(registered['seed'])
                envs.append(deepcopy({'environment':session['environment'],'collection':session['collection'],'operator':session.get('operator',{})}))
            # Match evaluate.py's original first-session environment; operator metadata is not a task variable.
            env=envs[0]; env['collection']['episode_timeout_sec']=10
            env_key={'environment':env['environment'],'collection':env['collection']}
            if common_env is None: common_env=env_key
            elif env_key!=common_env: raise ValueError(f'Evaluation environment differs: {exp}')
            if common_inference is None: common_inference=cfg['inference']
            elif cfg['inference']!=common_inference: raise ValueError(f'Inference settings differ: {exp}')
            training={k:v for k,v in cfg['training'].items() if k!='random_seed'}
            model={k:v for k,v in cfg['model'].items() if k!='input_dim'}
            for name, current, reference in [('training',training,common_training),('loss',cfg['loss'],common_loss),('checkpoint',cfg['checkpoint'],common_checkpoint),('model',model,common_model)]:
                if reference is not None and current!=reference: raise ValueError(f'{name} settings differ: {exp}')
            common_training=training; common_loss=cfg['loss']; common_checkpoint=cfg['checkpoint']; common_model=model
            if cfg['training']['epochs']!=100 or cfg['checkpoint']['save_every_epochs']!=25: raise ValueError(f'Unexpected epoch/checkpoint configuration: {exp}')
            files=[ds/'train.npz',ds/'validation.npz',ds/'manifest.yaml',ed/'config.yaml']
            hashes={str(f.relative_to(ROOT)):sha(f) for f in files}
            inputs[exp]=(ds,ed,cfg,manifest,env,hashes)
            dump(out/'inputs'/f'{exp}.json',{'hashes':hashes,'config':cfg,'manifest':manifest})
        validation=generate_evaluation_seeds(args.episodes,args.validation_seed,excluded)
        test=generate_evaluation_seeds(args.episodes,args.test_seed,excluded|set(validation))
        assert not set(validation)&set(test) and not (set(validation)|set(test))&excluded
        dump(out/'scenarios.json',{'rollout_validation':validation,'independent_test':test,'excluded_human_seeds':sorted(excluded)})
        for exp in args.experiments:
            dataset,experiment,old=EXPERIMENTS[exp]; ds,ed,cfg,manifest,env,hashes=inputs[exp]
            for seed in args.seeds:
                job=out/exp/f'seed_{seed}'; job.mkdir(parents=True)
                print(f'\n=== {exp} training seed {seed} ===',flush=True)
                try:
                    if any(sha(ROOT/f)!=h for f,h in hashes.items()): raise RuntimeError('Dataset/config changed during study')
                    expected=deepcopy(cfg); expected['training']['random_seed']=seed
                    if seed==42 and args.reuse_original:
                        run=ed/'runs'/old
                    else:
                        before=set((ed/'runs').glob('run_*'))
                        cmd=[sys.executable,'-u',str(ROOT/'train.py'),'--dataset',dataset,'--experiment',experiment,'--seed',str(seed)]
                        with (job/'training.log').open('w') as log:
                            subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
                        new=set((ed/'runs').glob('run_*'))-before
                        if len(new)!=1: raise RuntimeError(f'Expected exactly one new run: {new}')
                        run=new.pop()
                    meta=read(run/'metadata.json')
                    if meta['status']!='completed' or meta['random_seed']!=seed or yload(run/'config.yaml')!=expected or yload(run/'dataset_manifest.yaml')!=manifest:
                        raise RuntimeError(f'Run seed/config/manifest mismatch or incomplete: {run}')
                    for name in ['metadata.json','config.yaml','dataset_manifest.yaml','training_history.json']:
                        shutil.copy2(run/name,job/name)
                    history={int(h['epoch']):h for h in read(run/'training_history.json')}
                    def evaluate(name, split, scenarios):
                        model,ckpt=load_checkpoint(run/'checkpoints'/name,device='cpu')
                        epoch=int(ckpt['epoch']); inference=ckpt['inference_config']
                        if inference!=cfg['inference']: raise ValueError('Checkpoint inference mismatch')
                        ev=deepcopy(cfg['evaluation']); ev.update(timeout_sec=10,num_episodes=len(scenarios),random_seed=args.validation_seed if split=='rollout_validation' else args.test_seed)
                        summaries=[]; t=time.monotonic()
                        for i,scenario in enumerate(scenarios,1):
                            summary,_=evaluate_episode(model,EvaluationConfig(deepcopy(env)),manifest,inference,ev,scenario)
                            summaries.append(summary)
                            if i%25==0 or i==len(scenarios): print(f'  {split} {name}: {i}/{len(scenarios)}',flush=True)
                        metrics=compute_evaluation_metrics(summaries)
                        n=metrics['total_episodes']; reach=metrics['episodes_reaching_target']; success=metrics['successful']
                        if not 0<=success<=reach<=n or n!=len(scenarios): raise ValueError('Invalid episode counts')
                        row={'experiment':exp,'dataset':dataset,'training_seed':seed,'run':run.name,'split':split,'checkpoint':name,'epoch':epoch,
                             **metrics,'reach_rate':reach/n,'success_given_reach':success/reach if reach else None,
                             'unsuccessful_click_attempts':metrics['total_click_attempts']-success,'validation_loss':history[epoch]['validation']['loss'],
                             'elapsed_sec':time.monotonic()-t}
                        dump(job/split/f'{name}.json',{'row':row,'scenario_seeds':scenarios,'inference':inference,'evaluation':ev,
                             'checkpoint_sha256':sha(run/'checkpoints'/name),'episodes':summaries})
                        return row
                    candidates=[]; by_hash={}
                    names=['best.pt']+[f'epoch_{e:04d}.pt' for e in [25,50,75,100]]+['final.pt']
                    for name in names:
                        # Do not assume matching epochs guarantee matching weights. Reuse only byte-identical checkpoint files.
                        fingerprint=sha(run/'checkpoints'/name)
                        if fingerprint in by_hash:
                            original=by_hash[fingerprint]; row={**original,'checkpoint':name,'alias_of':original['checkpoint']}
                        else:
                            row=evaluate(name,'rollout_validation',validation); by_hash[fingerprint]=row
                        candidates.append(row); rows.append(row)
                    winner=min(candidates,key=lambda r:(-r['success_rate'],-r['reach_rate'],r['epoch'],r['checkpoint']))
                    selected.append(winner)
                    testrow=evaluate(winner['checkpoint'],'independent_test',test); rows.append(testrow); selected.append(testrow)
                    dump(job/'selection.json',{'validation':winner,'test':testrow})
                    print(f"Selected {winner['checkpoint']}: validation {winner['success_rate']:.0%}, test {testrow['success_rate']:.0%}",flush=True)
                except Exception:
                    msg=traceback.format_exc(); (job/'error.txt').write_text(msg); failures.append({'experiment':exp,'seed':seed,'error':msg}); print(msg,file=sys.stderr,flush=True)
                finally:
                    csvout(out/'all_checkpoint_metrics.csv',rows); csvout(out/'selected_checkpoints.csv',selected); dump(out/'failures.json',failures)
    except BaseException:
        failures.append({'fatal':traceback.format_exc()}); raise
    finally:
        try: summarize(out,rows,selected)
        except Exception: failures.append({'summary_error':traceback.format_exc()})
        dump(out/'failures.json',failures)
        dump(out/'completion.json',{'expected_runs':len(args.experiments)*len(args.seeds),'completed_test_runs':sum(r['split']=='independent_test' for r in selected),'elapsed_sec':time.monotonic()-start,'failures':len(failures)})
        archive=shutil.make_archive(str(out),'zip',root_dir=out)
        print(f'\nShare this archive: {archive}',flush=True)
    if failures: sys.exit(1)


if __name__=='__main__':
    main()
