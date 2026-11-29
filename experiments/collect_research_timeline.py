#!/usr/bin/env python3
"""Read-only RoboDF milestone evidence collector; standard library only."""
import argparse
import csv
import io
import json
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ORIGINAL = {'dataset_001':'run_31cb5d496ea5', 'dataset_002':'run_103ad6b314e0', 'dataset_003':'run_4d9b6869dc77', 'dataset_004':'run_53ead373bce6'}

def git(root, *args):
    return subprocess.run(['git','-C',str(root),*args], check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', default='.')
    p.add_argument('--output', default=None)
    a = p.parse_args()
    root = Path(git(Path(a.repo).resolve(), 'rev-parse','--show-toplevel').strip())
    now = datetime.now(timezone.utc)
    out = Path(a.output).resolve() if a.output else root/'results'/'research_timeline'/f'{now:%Y%m%dT%H%M%SZ}.zip'
    if out.exists(): raise FileExistsError(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    events, warnings, counts = [], [], {}
    def event(kind, label, ts, source, detail=''):
        if ts is None: return
        try:
            t = datetime.fromisoformat(str(ts).replace('Z','+00:00'))
            if t.tzinfo is None: raise ValueError('timestamp lacks timezone')
            ts = t.astimezone(timezone.utc).isoformat()
        except ValueError as e:
            warnings.append(f'{source}: {e}'); return
        events.append(dict(timestamp_utc=ts,kind=kind,label=label,source=source,detail=detail))
    def yaml_scalar(path, key):
        # Only top-level scalar fields; preserve original YAML as evidence.
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.startswith(key+':'):
                return line.split(':',1)[1].strip().strip("\"'") or None
        return None
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        def write(name, value): z.writestr(name,value)
        def copy(path):
            if path.is_file():
                z.write(path,'evidence/'+path.relative_to(root).as_posix()); counts[path.name]=counts.get(path.name,0)+1
        fmt='%H%x09%aI%x09%cI%x09%s'
        log=git(root,'log','--reverse','--format='+fmt,'HEAD')
        write('git/commits.tsv','hash\tauthor_date\tcommitter_date\tsubject\n'+log)
        write('git/changes.txt',git(root,'log','--reverse','--format='+fmt,'--numstat','HEAD'))
        write('git/status.txt',git(root,'status','--short'))
        write('git/head.txt',git(root,'rev-parse','HEAD'))
        for line in log.splitlines():
            h,author,committer,subject=line.split('\t',3)
            event('git_commit',subject,committer,h,'author_date='+author)
        for session in sorted(root.glob('data/raw/session_*/session.yaml')):
            copy(session)
            for key in ('created_at','started_at','ended_at','completed_at'):
                event('collection_'+key,session.parent.name,yaml_scalar(session,key),str(session.relative_to(root)))
        for ds, original in ORIGINAL.items():
            base=root/'data'/'processed'/ds
            manifest=base/'manifest.yaml'
            if not manifest.exists(): warnings.append(f'Missing {manifest.relative_to(root)}')
            else:
                copy(manifest); event('dataset_created',ds,yaml_scalar(manifest,'created_at'),str(manifest.relative_to(root)))
            copy(base/'statistics.json')
            found=False
            for meta in sorted(base.glob('experiments/*/runs/*/metadata.json')):
                run=meta.parent; copy(meta)
                try: m=json.loads(meta.read_text())
                except (ValueError,OSError) as e: warnings.append(f'{meta}: {e}'); continue
                is_original=run.name==original; found |= is_original
                label=f'{ds}/{run.name}'
                detail=f"seed={m.get('random_seed')}; status={m.get('status')}; original={is_original}; training_duration_sec={m.get('training_duration_sec')}"
                for k in ('started_at','ended_at'): event('training_'+k,label,m.get(k),str(meta.relative_to(root)),detail)
                copy(run/'config.yaml'); copy(run/'dataset_manifest.yaml')
                for ev in sorted(run.glob('evaluations/*/manifest.yaml')):
                    copy(ev); copy(ev.parent/'metrics.json')
                    event('evaluation_created',label+'/'+ev.parent.name,yaml_scalar(ev,'created_at'),str(ev.relative_to(root)), 'original_run='+str(is_original)+'; checkpoint='+str(yaml_scalar(ev,'checkpoint')))
            if not found: warnings.append(f'Original run not found: {ds}/{original}')
        # Existing batch summaries only; never copy weights, raw frames or trajectories.
        for folder in ('multiseed','rollout_click_analysis'):
            base=root/'results'/folder
            for name in ('study.json','completion.json','summary.json','selected_summary.csv','selected_checkpoints.csv','report.json'):
                for f in sorted(base.glob('*/'+name)): copy(f)
            for archive in sorted(base.glob('*.zip')):
                try:
                    with zipfile.ZipFile(archive) as src:
                        for member in src.namelist():
                            if '/' not in member.strip('/') and Path(member).name in ('study.json','completion.json','summary.json','selected_summary.csv','selected_checkpoints.csv','report.json'):
                                write(f'batch_summaries/{folder}/{archive.stem}/{Path(member).name}',src.read(member))
                except (OSError,zipfile.BadZipFile) as e: warnings.append(f'{archive.name}: {e}')
        events.sort(key=lambda x:x['timestamp_utc'])
        buf=io.StringIO(); w=csv.DictWriter(buf,fieldnames=['timestamp_utc','kind','label','source','detail']); w.writeheader(); w.writerows(events)
        write('timeline.csv',buf.getvalue())
        write('collection_summary.json',json.dumps({'collected_at':now.isoformat(),'original_runs':ORIGINAL,'event_count':len(events),'file_counts':counts,'warnings':warnings,'limitations':['Git timestamps are milestone timestamps, not working hours.','Evaluation creation time is not evaluation completion time.','Dataset manifest creation may reflect rebuilds; original run manifests are retained.','No measured no-infrastructure control.']},indent=2))
    print(f'Collected {len(events)} timestamped events; {len(warnings)} warnings.')
    print(f'Share this ZIP: {out}')

if __name__=='__main__': main()
