"""Characterize the human episodes in an immutable dataset manifest."""
import argparse
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import yaml
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.data_factory.loaders.data_catalog import DataCatalog
from src.data_factory.loaders.episode_loader import EpisodeLoader
from src.data_factory.analytics.analytics import (
    compute_spatial_coverage, get_episode_summary, get_episode_trajectory,
)

ROOT = Path(__file__).resolve().parents[1]


def distribution(values, edges):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    counts, _ = np.histogram(values, bins=edges)
    return dict(edges=list(map(float, edges)), counts=counts.tolist(),
                missing_bins=np.flatnonzero(counts == 0).tolist(),
                outside_bins=int(len(values)-counts.sum()),
                count=int(len(values)),
                min=float(values.min()) if len(values) else None,
                max=float(values.max()) if len(values) else None,
                mean=float(values.mean()) if len(values) else None)


def grid_report(grid):
    grid = np.asarray(grid, dtype=int)
    return dict(grid=grid.tolist(), occupied_bins=int(np.count_nonzero(grid)),
                total_bins=int(grid.size), coverage_ratio=float(np.count_nonzero(grid)/grid.size),
                empty_cells=np.argwhere(grid == 0).tolist())


def trajectory_grid(x, y, xedges, yedges):
    grid, _, _ = np.histogram2d(y, x, bins=[yedges, xedges])
    return grid.astype(int)


def summarize(records, width, height):
    episodes = [r['summary'] for r in records]
    coverage = compute_spatial_coverage(episodes, width, height)
    xe, ye = np.linspace(0, width, 9), np.linspace(0, height, 7)
    # Signed target minus cursor; use symmetric bins across splits.
    rx, ry = np.linspace(-width, width, 17), np.linspace(-height, height, 13)
    absolute = np.zeros((6, 8), dtype=int)
    relative = np.zeros((12, 16), dtype=int)
    absolute_episodes = absolute.copy()
    relative_episodes = relative.copy()
    radial = []
    for record in records:
        t = record['trajectory']
        x, y = np.asarray(t['cursor_x']), np.asarray(t['cursor_y'])
        tx, ty = t['target_position']
        dx, dy = tx-x, ty-y
        a = trajectory_grid(x, y, xe, ye)
        b = trajectory_grid(dx, dy, rx, ry)
        absolute += a
        relative += b
        absolute_episodes += a > 0
        relative_episodes += b > 0
        radial.extend((np.hypot(dx, dy)/t['target_radius']).tolist())
    return dict(episodes=len(records), successful=sum(e['status']=='success' for e in episodes),
                failed=sum(e['status']=='failed' for e in episodes),
                aborted=sum(e['status']=='aborted' for e in episodes),
                initial_cursor=grid_report(coverage['cursor_coverage']['grid']),
                target=grid_report(coverage['target_coverage']['grid']),
                radius=distribution(coverage['target_radii_px'], [10,15,20,25,30,35,40]),
                distance=distribution(coverage['initial_distances_px'], np.linspace(0,np.hypot(width,height),9)),
                direction=distribution([v for v in coverage['initial_directions_deg'] if v is not None], np.linspace(0,360,9)),
                undefined_direction=sum(v is None for v in coverage['initial_directions_deg']),
                trajectory_absolute=grid_report(absolute), trajectory_relative=grid_report(relative),
                absolute_episode_visits=grid_report(absolute_episodes), relative_episode_visits=grid_report(relative_episodes),
                normalized_distance=distribution(radial,[0,.5,1,1.5,2,3,5,10,20, max(21, np.hypot(width,height)/10+1)]),
                trajectory_state_samples=int(absolute.sum()))


def plot_grids(groups, out, width, height):
    keys = ['initial_cursor','target','absolute_episode_visits','relative_episode_visits']
    titles = ['Initial cursor','Target center','Trajectory: workspace','Trajectory: relative state']
    fig, axes = plt.subplots(3,4,figsize=(16,10),constrained_layout=True)
    for col,(key,title) in enumerate(zip(keys,titles)):
        vmax = max(1, max(np.max(g[key]['grid']) for g in groups.values()))
        for row,(name,g) in enumerate(groups.items()):
            ax=axes[row,col]
            extent = [-width,width,height,-height] if key.startswith('relative') else [0,width,height,0]
            im=ax.imshow(g[key]['grid'],extent=extent,origin='upper',vmin=0,vmax=vmax,cmap='viridis',interpolation='nearest')
            ax.set_title(f"{name}: {title}\n{g[key]['coverage_ratio']:.1%} occupied")
            ax.set_xlabel('dx (px)' if key.startswith('relative') else 'x (px)')
            ax.set_ylabel('dy (px)' if key.startswith('relative') else 'y (px)')
            fig.colorbar(im,ax=ax,shrink=.7,label='Episodes per cell')
    fig.savefig(out/'spatial_coverage.png',dpi=160)
    plt.close(fig)


def plot_distributions(groups,out):
    keys=['radius','distance','direction','normalized_distance']
    labels=['Target radius (px)','Initial distance (px)','Initial direction (degrees)','Trajectory distance / target radius']
    fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    for ax,key,label in zip(axes.flat,keys,labels):
        for name,g in groups.items():
            d=g[key]; counts=np.asarray(d['counts']); denom=max(1,counts.sum())
            ax.stairs(counts/denom*100,d['edges'],label=f'{name} (n={d["count"]})',linewidth=2)
        ax.set_xlabel(label); ax.set_ylabel('Share of in-range samples (%)'); ax.legend(fontsize=8); ax.grid(alpha=.2)
        if key=='normalized_distance': ax.set_xscale('symlog',linthresh=1)
    fig.savefig(out/'task_distributions.png',dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',default='dataset_001')
    args=parser.parse_args()
    manifest_path=ROOT/'data'/'processed'/args.dataset/'manifest.yaml'
    manifest=yaml.safe_load(manifest_path.read_text())
    catalog=DataCatalog(str(ROOT/'data'/'raw'))
    partitions={}; seen=set(); workspace=None
    for split in ('train','validation'):
        partitions[split]=[]
        for item in manifest['episodes'][split]:
            sid,eid=item['session_id'],item['episode_id']
            if (sid,eid) in seen: raise ValueError(f'Duplicate episode: {sid}/{eid}')
            seen.add((sid,eid))
            session=catalog.get_session(sid)
            if session['execution']['config_hash'] != manifest['source']['config_hash']:
                raise ValueError(f'Configuration mismatch: {sid}')
            dims=(session['environment']['width'],session['environment']['height'])
            if workspace is not None and dims!=workspace: raise ValueError('Inconsistent workspace')
            workspace=dims
            loader=EpisodeLoader(catalog,sid,eid)
            summary=get_episode_summary(loader)
            if summary['status']!=item['status']: raise ValueError(f'Outcome mismatch: {eid}')
            partitions[split].append(dict(summary=summary,trajectory=get_episode_trajectory(loader)))
    if workspace is None: raise ValueError('No human episodes in manifest')
    width,height=workspace
    records=partitions['train']+partitions['validation']
    groups={name:summarize(rs,width,height) for name,rs in [('all',records),*partitions.items()]}
    # Validation cells with no training demonstrations or visits.
    gaps={}
    for key in ('initial_cursor','target','absolute_episode_visits','relative_episode_visits'):
        tr=np.asarray(groups['train'][key]['grid']); va=np.asarray(groups['validation'][key]['grid'])
        mask=(tr==0)&(va>0)
        gaps[key]=dict(validation_only_cells=np.argwhere(mask).tolist(),count=int(mask.sum()),
                       validation_cell_fraction=float(mask.sum()/max(1,np.count_nonzero(va))))
    report=dict(dataset=args.dataset,manifest=str(manifest_path.relative_to(ROOT)),source=manifest['source'],
                workspace=dict(width=width,height=height),
                episode_membership=manifest['episodes'],groups=groups,validation_coverage_gaps=gaps,
                notes=['Grid cells are [row,column], with screen y increasing downwards.',
                       'Trajectory sample counts are dwell-time weighted; episode visits count each cell once per episode.',
                       'Relative grid uses signed target minus cursor, not target-radius-normalized coordinates.',
                       'Occupancy is descriptive, not a measure of sufficient learning coverage.'])
    out=ROOT/'results'/'dataset_coverage'/args.dataset/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.mkdir(parents=True,exist_ok=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    plot_grids(groups,out,width,height); plot_distributions(groups,out)
    for name,g in groups.items():
        print(f'\n{name.upper()}: {g["episodes"]} episodes, {g["trajectory_state_samples"]} recorded states')
        for key in ('initial_cursor','target','trajectory_absolute','trajectory_relative'):
            d=g[key]; print(f'  {key}: {d["occupied_bins"]}/{d["total_bins"]} ({d["coverage_ratio"]:.2%})')
        for key in ('radius','distance','direction','normalized_distance'):
            d=g[key]; print(f'  {key}: counts={d["counts"]}, empty bins={d["missing_bins"]}')
    print('\nValidation-only cells:', {k:v['count'] for k,v in gaps.items()})
    print(f'\nSaved to {out}')


if __name__=='__main__':
    main()
