"""Reproduce paired cyclic label/order tables from crossed_endpoints.csv."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'results'
OUT = ROOT/'results/recomputed'
OUT.mkdir(exist_ok=True)
frame = pd.read_csv(HERE/'crossed_endpoints.csv')
assert len(frame) == 1024 and frame.groupby(['model','arm']).size().eq(128).all()
arms = ['original','labels','order','both']
names = ['Original','Labels','Order','Labels + order']
metrics = []
contrasts = []
changes = []
for model, cell in frame.groupby('model',sort=False):
    cell = cell[cell.defined]
    matrices = {}
    for policy in ('joint','projection'):
        matrices[policy] = cell.pivot(index='user', columns='arm', values=policy+'_success').loc[:,arms].to_numpy(dtype=float)
    joint, projected = matrices['joint'], matrices['projection']
    assert joint.shape == projected.shape == (127,4)
    gains = joint-projected
    values = np.column_stack([gains,gains[:,1]-gains[:,0],gains[:,2]-gains[:,0],gains[:,3]-gains[:,2]-gains[:,1]+gains[:,0]])
    rng = np.random.default_rng(20261118)
    draws = np.concatenate([values[rng.integers(0,len(values),(500,len(values)))].mean(axis=1) for _ in range(100)])
    corrected = np.quantile(draws,[.025/14,1-.025/14],axis=0)*100
    pointwise = np.quantile(draws,[.025,.975],axis=0)*100
    point = values.mean(axis=0)*100
    label = 'Qwen' if model.startswith('Qwen') else 'Llama'
    for i,name in enumerate(names):
        metrics.append(dict(model=label,arm=name,users=127,joint_count=int(joint[:,i].sum()),projection_count=int(projected[:,i].sum()),joint_rate=joint[:,i].mean()*100,projection_rate=projected[:,i].mean()*100,gain=point[i],lo=corrected[0,i],hi=corrected[1,i],pointwise_lo=pointwise[0,i],pointwise_hi=pointwise[1,i]))
    for i,name in enumerate(('Labels minus original','Order minus original','Interaction'),start=4):
        contrasts.append(dict(model=label,contrast=name,effect=point[i],lo=corrected[0,i],hi=corrected[1,i]))
    for arm in arms[1:]:
        c = cell[cell.arm==arm]
        changes.append(dict(model=label,arm=arm,items=int(c.initial_item_changed.sum()),groups=int(c.initial_group_changed.sum()),users=len(c)))
summary = dict(bootstrap_draws=50000,seed=20261118,paired_user_contrasts=14,metrics=metrics,contrasts=contrasts,baseline_changes=changes)
(OUT/'crossed_analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
pd.DataFrame(metrics).to_csv(OUT/'crossed_rates.csv',index=False)
pd.DataFrame(contrasts).to_csv(OUT/'crossed_contrasts.csv',index=False)
def row(items):
    return ' & '.join(map(str,items))+r' \\'
tex=[r'\begin{table}[pos=htbp]\centering\tablebody\setlength{\tabcolsep}{1.45pt}',r'\caption{Primary success under crossed cyclic changes in labels and display order on MovieLens-25M. Each rate uses the same 127 users with both candidate groups from 128 selected users. Rates are percentages. The paired gain is joint feedback minus iterative projection in percentage points. Intervals use 50,000 user-bootstrap draws and Bonferroni correction for 14 follow-up contrasts across both models.}\label{tab:crossed}',r'\begin{tabular*}{\linewidth}{@{}l@{\extracolsep{\fill}}lrrl@{}}\toprule',row(['Model','Condition','Joint','Proj.','Gain [interval]']),r'\midrule']
for r in metrics:
    tex.append(row([r['model'],r['arm'],f"{r['joint_rate']:.2f}",f"{r['projection_rate']:.2f}",f"{r['gain']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]"]))
tex.append(r'\bottomrule\end{tabular*}\end{table}')
(OUT/'crossed.tex').write_text('\n'.join(tex)+'\n')
tex=[r'\begin{longtable}{llrl}',r'\caption{Change in the paired controller advantage under label and order transformations. Effects and intervals are percentage points. The interaction is the gain with both transformations minus the two individual-transformation gains plus the original gain. Intervals share the 14-contrast correction in the main crossed comparison.}\label{tab:crossedcontrasts}\\',r'\toprule',row(['Model','Contrast','Effect','Corrected interval']),r'\midrule\endfirsthead',row(['Model','Contrast','Effect','Corrected interval']),r'\midrule\endhead']
for r in contrasts:
    tex.append(row([r['model'],r['contrast'],f"{r['effect']:.2f}",f"[{r['lo']:.2f}, {r['hi']:.2f}]"]))
tex.append(r'\bottomrule\end{longtable}')
(OUT/'crossed_contrasts.tex').write_text('\n'.join(tex)+'\n')
print(pd.DataFrame(metrics).round(2).to_string(index=False));print(pd.DataFrame(changes).to_string(index=False))
