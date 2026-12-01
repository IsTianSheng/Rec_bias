"""Rebuild the four v16 result figures from audited numeric inputs."""
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'axes.spines.top':False,'axes.spines.right':False})
blue='#176882'; orange='#a55327'; gray='#71838b'; purple='#69538b'
def rows(name):
    out=[]
    for line in (ROOT/'source/manuscript_research/figure_inputs'/f'{name}.tex').read_text().splitlines():
        if line.startswith(('ML-1M /','Beauty /','ML-25M /','Steam /')):
            fields=[s.strip().replace(r'\%','') for s in line.rsplit(r'\\',1)[0].split('&')]
            out.append(fields)
    assert len(out)==8,(name,len(out))
    return out
labels=['ML-1M','Beauty','ML-25M','Steam']
models=['Qwen','Llama']

def finish(fig,name):
    output=ROOT/'results/redrawn_figures'
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/name,bbox_inches='tight',pad_inches=.045)
    plt.close(fig)

policy=rows('policy')
fig,ax=plt.subplots(1,2,figsize=(7.0,2.55),sharey=True)
fig.subplots_adjust(left=.11,right=.99,top=.84,bottom=.18,wspace=.10)
for j,model in enumerate(models):
    data=[r for r in policy if r[0].endswith(model)]
    y=list(range(4))[::-1]
    for k,(col,name,color,marker) in enumerate([(3,'Iterative projection',gray,'o'),(4,'Penalty',orange,'s'),(5,'One-shot',purple,'^'),(2,'Joint feedback',blue,'D')]):
        ax[j].scatter([float(r[col]) for r in data],[v+(k-1.5)*.15 for v in y],s=21,marker=marker,color=color,zorder=3,label=name)
    ax[j].set_title(model,fontsize=9.5)
    ax[j].set_yticks(y,labels)
    ax[j].set_xlim(-1,15 if j==0 else 62)
    ax[j].grid(axis='x',color='#e5ebed',lw=.6)
    ax[j].set_xlabel('Joint success (%)')
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,fontsize=7.4)
finish(fig,'policy_success.pdf')

relevance=rows('control_relevance')
fig,ax=plt.subplots(1,2,figsize=(7.0,2.45),sharey=True)
fig.subplots_adjust(left=.11,right=.99,top=.80,bottom=.20,wspace=.11)
for j,model in enumerate(models):
    data=[r for r in relevance if r[0].endswith(model)]
    y=list(range(4))[::-1]
    for k,(col,name,color,marker) in enumerate([(2,'Joint feedback',blue,'D'),(3,'Iterative projection',gray,'o')]):
        ax[j].scatter([float(r[col]) for r in data],[v+(.08 if k==0 else -.08) for v in y],s=26,marker=marker,color=color,zorder=3,label=name)
    ax[j].axvline(0,color='#586a72',lw=.8)
    ax[j].set_title(model,fontsize=9.5)
    ax[j].set_yticks(y,labels)
    ax[j].set_xlim(-.031,.004)
    ax[j].grid(axis='x',color='#e5ebed',lw=.6)
    ax[j].set_xlabel('NDCG@10 change from baseline')
fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=2,frameon=False)
finish(fig,'relevance_change.pdf')

answers=rows('answers')
fig,ax=plt.subplots(1,2,figsize=(7.0,2.45),sharey=True)
fig.subplots_adjust(left=.11,right=.99,top=.80,bottom=.20,wspace=.10)
for j,model in enumerate(models):
    data=[r for r in answers if r[0].endswith(model)]
    y=list(range(4))[::-1]
    for v,r in zip(y,data):
        score,answer=map(float,r[1:3]);ax[j].plot([answer,score],[v,v],color='#c7d2d5',lw=1.1)
        ax[j].scatter(score,v,marker='D',color=blue,s=25,zorder=3)
        ax[j].scatter(answer,v,marker='o',color=orange,s=25,zorder=3)
    ax[j].set_title(model,fontsize=9.5)
    ax[j].set_yticks(y,labels)
    ax[j].set_xlim(-3,86)
    ax[j].set_xlabel('Joint success (%)')
    ax[j].grid(axis='x',color='#e5ebed',lw=.6)
fig.legend([Line2D([],[],marker='D',ls='none',color=blue),Line2D([],[],marker='o',ls='none',color=orange)],['Candidate scores','Completed answers'],loc='upper center',ncol=2,frameon=False)
finish(fig,'score_answer_gap.pdf')

# Direction-dose values come from the same S4 rows audited by verify_supplement.py.
rows4=[]
for line in (ROOT/'source/manuscript_research/figure_inputs/supplement_diagnostics.tex').read_text().splitlines():
    fields=line.split(' & ')
    if len(fields)==8 and fields[1]=='Llama-3.1-8B-Instruct' and fields[4]=='Half aligned':
        est,lo,hi=map(float,re.findall(r'-?\d+\.\d+',fields[5]))
        rows4.append((fields[0],fields[2],est,lo,hi))
assert len(rows4)==12
fig,ax=plt.subplots(figsize=(3.42,2.74))
fig.subplots_adjust(left=.23,right=.97,bottom=.23,top=.84)
markers=['o','s','^'];colors=[gray,orange,blue];doses=['0.005','0.02','0.05'];datasets=['ML-1M','Beauty','ML-25M','Steam']
ax.axvline(0,color='#69767d',lw=.8,ls=':')
for dataset,dose,est,lo,hi in rows4:
    j=doses.index(dose);y=3-datasets.index(dataset)+(.22-j*.22)
    ax.errorbar(est,y,xerr=[[est-lo],[hi-est]],fmt=markers[j],ms=3.4,color=colors[j],lw=1.05,capsize=1.8)
ax.set(yticks=range(4),yticklabels=datasets[::-1],ylim=(-.45,3.45),xlabel='Difference in joint success (percentage points)')
ax.tick_params(length=2,labelsize=7.8);ax.tick_params(axis='y',length=0)
for spine in ['top','right','left']:ax.spines[spine].set_visible(False)
for y in [.5,1.5,2.5]:ax.axhline(y,color='#e0e6e8',lw=.6,zorder=0)
ax.legend([Line2D([],[],marker=m,ls='none',ms=4,color=c) for m,c in zip(markers,colors)],doses,ncol=3,frameon=False,title='Relative edit dose',fontsize=7.4,loc='lower center',bbox_to_anchor=(.48,1.00),handlelength=.8,columnspacing=.95)
finish(fig,'direction_dose.pdf')
print('Wrote four result figures to results/redrawn_figures/')
