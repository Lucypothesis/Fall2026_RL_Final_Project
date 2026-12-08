"""Static scientific figures from frozen records, not synthesized curves."""
import csv
from collections import defaultdict
from pathlib import Path
import statistics

from .data import ROOT,read_json,verify_integrity
from .experiment import new_output


def plot_results(output,root=ROOT):
    verify_integrity(root)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    root,out = Path(root),new_output(output)
    with (root/'artifacts/learning_curve.csv').open(encoding='utf-8-sig',newline='') as stream:
        curves = list(csv.DictReader(stream))
    fig,axes = plt.subplots(2,3,figsize=(17,7),sharex=True,sharey=True)
    for row,(prefix,label) in enumerate([('q','Q-learning'),('sarsa','SARSA')]):
        for col,horizon in enumerate([2,3,4]):
            ax = axes[row,col]
            for mode,color,style in [('count_goal','#777777','--'),('delta','#C00000','-')]:
                grouped = defaultdict(list)
                for record in curves:
                    if int(record['horizon'])==horizon and record['policy']==prefix+'_'+mode:
                        grouped[int(record['episode'])].append(100*float(record['train_greedy_proxy_success']))
                episodes = sorted(grouped)
                means = [statistics.mean(grouped[e]) for e in episodes]
                sd = [statistics.stdev(grouped[e]) for e in episodes]
                ax.plot(episodes,means,c=color,ls=style,lw=2)
                ax.fill_between(episodes,[m-s for m,s in zip(means,sd)],
                    [m+s for m,s in zip(means,sd)],color=color,alpha=.13)
            ax.set_title(f'{label} / maximum {horizon} edits')
            ax.set_ylim(0,105)
            ax.set_xlim(0,10000)
            ax.set_xticks([0,5000,10000])
            ax.grid(axis='y',alpha=.2)
            if col==0:
                ax.set_ylabel('Train automatic-count success (%)')
            if row==1:
                ax.set_xlabel('Training episodes')
    fig.legend([Line2D([0],[0],color='#777777',ls='--'),Line2D([0],[0],color='#C00000'),
                Line2D([0],[0],color='black'),Patch(color='gray',alpha=.2)],
        ['Current and goal separately','Count difference only','Line: mean of 5 training seeds',
         'Band: mean +/- 1 sample SD'],loc='upper center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,0,1,.87))
    fig.savefig(out/'learning_curves.png',dpi=170)
    plt.close(fig)
    metrics = {(r['horizon'],r['policy']):r for r in read_json(root/'artifacts/reference_summary.json')['by_horizon_policy']}
    fig,ax = plt.subplots(figsize=(11,6))
    for name,label in [('rule','Rule'),('q_delta','Q-learning / difference'),('sarsa_delta','SARSA / difference'),
                       ('q_count_goal','Q-learning / current, goal'),('sarsa_count_goal','SARSA / current, goal'),('random','Random')]:
        ax.plot([2,3,4],[100*metrics[h,name]['human_joint_rate'] for h in (2,3,4)],marker='o',label=label)
    ax.set(xticks=[2,3,4],ylim=(0,105),xlabel='Maximum edits',ylabel='Test Human-evaluated success (%)')
    ax.legend(frameon=False,loc='center left',bbox_to_anchor=(1,.5))
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/'horizon_success.png',dpi=170)
    plt.close(fig)
    fig,ax = plt.subplots(figsize=(8,5))
    for offset,mode,label,color in [(-.18,'count_goal','Current and goal separately','#AAAAAA'),
                                     (.18,'delta','Difference only','#C00000')]:
        values = [100*metrics[4,p+'_'+mode]['human_joint_rate'] for p in ['q','sarsa']]
        bars = ax.bar([offset,1+offset],values,width=.33,label=label,color=color)
        ax.bar_label(bars,fmt='%.2f%%',padding=4)
    ax.set(xticks=[0,1],xticklabels=['Q-learning','SARSA'],ylim=(0,110),
           ylabel='Test Human-evaluated success (%)',title='Maximum 4 edits')
    ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.08),ncol=2)
    fig.tight_layout()
    fig.savefig(out/'state_representation.png',dpi=170)
    plt.close(fig)
    return dict(output=str(out),figures=3,source='Frozen measured results; no new training or image calls')
