"""Render the eight final research figures from saved result tables."""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[1] / 'outputs/healthcare_pit_gics/final_alignment_v1'
CONFIGS = ['market_rolling','market_expanding','sector_rolling','sector_expanding']
MODELS = ['A','B','B*','B v2','C','C*','C v2','D']
MAIN = ['A','B','C','D']
PALETTE = ['#536171','#1f7898','#4798b2','#7bafbf','#ad552b','#c57343','#d79662','#625097']
COLOR = dict(zip(MODELS,PALETTE))
YEARS = [2022,2023,2024,2025,2026]
LAB = ['2022','2023','2024','2025','2026*']

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':'#293746',
                     'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b4bdc6',
                     'axes.titleweight':'bold','axes.titlecolor':'#182c40','axes.grid':True,
                     'axes.axisbelow':True,'grid.color':'#e1e7ec','grid.linewidth':.7,
                     'xtick.color':'#293746','ytick.color':'#293746','svg.fonttype':'none',
                     'figure.facecolor':'white'})


def load(name):
    return pd.read_csv(OUT/f'{name}.csv',float_precision='round_trip')


def header(fig, title, subtitle):
    fig.text(.055,.963,title,va='top',fontsize=21,fontweight='bold',color='#14283c')
    fig.text(.055,.913,subtitle,va='top',fontsize=10,color='#4d6074')


def save(fig, name):
    destination = OUT/'figures'
    destination.mkdir(exist_ok=True)
    fig.savefig(destination/f'{name}.svg',metadata={'Date':None,'Creator':'Healthcare linguistic alpha research'})
    plt.close(fig)


def panels(title, subtitle, grid=(2,2), size=(12,8), sharex=False, sharey=False):
    fig,axes = plt.subplots(*grid,figsize=size,sharex=sharex,sharey=sharey,squeeze=False)
    fig.subplots_adjust(left=.085,right=.965,bottom=.13,top=.835,wspace=.30,hspace=.47)
    header(fig,title,subtitle)
    return fig,axes.ravel()


def legend(fig, labels=MAIN):
    lines = [plt.Line2D([0],[0],color=COLOR[model],marker='o',lw=2,label=model) for model in labels]
    fig.legend(handles=lines,loc='lower center',bbox_to_anchor=(.5,.022),ncol=len(labels),frameon=False)


def note(ax,frame):
    fit = frame.iloc[0]
    ax.set_title(f'{fit.benchmark} · {fit.window}',loc='left',fontsize=11,pad=10)


def four(rows):
    return (rows.loc[rows.configuration.eq(key)] for key in CONFIGS)


def comparison(summary):
    fig,axes = panels('Eight models across four evaluation settings',
                      'Mean annual Spearman Rank IC, equal-weighted across 2022–2025. All panels use the same axis.',sharex=True)
    low,high = summary.mean_annual_ic.agg(['min','max'])
    y = np.arange(8)
    for ax,g in zip(axes,four(summary)):
        value = g.set_index('model_label').loc[MODELS,'mean_annual_ic']
        ax.axvline(0,color='#8c9bab',lw=1)
        ax.barh(y,value,color=PALETTE,height=.56)
        ax.set_yticks(y,MODELS)
        ax.invert_yaxis()
        ax.set_xlim(min(low*1.15,-.02),max(high*1.15,.02))
        ax.grid(axis='y',visible=False)
        note(ax,g)
    save(fig,'mean_rank_ic')


def annual_series(frame, value, title, subtitle, filename):
    fig,axes = panels(title,subtitle,sharey=True)
    for ax,g in zip(axes,four(frame)):
        note(ax,g)
        ax.axhline(0,color='#8c9bab',lw=.9)
        ax.axvspan(2025.55,2026.25,color='#eef2f5',zorder=0)
        for model in MAIN:
            y = g.loc[g.model_label.eq(model)].set_index('test_year')[value].reindex(YEARS)
            ax.plot(YEARS[:4],y.iloc[:4],color=COLOR[model],lw=2,marker='o',ms=4)
            ax.plot(YEARS[3:],y.iloc[3:],color=COLOR[model],lw=1.4,ls='--',marker='o',ms=4,mfc='white')
        ax.set_xticks(YEARS,LAB)
        ax.set_xlim(2021.8,2026.25)
    legend(fig)
    save(fig,filename)


def increments(intervals):
    data = intervals.loc[intervals.period.eq('2022–2025 mean') & intervals.method.eq('issuer_cluster')]
    fig,axes = panels('Incremental Rank IC versus Model A',
                      '2022–2025 equal-year mean with paired issuer-clustered 95% confidence intervals.',sharex=True)
    y = np.arange(7)
    for ax,g in zip(axes,four(data)):
        note(ax,g)
        ax.axvline(0,color='#8c9bab',lw=.9)
        g = g.set_index('left').loc[MODELS[1:]]
        ax.hlines(y,g.lower,g.upper,color=PALETTE[1:],lw=2)
        ax.scatter(g.point,y,color=PALETTE[1:],s=28,zorder=5)
        ax.set_yticks(y,MODELS[1:])
        ax.invert_yaxis()
        ax.grid(axis='y',visible=False)
    save(fig,'incremental_rank_ic')


def sensitivity(summary):
    fig,axes = panels('Training-window sensitivity','Vertical displacement from the diagonal shows how the mean annual IC changes with Expanding.',
                      grid=(1,2),size=(12,6.3),sharex=True,sharey=True)
    fig.subplots_adjust(bottom=.19,top=.80)
    magnitude = max(summary.mean_annual_ic.abs())*1.18
    for ax,(bench,g) in zip(axes,summary.groupby('benchmark',sort=False)):
        pivot = g.pivot(index='model_label',columns='window',values='mean_annual_ic').loc[MODELS]
        ax.plot([-magnitude,magnitude],[-magnitude,magnitude],ls='--',color='#9aa9b7',lw=1)
        ax.axvline(0,color='#c3ccd5',lw=.8)
        ax.axhline(0,color='#c3ccd5',lw=.8)
        for model,r in pivot.iterrows():
            ax.scatter(r['Rolling 5Y'],r.Expanding,color=COLOR[model],edgecolor='white',lw=.6,s=57,zorder=3)
        ax.set(xlim=(-magnitude,magnitude),ylim=(-magnitude,magnitude),xlabel='Rolling 5Y mean annual Rank IC')
        ax.set_title(bench,loc='left',fontsize=11,pad=10)
    axes[0].set_ylabel('Expanding mean annual Rank IC')
    legend(fig,MODELS)
    save(fig,'training_window_sensitivity')


def stability(frame):
    key = ['Ridge','Elastic Net','XGBoost','Ensemble']
    palette = ['#3d7c9c','#ae5d39','#5c70ab','#79689f']
    labels = dict(Ensemble='Ensemble')
    fig,axes = panels('Estimator and feature selection by annual cutoff',
                      'Cell color denotes the selected estimator family. Numbers show distinct linguistic inputs, including ensemble members.')
    for ax,g in zip(axes,four(frame)):
        note(ax,g)
        rows=g.assign(group=g.estimator.map(lambda x:labels.get(x,'Ridge' if x.startswith('Ridge') else 'XGBoost' if x.startswith('XGB') else 'Elastic Net')))
        est=rows.pivot(index='model_label',columns='test_year',values='group').loc[MODELS,YEARS]
        counts=rows.pivot(index='model_label',columns='test_year',values='feature_count').loc[MODELS,YEARS]
        ax.imshow(est.replace(dict(zip(key,range(4)))).astype(int),cmap=ListedColormap(palette),vmin=-.5,vmax=3.5,aspect='auto')
        for i in range(8):
            for j in range(5):
                ax.text(j,i,str(counts.iloc[i,j]),ha='center',va='center',color='white',fontsize=9)
        ax.set_xticks(range(5),LAB)
        ax.set_yticks(range(8),MODELS)
        ax.grid(False)
    fig.legend(handles=[plt.Line2D([0],[0],marker='s',linestyle='',color=c,label=m,markersize=8) for m,c in zip(key,palette)],
               loc='lower center',bbox_to_anchor=(.5,.025),ncol=4,frameon=False)
    save(fig,'estimator_feature_stability')


def coefficients(frame):
    family = ['LM9','FinBERT13']
    order = [(bench,f) for bench in frame.benchmark.unique() for f in family]
    fig,axes = panels('Language coefficients and issuer-clustered t-statistics',
                      'Separate Rolling 5Y fits of realized CAR on controls and each language block. Cells show t-statistics.',size=(14,10))
    fig.subplots_adjust(left=.18,right=.91,bottom=.08,wspace=.66,hspace=.43)
    for ax,(bench,f) in zip(axes,order):
        x = frame.loc[frame.benchmark.eq(bench) & frame.feature_family.eq(f)]
        values = x.pivot(index='feature',columns='selection_year',values='t_statistic').loc[:,YEARS]
        effect = x.groupby('feature').coefficient_bp.median().reindex(values.index)
        labels = [f'{name}  {bp:+.1f} bp' for name,bp in effect.items()]
        norm = TwoSlopeNorm(vcenter=0,vmin=-4,vmax=4)
        plot = ax.imshow(np.clip(values,-4,4),aspect='auto',cmap='RdBu_r',norm=norm)
        ax.set_title(f'{bench} · {f}',loc='left',fontsize=11,pad=10)
        ax.set_xticks(range(5),LAB)
        ax.set_yticks(np.arange(len(values)),labels,fontsize=8)
        ax.grid(False)
        for i in range(len(values)):
            for j in range(5):
                val=values.iloc[i,j]
                ax.text(j,i,f'{val:+.1f}',ha='center',va='center',fontsize=7,color='white' if abs(val)>2.4 else '#20374b')
    legend_axis = fig.add_axes([.93,.19,.014,.52])
    fig.colorbar(plot,cax=legend_axis,label='Clustered t-statistic (color clipped at ±4)')
    save(fig,'linguistic_coefficients')


def quintile_figures(bins,spreads):
    history=bins.loc[bins.scope.eq('Annual') & ~bins.partial & bins.model_label.isin(MAIN)]
    subset=history.groupby(['configuration','benchmark','window','model_label','quintile'],as_index=False).agg(bp=('mean_car_bp','mean'))
    fig,axes=panels('Realized CAR by predicted quintile','Mean 2022–2025 annual quintile returns in basis points. Quintiles are formed separately each year.',sharey=True)
    for ax,g in zip(axes,four(subset)):
        note(ax,g)
        ax.axhline(0,color='#8c9bab',lw=.9)
        for model in MAIN:
            z=g.loc[g.model_label.eq(model)].sort_values('quintile')
            ax.plot(z.quintile,z.bp,color=COLOR[model],lw=2,marker='o',ms=4)
        ax.set_xticks(range(1,6),[f'Q{i}' for i in range(1,6)])
        ax.yaxis.set_major_locator(MaxNLocator(5))
    legend(fig)
    save(fig,'realized_car_by_quintile')

    annual=spreads.loc[spreads.scope.eq('Annual') & spreads.model_label.isin(MAIN)].copy()
    raw=annual.loc[annual.model_label.eq('A')].set_index(['configuration','period']).q5_minus_q1_bp
    annual['relative_bp']=annual.q5_minus_q1_bp-raw.reindex(annual.set_index(['configuration','period']).index).to_numpy()
    annual['test_year']=annual.period.astype(int)
    annual_series(annual,'relative_bp','Annual Q5−Q1 change versus Model A',
                  'Basis points relative to A on matched events. A is the zero line. Shading marks the partial 2026 sample.',
                  'annual_quintile_spread_change')


def main():
    summary=load('mean_annual_rank_ic')
    comparison(summary)
    annual_series(load('annual_rank_ic'),'rank_ic','Annual Rank IC for Models A, B, C and D',
                  'Spearman correlations on matched events. Shading marks the partial 2026 sample.', 'annual_rank_ic')
    increments(load('paired_rank_ic_intervals'))
    sensitivity(summary)
    stability(load('selection_stability'))
    coefficients(load('feature_significance'))
    quintile_figures(load('quintile_car'),load('quintile_spreads'))


if __name__=='__main__':
    main()
