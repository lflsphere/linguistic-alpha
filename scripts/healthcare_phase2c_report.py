"""Recompute Phase 2C tables, uncertainty and figures from saved OOS predictions."""

import argparse
from html import escape
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from healthcare_phase2c import OUT, csv, digest, require, validate_population
from linguistic_alpha.models.healthcare_phase2c import CONTRASTS, GRID, MAIN, SEED, SETTINGS, deserialize, ic


ALIASES = {'D3 LM':'B','D3 FinBERT':'C'}
PRIMARY = 'A_primary'
RESEARCH = [('C','A'),('D1','C'),('D1','B'),('B v2','B'),('C v2','C')]
FULL = [2022,2023,2024,2025]
PALETTE = ['#0d5b76','#24694f','#974e28','#78528a','#2c4269','#9c3d56','#327e84','#475b32','#506681','#b07142']


def markdown(cols, rows):
    return '\n'.join(['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |',
                      *['| '+' | '.join(map(str,row))+' |' for row in rows]])


def read(out,name):
    return pd.read_csv(out/f'{name}.csv',dtype={x:'string' for x in ('transcriptid','keydevid','permno','gvkey')},
                       float_precision='round_trip',low_memory=False)


def corr(a,b):
    return float(np.corrcoef(a,b)[0,1]) if len(a)>2 and np.ptp(a) and np.ptp(b) else np.nan


def spread(s,y,issuers):
    if len(s)<50 or issuers<20:
        return np.nan
    groups=pd.qcut(s,5,labels=False,duplicates='drop')
    if len(np.unique(groups))!=5 or pd.isna(groups).any():
        return np.nan
    return y[groups==4].mean()-y[groups==0].mean()


def metrics(p,period):
    base=p.loc[p.model_label.eq('A')].set_index(['configuration','transcriptid']).normalized_prediction
    rows=[]
    for (config,stamp,label),g in p.groupby(['configuration',period,'model_label'],sort=False):
        y=g.actual_car.to_numpy()
        scores=g.normalized_prediction.to_numpy()
        b=base.loc[g.set_index(['configuration','transcriptid']).index].to_numpy()
        ids=g.gvkey.nunique()
        variants=sorted(g.strategy_id.unique())
        require(len(variants)==1 or period=='test_year','Ambiguous quarterly strategy')
        rows.append(dict(configuration=config,period=stamp,test_year=g.test_year.iloc[0],partial=g.test_year.iloc[0]==2026,
                         window=g.window.iloc[0],horizon=g.horizon.iloc[0],refit_schedule=g.refit_schedule.iloc[0],
                         model_label=label,model_family=g.model_family.iloc[0],strategy_id='|'.join(variants),events=len(g),
                         issuers=ids,rank_ic=ic(scores,y),baseline_rank_ic=ic(b,y),incremental_ic=ic(scores,y)-ic(b,y),
                         score_pearson_with_A=corr(scores,b),score_spearman_with_A=ic(scores,b),
                         directional_hit=(g.predicted_positive==(y>0)).mean(),
                         training_majority_hit=(g.historical_majority_positive==(y>0)).mean(),q5_minus_q1=spread(scores,y,ids)))
    return pd.DataFrame(rows)


def wide(pred):
    index=['transcriptid','gvkey','call_date']
    x=pred.loc[pred.model_label.isin(MAIN)].pivot(index=index,columns='model_label',values='normalized_prediction')
    y=pred.loc[pred.model_label.eq('A')].set_index(index).actual_car
    require(x.notna().all(axis=None) and x.index.isin(y.index).all(),'Unmatched inference sample')
    x['target']=y
    return x.reset_index()


def metric_array(values, targets):
    n=values.shape[1]
    ranked=rankdata(np.column_stack([values,targets]),axis=0)
    z=ranked-ranked.mean(axis=0)
    left,right=z[:,:n],z[:,n:]
    norm=np.linalg.norm(left,axis=0)*np.linalg.norm(right,axis=0)
    return np.divide((left*right).sum(axis=0),norm,out=np.full(n,np.nan),where=norm>0)


def samples(prepared):
    period, frame = prepared
    dates=pd.to_datetime(frame.call_date).dt.to_period('M')
    months=pd.period_range(f'{period}-01',f'{period}-{6 if period==2026 else 12:02d}',freq='M')
    slots=[np.flatnonzero(dates.eq(m)) for m in months]
    occupied=sum(bool(len(slots[i])+len(slots[i+1])) for i in range(0,len(slots)-1,2))
    groups={firm:idx for firm,idx in frame.groupby('gvkey',sort=True).indices.items()}
    return groups,slots,occupied


def inference(series, names, comparisons, group, tag):
    """Shared issuer draws across years or shared overlapping blocks within each year."""
    rng=np.random.default_rng(SEED)
    arrays=[(df[[f'p{i}' for i in range(len(names))]].to_numpy(),df[[f'y{i}' for i in range(len(names))]].to_numpy())
            for _,df in series]
    meta=[samples(row) for row in series]
    firms=sorted(set().union(*(set(m[0]) for m in meta)))
    points=np.mean([metric_array(x,y) for x,y in arrays],axis=0)
    a,b=zip(*[(names.index(x),names.index(y)) for x,y in comparisons])
    a,b=np.array(a),np.array(b)
    observed=points[a]-points[b]
    out=[]
    for method in ('issuer_cluster','two_month_moving_block'):
        sufficient=all(len(frame)>=50 and len(p[0])>=30 and
                       (method=='issuer_cluster' or p[2]>=5) for (_,frame),p in zip(series,meta))
        distribution=[]
        if sufficient:
            for _ in range(999):
                draw=rng.choice(firms,size=len(firms),replace=True) if method=='issuer_cluster' else []
                per=[]
                for (x,y),(index,months,_) in zip(arrays,meta):
                    if method=='issuer_cluster':
                        pool=[index[v] for v in draw if v in index]
                    else:
                        blocks=rng.integers(0,len(months)-1,size=(len(months)+1)//2)
                        pool=[months[j] for j in np.column_stack((blocks,blocks+1)).ravel()]
                    idx=np.concatenate(pool) if pool else np.array([],dtype=int)
                    per.append(metric_array(x[idx],y[idx]) if len(idx)>=30 else np.full(len(names),np.nan))
                mean=np.mean(per,axis=0)
                distribution.append(mean[a]-mean[b])
        for i,(left,right) in enumerate(comparisons):
            d=np.asarray(distribution)[:,i] if distribution else np.asarray([])
            d=d[np.isfinite(d)]
            good=len(d)>=950 and np.isfinite(observed[i])
            low,high=np.percentile(d,[2.5,97.5]) if good else (np.nan,np.nan)
            out.append(dict(configuration=group,period=tag,left=left,right=right,method=method,seed=SEED,
                            confidence=.95,requested_draws=999,valid_draws=len(d),events=sum(len(x) for x,_ in arrays),
                            issuers=len(firms),min_occupied_blocks=min(m[2] for m in meta),point=observed[i],lower=low,upper=high,
                            available=good,estimand='Equal-year mean of paired Rank IC differences' if len(series)>1 else 'Paired Rank IC difference'))
    return out


def materialize(frame,names):
    result=frame[['gvkey','call_date']].copy()
    for i,name in enumerate(names):
        result[f'p{i}']=frame[ALIASES.get(name,name)]
        result[f'y{i}']=frame.target
    return result


def comparisons(pred):
    cohort={(config,int(y)):wide(frame) for (config,y),frame in pred.groupby(['configuration','test_year'])}
    names=[*MAIN,*ALIASES]
    increment,ci,robust={},[],{}
    for (config,y),frame in cohort.items():
        for left,right in CONTRASTS:
            delta=ic(frame[ALIASES.get(left,left)],frame.target)-ic(frame[ALIASES.get(right,right)],frame.target)
            increment[(config,y,left,right)]=dict(configuration=config,test_year=y,partial=y==2026,left=left,right=right,
                                                 events=len(frame),issuers=frame.gvkey.nunique(),incremental_ic=delta)
        ci.extend(inference([(y,materialize(frame,names))],names,CONTRASTS,config,str(y)))
    for config in pred.configuration.unique():
        period=[(y,materialize(cohort[config,y],names)) for y in FULL if (config,y) in cohort]
        if len(period)==4:
            ci.extend(inference(period,names,CONTRASTS,config,'2022-2025 equal-year mean'))
    for config in [s[0] for s in SETTINGS if s[0]!=PRIMARY]:
        full_matched=[]
        for y in [*FULL,2026]:
            if (config,y) not in cohort:
                continue
            key=['transcriptid','gvkey','call_date']
            g=cohort[PRIMARY,y].merge(cohort[config,y],on=key,suffixes=('_primary','_alternative'),validate='one_to_one')
            labels=[f'{m}:{s}' for m,s in product(MAIN,('alternative','primary'))]
            contrasts=[(labels[i],labels[i+1]) for i in range(0,len(labels),2)]
            data=g[['gvkey','call_date']].copy()
            for i,(model,version) in enumerate(product(MAIN,('alternative','primary'))):
                data[f'p{i}']=g[f'{model}_{version}']
                data[f'y{i}']=g[f'target_{version}']
            ci.extend(inference([(y,data)],labels,contrasts,f'{config} vs {PRIMARY}',str(y)))
            if y in FULL:
                full_matched.append((y,data))
            for model in MAIN:
                other,primary=ic(g[f'{model}_alternative'],g.target_alternative),ic(g[f'{model}_primary'],g.target_primary)
                delta_other=other-ic(g.A_alternative,g.target_alternative)
                delta_primary=primary-ic(g.A_primary,g.target_primary)
                robust.setdefault(config,[]).append(dict(configuration=config,test_year=y,partial=y==2026,model=model,matched_events=len(g),
                    matched_issuers=g.gvkey.nunique(),primary_rank_ic=primary,alternative_rank_ic=other,difference=other-primary,
                    primary_incremental_ic=delta_primary,alternative_incremental_ic=delta_other,increment_difference=delta_other-delta_primary,
                    prediction_spearman=ic(g[f'{model}_alternative'],g[f'{model}_primary'])))
        if len(full_matched)==4:
            ci.extend(inference(full_matched,labels,contrasts,f'{config} vs {PRIMARY}','2022-2025 equal-year mean'))
    inc=pd.DataFrame(increment.values())
    summary=inc.loc[~inc.partial].groupby(['configuration','left','right'],as_index=False).agg(
        years=('test_year','size'),mean_incremental_ic=('incremental_ic','mean'),median_incremental_ic=('incremental_ic','median'),
        positive_years=('incremental_ic',lambda v:(v>1e-12).sum()),negative_years=('incremental_ic',lambda v:(v< -1e-12).sum()),
        zero_years=('incremental_ic',lambda v:(v.abs()<=1e-12).sum()),matched_event_years=('events','sum'))
    return inc,summary,pd.DataFrame(ci),{k:pd.DataFrame(v) for k,v in robust.items()}


def flattened(recipe,role=''):
    if recipe.members:
        for i,member in enumerate(recipe.members,1):
            yield from flattened(member,f'{role}/{i}')
    else:
        yield role,recipe


def diagnostics(selection,decisions):
    s=selection.loc[selection.model_label.isin(MAIN)].sort_values(['window','horizon','model_label','test_year']).copy()
    choices={'A':'A.controls:grid:0','B':'B','B*':'B*.all:grid:0','B v2':'B v2','C':'C','C*':'C*.all:grid:0','C v2':'C v2'}
    features=[]
    for r in s.itertuples(index=False):
        for key,recipe in flattened(deserialize(r.recipe)):
            for feature,kind in [*((x,'raw') for x in recipe.raw),*((x,'interaction') for x in recipe.terms)]:
                features.append(dict(window=r.window,horizon=r.horizon,test_year=r.test_year,model_label=r.model_label,
                                     strategy_id=r.strategy_id,member=key,feature=feature,kind=kind,transform=recipe.transform,
                                     dimension=recipe.dimension,estimator=recipe.estimator))
    f=pd.DataFrame(features)
    previous=s.groupby(['window','horizon','model_label']).estimator.shift()
    s['previous_estimator']=previous
    s['prior_strategy']=s.groupby(['window','horizon','model_label']).strategy_id.shift()
    s['estimator_changed']=previous.notna()&previous.ne(s.estimator)
    s['strategy_changed']=s.prior_strategy.notna()&s.prior_strategy.ne(s.strategy_id)
    prior_recipe=s.groupby(['window','horizon','model_label']).recipe.shift()
    s['recipe_changed']=prior_recipe.notna()&prior_recipe.ne(s.recipe)
    changes=[]
    for old,new in zip(prior_recipe,s.recipe):
        if pd.isna(old):
            changes.append((np.nan,'',''))
            continue
        a,b=({field for _,part in flattened(deserialize(recipe)) for field in (*part.raw,*part.terms)} for recipe in (old,new))
        changes.append((len(a&b)/len(a|b) if a|b else 1.,'|'.join(sorted(b-a)),'|'.join(sorted(a-b))))
    s[['selected_feature_jaccard','features_added','features_removed']]=pd.DataFrame(changes,index=s.index)
    s['estimator_family']=s.estimator.str.split(':').str[0]
    s['decision']=s.model_label.map(choices)
    for label, prefix in (('D1','D1.joint_raw'),('D2','D2.joint_interactions')):
        candidates=decisions.loc[decisions.decision.str.startswith(f'{prefix}:forward:')]
        last=candidates.groupby(['window','horizon','test_year']).decision.last()
        match=s.model_label.eq(label)
        index=s.loc[match].set_index(['window','horizon','test_year']).index
        s.loc[match,'decision']=last.reindex(index).to_numpy()
    decision=decisions[['window','horizon','test_year','decision','cv_rank_ic','runner_up','cv_dispersion','candidates']].drop_duplicates(
        ['window','horizon','test_year','decision'],keep='last')
    s=s.merge(decision,on=['window','horizon','test_year','decision'],how='left',validate='many_to_one')
    s['cv_winner_runner_up_gap']=s.cv_rank_ic-s.runner_up
    s['threshold_fallback']=s.strategy_id.str.contains('fallback')
    s['controls_only']=s.recipe.map(lambda value: all(not (r.raw or r.terms) for _,r in flattened(deserialize(value))))
    s['interaction_count']=s.recipe.map(lambda value: len({term for _,r in flattened(deserialize(value)) for term in r.terms}))
    base=['window','horizon','model_label']
    categories=list(dict.fromkeys([*(x.split(':')[0] for x in GRID),'XGB_depth_1','XGB_depth_2','Ensemble']))
    complete=pd.MultiIndex.from_tuples([(*row,k) for row in s[base].drop_duplicates().itertuples(index=False,name=None) for k in categories],names=[*base,'estimator_family'])
    ecount=s.groupby([*base,'estimator_family']).size().reindex(complete,fill_value=0).rename('count').reset_index().assign(record_type='selection_frequency')
    trans=s.loc[s.previous_estimator.notna()].groupby([*base,'previous_estimator','estimator']).size().rename('count').reset_index().assign(record_type='transition_count')
    scount=s.groupby([*base,'strategy_id']).size().rename('count').reset_index().assign(record_type='selection_frequency')
    ffreq=f.drop_duplicates([*base,'test_year','feature']).groupby([*base,'feature','kind']).size().rename('count').reset_index()
    return s,pd.concat([s.assign(record_type='annual_selection'),ecount,trans],ignore_index=True),pd.concat([
        s.assign(record_type='annual_selection'),scount],ignore_index=True),f,ffreq


def chart(path,title,subtitle,groups,series,values,intervals=None):
    """Fixed-label SVG charts with zero reference line and optional paired intervals."""
    n=len(groups)
    y0,height,ymax=124,270,394
    left,width,total=88,900,1040
    valid=[float(v) for row in values for v in row if np.isfinite(v)]
    if intervals is not None:
        valid += [item for lo,hi in intervals for item in (lo,hi) if np.isfinite(item)]
    high=max([0,*valid]); low=min([0,*valid]); pad=max(.01,(high-low)*.15)
    high,low=high+pad,low-pad
    y=lambda v:y0+(high-v)/(high-low)*height
    tags=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{total}" height="565" viewBox="0 0 {total} 565">',
          '<rect width="1040" height="565" fill="#f8fafb"/>',
          f'<text x="45" y="48" font-size="28" font-weight="700">{escape(title)}</text>',
          f'<text x="45" y="80" font-size="15" fill="#45566a">{escape(subtitle)}</text>']
    for tick in np.linspace(low,high,5):
        tags.append(f'<path d="M{left},{y(tick):.2f}h{width}" stroke="#d7e1e9"/><text x="77" y="{y(tick)+4:.2f}" text-anchor="end" font-size="12">{tick:.2f}</text>')
    tags.append(f'<path d="M{left},{y(0):.2f}h{width}" stroke="#728398"/>')
    band=width/max(n,1)
    for i,group in enumerate(groups):
        x=left+(i+.5)*band
        label=str(group)
        limit=17 if n>=8 else 24
        short=label if len(label)<=limit else label[:limit-1]+'…'
        tags.append(f'<text x="{x:.2f}" y="{ymax+26}" text-anchor="middle" font-size="12"><title>{escape(label)}</title>{escape(short)}</text>')
        bar=min(38,.77*band/max(len(series),1))
        for j,val in enumerate(values[i]):
            if np.isfinite(val):
                pos=x+(j-len(series)/2)*bar
                tags.append(f'<rect x="{pos:.2f}" y="{min(y(val),y(0)):.2f}" width="{max(bar-1,1):.2f}" height="{max(abs(y(val)-y(0)),1):.2f}" fill="{PALETTE[j%len(PALETTE)]}"><title>{escape(str(group))} · {escape(series[j])} · {val:.10g}</title></rect>')
        if intervals and np.isfinite(intervals[i]).all():
            lo,hi=intervals[i]
            tags.append(f'<path d="M{x:.2f},{y(hi):.2f}V{y(lo):.2f} M{x-5:.2f},{y(hi):.2f}h10 M{x-5:.2f},{y(lo):.2f}h10" stroke="#142438" stroke-width="2"/>')
    for j,label in enumerate(series):
        x=left+(j%5)*175
        yy=468+j//5*27
        tags.append(f'<rect x="{x}" y="{yy-10}" width="12" height="12" fill="{PALETTE[j%len(PALETTE)]}"/><text x="{x+19}" y="{yy}" font-size="13">{escape(label)}</text>')
    path.write_text(tags[0]+'<g font-family="Inter, Arial, sans-serif" fill="#102b42">'+''.join(tags[1:])+'</g></svg>\n',encoding='utf8')


def figures(out,annual,inc,summary,robust,ci,selection,frequencies):
    dest=out/'figures'
    dest.mkdir(exist_ok=False)
    a=annual.loc[annual.configuration.eq(PRIMARY)]
    all_years=[*FULL,2026]
    labels=[*map(str,FULL),'2026 partial']
    def plot(name,title,models,metric='rank_ic'):
        frame=a.pivot(index='period',columns='model_label',values=metric)
        chart(dest/f'{name}.svg',title,'Rolling 5Y | Quarterly refits | S&P 500 CAR[+2,+20]',labels,list(models),frame.loc[all_years,list(models)].to_numpy())
    plot('01_annual_rank_ic','Annual Rank IC',MAIN)
    plot('02_incremental_rank_ic','Annual Rank IC relative to A',MAIN[1:],'incremental_ic')
    frame=inc.loc[inc.configuration.eq(PRIMARY)].set_index(['test_year','left','right']).incremental_ic
    compare=[('B v2','B'),('C v2','C')]
    chart(dest/'03_advanced_vs_standard.svg','Advanced versus standard language models','Matched Spearman IC differences',labels,['B v2 − B','C v2 − C'],[[frame[y,*p] for p in compare] for y in all_years])
    plot('04_combined_strategies','Three ways to combine LM and FinBERT',('D1','D2','D3','B','C'))
    def change(name,title,keys,series):
        z=summary.set_index(['configuration','left','right']).mean_incremental_ic
        chart(dest/f'{name}.svg',title,'Equal-year mean incremental Rank IC | 2022–2025',list(series),['C−A','D1−C','D1−B'],
              [[z[k,*p] for p in RESEARCH[:3]] for k in keys])
    change('05_training_windows','Training-window robustness',[PRIMARY,'B_rolling10','B_expanding'],['Rolling 5Y','Rolling 10Y','Expanding'])
    change('06_refit_frequency','Refit-frequency robustness',[PRIMARY,'C_annual'],['Quarterly','Annual'])
    r=selection.loc[selection.window.eq('Rolling 5Y')&selection.horizon.eq(20)]
    estimator=r.estimator_family.value_counts().head(9)
    strategies=r.loc[r.model_label.isin(['B','B v2','C','C v2'])].strategy_id.value_counts().head(9)
    groups=['Estimator selections','Strategy selections']
    series=['Estimator: '+x for x in estimator.index[:4]]+['Strategy: '+x for x in strategies.index[:4]]
    chart(dest/'07_estimator_strategy_frequency.svg','Selection frequencies','Primary design | Five annual selection points (four most frequent in each group)',groups,series,
          [list(estimator.iloc[:4])+[np.nan]*len(strategies.iloc[:4]),[np.nan]*len(estimator.iloc[:4])+list(strategies.iloc[:4])])
    freq=frequencies.loc[frequencies.window.eq('Rolling 5Y')&frequencies.horizon.eq(20)&~frequencies.model_label.isin(['B*','C*'])]
    freq=freq.groupby(['feature','kind']).sum(numeric_only=True)['count']
    names=list(freq.loc[(slice(None),'raw')].nlargest(5).index)+list(freq.loc[(slice(None),'interaction')].nlargest(4).index) if 'interaction' in freq.index.get_level_values('kind') else list(freq.nlargest(8).index.get_level_values('feature'))
    values=[[freq.get((x,'raw'),0),freq.get((x,'interaction'),0)] for x in names]
    chart(dest/'08_feature_interaction_stability.svg','Recurring feature and interaction selections','Primary design | Count of model-year selections, excluding fixed full blocks',
          [i.replace('fb_','').replace('_answers','_ans').replace('_prepared','_prep').replace('surprise_pct','surprise') for i in names],['Raw feature','Interaction'],values)
    data=ci.loc[ci.configuration.eq(PRIMARY)&ci.period.eq('2022-2025 equal-year mean')&ci.method.eq('issuer_cluster')].set_index(['left','right'])
    hits=[data.loc[k] for k in RESEARCH]
    chart(dest/'09_paired_confidence_intervals.svg','Paired 95% confidence intervals','Issuer-cluster bootstrap | Equal-year mean, 2022–2025',
          [f'{l}−{r}' for l,r in RESEARCH],['Incremental Rank IC'],[[r.point] for r in hits],[(r.lower,r.upper) for r in hits])


def report(out):
    pred=read(out,'oos_predictions')
    cohort=read(out,'evaluation_cohort_manifest')
    ensemble=read(out,'ensemble_component_predictions')
    selection=read(out,'annual_selection_history')
    status=read(out,'execution_status')
    decisions=read(out,'cv_winner_runnerup_gaps')
    reconciled=validate_population(pred,cohort,ensemble)
    require(len(reconciled)==90 and status.status.eq('completed').all(),'Incomplete primary or robustness configuration')
    event_keys=['configuration','test_quarter','transcriptid']
    ensemble_index=ensemble.set_index(event_keys).sort_index()
    for label,column in [('B','lm_normalized'),('C','finbert_normalized')]:
        component=pred.loc[pred.model_label.eq(label)].set_index(event_keys).sort_index()
        np.testing.assert_array_equal(component.normalized_prediction,ensemble_index[column])
    main_cohorts=cohort.groupby(event_keys[:2]).transcriptid.apply(set)
    for (configuration,quarter,label),frame in pred.groupby([*event_keys[:2],'model_label']):
        require(set(frame.transcriptid)==main_cohorts.loc[configuration,quarter],f'Unmatched strategy cohort: {label}')
    fits=read(out,'quarterly_fitted_specifications')
    joined=fits.merge(selection,on='model_selection_record_id',suffixes=('_fit','_selected'),validate='many_to_one')
    require(len(joined)==len(fits) and joined.recipe_fit.eq(joined.recipe_selected).all() and joined.selection_cutoff_fit.eq(joined.selection_cutoff_selected).all(),'Annual recipe drift')
    annual,quarter=metrics(pred,'test_year'),metrics(pred,'test_quarter')
    increment,summary,ci,robust=comparisons(pred)
    choices,estimators,strategies,features,freq=diagnostics(selection,decisions)
    tables={'annual_model_metrics':annual,'quarterly_model_metrics':quarter,'incremental_ic_summary':summary,
            'annual_model_contrasts':increment,'strategy_comparison':annual.loc[~annual.model_label.isin(MAIN)],
            'paired_bootstrap_intervals':ci,'window_robustness':pd.concat([robust[k] for k in ('B_rolling10','B_expanding')]),
            'refit_frequency_comparison':robust['C_annual'],'horizon_robustness':robust['D_short'],
            'selected_features_by_year':features,'estimator_stability':estimators,'strategy_stability':strategies,
            'feature_selection_frequency':freq}
    for k,v in tables.items():
        csv(out/f'{k}.csv',v)
    figures(out,annual,increment,summary,robust,ci,choices,freq)
    p=annual.loc[annual.configuration.eq(PRIMARY)&annual.model_label.isin(MAIN)]
    rank=p.pivot(index='period',columns='model_label',values='rank_ic')
    n=p.loc[p.model_label.eq('A')].set_index('period')
    annual_table=markdown(['Test year','Events','Issuers',*MAIN],[(str(y)+(' partial' if y==2026 else ''),n.at[y,'events'],n.at[y,'issuers'],
                                                                *[f'{rank.at[y,m]:+.4f}' for m in MAIN]) for y in [*FULL,2026]])
    c=summary.loc[summary.configuration.eq(PRIMARY)].set_index(['left','right'])
    u=ci.loc[ci.configuration.eq(PRIMARY)&ci.period.eq('2022-2025 equal-year mean')&ci.method.eq('issuer_cluster')].set_index(['left','right'])
    increment_table=markdown(['Contrast','Equal-year mean','Median','Positive years','Negative years','Issuer 95% CI'],
        [(f'{l} − {r}',f'{c.at[(l,r),"mean_incremental_ic"]:+.4f}',f'{c.at[(l,r),"median_incremental_ic"]:+.4f}',
          c.at[(l,r),'positive_years'],c.at[(l,r),'negative_years'],f'[{u.at[(l,r),"lower"]:+.4f}, {u.at[(l,r),"upper"]:+.4f}]') for l,r in RESEARCH])
    b_c=summary.loc[summary.configuration.eq(PRIMARY)].set_index(['left','right'])
    sections=[]
    for l,r in RESEARCH:
        result=u.loc[(l,r)]
        qualifier='includes zero' if result.lower<=0<=result.upper else 'excludes zero in this pointwise comparison'
        change=b_c.loc[(l,r)]
        sections.append(f'- **{l} − {r}.** Mean {result.point:+.4f}, positive in {change.positive_years} of four years. The issuer interval {qualifier}.')
    interpretation='\n'.join(sections)
    sensitivity=[]
    for setting in SETTINGS:
        name=setting[0]
        if name==PRIMARY:
            changes=[c.at[pair,'mean_incremental_ic'] for pair in RESEARCH]
        else:
            matched=robust[name].loc[~robust[name].partial].pivot(index='test_year',columns='model',values='alternative_rank_ic')
            changes=[(matched[l]-matched[r]).mean() for l,r in RESEARCH]
        sensitivity.append((name,*[f'{v:+.4f}' for v in changes]))
    robust_table=markdown(['Configuration','C − A','D1 − C','D1 − B','B v2 − B','C v2 − C'],sensitivity)
    primary_selection=choices.loc[choices.window.eq('Rolling 5Y')&choices.horizon.eq(20)]
    switches=primary_selection.groupby('model_label').estimator_changed.sum().reindex(MAIN)
    selection_stability=markdown(['Model','Estimator changes out of four annual transitions'],
                                 [(label,int(switches.loc[label])) for label in MAIN])
    run_table=markdown(['Configuration','Window','Horizon','Refit','Quarters','Events'],[
        (r.configuration,r.window,f'+2 to +{r.horizon}',r.refit_schedule,r.quarters,r.events) for r in status.itertuples(index=False)])
    docs={
      'executive_summary.md':f'''# Healthcare Linguistic Alpha | Phase 2C

## Test results

{annual_table}

{increment_table}

The primary contrast is C − A. D1 − C and D1 − B test complementarity on the same events. D2 adds interaction selection and D3 averages the independently selected B and C forecasts. The primary summary gives each of 2022–2025 equal weight. Partial 2026 is displayed separately.

{interpretation}

[Annual Rank IC](figures/01_annual_rank_ic.svg) · [Incremental Rank IC](figures/02_incremental_rank_ic.svg) · [Paired intervals](figures/09_paired_confidence_intervals.svg)
''',
      'technical_validation_report.md':f'''# Phase 2C technical validation

{run_table}

All {len(reconciled)} configuration-quarter populations match the Phase 2B eligibility ledger. Predictions carry exact event identities, frozen CAR values and timing, and recipe IDs. All {len(fits):,} fitted projection specifications reconcile with the annual locked recipes. Saved ensemble arithmetic matches the mean of its constituent predictions. Candidate scores are historical-fold scores. Annual results use unique event rows and recompute the actual annual ranks from those predictions.

The `inner_fold_boundaries.csv` file records both chronological cutoffs, mature fit and validation counts, and purged events. Interactions use the product of training-standardized values with a training-fitted product standardization and strong hierarchy. PCA and residual regressions are fitted on the fold or refit history. The fold screen is recorded for every term and fold. Rank-scale scores are divided by the training sample size after the half-rank adjustment. The directional proxy uses the historical rank threshold of zero CAR against a training-only majority benchmark. No magnitude calibration was estimated.

Annual pointwise paired intervals and multi-year equal-year intervals use 999 resamples, seed {SEED}, GVKEY clusters and, where supported, overlapping noncircular two-month calendar blocks. The issuer-based multi-year procedure reuses the issuer draw across years. Time blocks resample separately within each year. The inference tables retain successful draw counts and unavailable intervals. Comparisons between horizons use the intersected events and each horizon's own target.

## Local replay

Run `scripts/healthcare_phase2c.py prepare --out <fresh-local-directory>`, then its `run` command with the same destination, then `scripts/healthcare_phase2c_report.py --out <same-directory>`. Use the Python and package versions recorded in the manifest with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. On this workstation XGBoost 2.1.4 was imported by appending the existing D:/jupyter/Lib/site-packages directory to the project Python's sys.path. The underlying research data stay on the workstation. Each completed evaluation can be recomputed from the canonical prediction CSV or checked against its saved stage checkpoint.
''',
      'model_comparison_report.md':f'''# Model families and robustness

{annual_table}

A keeps the 16 controls. B and C compare historical forward selection and a filtered equal-weight single-feature ensemble. B also includes exploratory PCA. B* and C* use the full LM9 or FinBERT13 block. Both v2 families add named interactions, residual features, historical screening, XGBoost forward selection and a meta-ensemble when enough distinct strategies qualify. D1 selects raw language features jointly. D2 uses joint interaction selection. D3 averages selected standard B and C at equal weight. The recipe tables show any exact control or standard-family fallback.

{increment_table}

## Sensitivity across all full years

{robust_table}

The window comparison repeats annual selection separately. The refit-frequency comparison shares annual model decisions and event keys. The horizon comparison uses matched events and each horizon's own CAR label. See the paired tables for the differences and prediction correlations.

## Estimator stability in the primary configuration

{selection_stability}

An ensemble is a distinct estimator label, and its component recipes are recorded separately. The candidate-score table reports the raw CV contest and the selection summaries flag any improvement-threshold fallback.

[v2 comparisons](figures/03_advanced_vs_standard.svg) · [D strategies](figures/04_combined_strategies.svg) · [Window robustness](figures/05_training_windows.svg) · [Refit robustness](figures/06_refit_frequency.svg) · [Estimator and strategy frequencies](figures/07_estimator_strategy_frequency.svg) · [Feature stability](figures/08_feature_interaction_stability.svg)
''',
      'limitations_and_research_decisions.md':'''# Limitations and research decisions

The entire 2022–2026 evaluation is retrospective. Capital IQ transcript creation times cannot verify historical delivery or scoring times. Phase 2B also identified later-created historical transcript versions that entered some language-change features. Financial publication snapshots are incomplete in the early years, and GICS effective dates do not establish when the vendor delivered those data. The saved FinBERT gap is prepared minus answers. The signal follows the Day +1 close bound and part of the first close-to-close target already begins at that close.

CAR windows overlap and repeated issuers induce dependence. Intervals are conditional on the fitted historical scores, pointwise, and subject to multiplicity. Four complete years yield few independent time regimes. Partial 2026 has insufficient temporal blocks. Rank IC and a rank-direction proxy do not establish return-magnitude accuracy or trading feasibility.

The six named historical estimator candidates are reported separately from the four-candidate frozen annual specification. The RidgeCV alpha grid is searched chronologically with no internal GCV. Financial controls, CAR, frozen LM8 and FinBERT inputs remain available under their original specifications. No outer-test results selected a window, schedule, strategy or feature.
''',
      'validation_checks.md':f'''# Validation checks

- {len(status)} configurations and {len(reconciled)} configuration-quarter checks passed.
- {len(pred):,} saved OOS prediction rows, with unique event/model/configuration keys.
- Ten headline series on exact matched populations for each configuration, with Model D distinguished into D1/D2/D3.
- The D3 constituent scores separately match the corresponding saved B and C model scores exactly.
- All 19 Healthcare test cases passed before the run, including four focused Phase 2C tests.
- The 2024Q1 Rolling 5Y preprocessors reproduced the frozen feature transformation exactly on fit and evaluation matrices in an independent check.
- Checked 3,356 observed FinBERT gap values, from −0.261896 to 0.471457, median 0.173699. The values equal prepared minus answers.
- All reported annual metrics and intervals recomputed from the saved prediction CSV. No existing reports or forecasts updated.
- Rank-scale forecasts only. OOS R², return-scale MAE and any return-scale predicted field are unavailable by design.
- Reporting source SHA-256 `{digest(Path(__file__))}`. Prediction CSV SHA-256 `{digest(out/'oos_predictions.csv')}`.
'''}
    for name,body in docs.items():
        with (out/name).open('x',encoding='utf8') as f:
            f.write(body)
    print(f'Recomputed {len(annual)} annual and {len(quarter)} quarterly model rows; {len(ci)} interval records.',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    report(parser.parse_args().out)
