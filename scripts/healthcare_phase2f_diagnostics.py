"""Reproduce two-benchmark model metrics, then run training-only and OOS diagnostics."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

import healthcare_phase2c as p2c
import healthcare_phase2c_report as reporting
from healthcare_phase2f_benchmark import INDEX, MARKET, OLD, OUT as BENCHMARK
from healthcare_phase2f_models import FROZEN_OPTION1, FROZEN_RUN, OUT as MODELS, inputs
from healthcare_research import fresh_directory
from linguistic_alpha.models.healthcare_phase2c import Design, MAIN, SEED, ic


OUT = p2c.HERE/'phase2f_factor_diagnostics_v1'
FULL = [2022,2023,2024,2025]
HORIZONS = (20,5)
NAMES = {MARKET:'S&P 500',INDEX:'Verified Healthcare'}
CONTRASTS = [(m,'A') for m in MAIN if m!='A']+[('C','B'),('D1','C'),('D2','C'),('D3','C'),('D1','B')]


def populations():
    saved=reporting.read(FROZEN_RUN,'oos_predictions')
    references=reporting.read(FROZEN_RUN,'annual_model_metrics')
    option1=saved.loc[saved.configuration.isin(FROZEN_OPTION1.values())].copy()
    option1['benchmark']=MARKET
    local=MODELS/'oos_predictions.csv'
    option2=reporting.read(MODELS,'oos_predictions') if local.exists() else option1.iloc[:0].copy()
    keys=['transcriptid','keydevid','gvkey','permno','test_quarter','signal','day0','label_maturity']
    for h in option2.horizon.unique():
        a=option1.loc[option1.horizon.eq(h)&option1.model_label.eq('A'),keys].sort_values('transcriptid').reset_index(drop=True)
        b=option2.loc[option2.horizon.eq(h)&option2.model_label.eq('A'),keys].sort_values('transcriptid').reset_index(drop=True)
        pd.testing.assert_frame_equal(a,b,check_exact=True)
    whole=pd.concat([option1,option2],ignore_index=True)
    p2c.require(not whole.duplicated(['configuration','transcriptid','model_label']).any(),'Duplicate model-event key')
    for _,g in whole.groupby(['configuration','test_quarter']):
        a=g.loc[g.model_label.eq('A')].set_index('transcriptid').actual_car.sort_index()
        for _,b in g.groupby('model_label'):
            pd.testing.assert_series_equal(a,b.set_index('transcriptid').actual_car.sort_index(),check_exact=True)
    manifest=whole[['configuration','benchmark','horizon']].drop_duplicates()
    annual=reporting.metrics(whole,'test_year').merge(manifest,on=['configuration','horizon'],validate='many_to_one')
    quarter=reporting.metrics(whole,'test_quarter').merge(manifest,on=['configuration','horizon'],validate='many_to_one')
    key=['configuration','period','model_label']
    a=annual.loc[annual.benchmark.eq(MARKET)].set_index(key).rank_ic.sort_index()
    b=references.loc[references.configuration.isin(FROZEN_OPTION1.values())].set_index(key).rank_ic.sort_index()
    pd.testing.assert_series_equal(a,b,check_exact=True)
    return whole,annual,quarter


def percentiles(values):
    return (rankdata(np.asarray(values,float))-.5)/len(values)


def performance(p,annual,quarter):
    pooled, paired, contrasts=[],[],[]
    for (config,benchmark,h),context in p.groupby(['configuration','benchmark','horizon']):
        annual_here=annual.loc[annual.configuration.eq(config)]
        for scope,year in [('annual','test_year'),('quarterly','test_quarter')]:
            for period,run in context.groupby(year):
                wide=reporting.wide(run)
                for l,r in CONTRASTS:
                    cl,cr=ic(wide[l],wide.target),ic(wide[r],wide.target)
                    contrasts.append(dict(configuration=config,benchmark=benchmark,horizon=h,scope=scope,period=str(period),
                                          left=l,right=r,n=len(wide),issuers=wide.gvkey.nunique(),rank_ic_left=cl,
                                          rank_ic_right=cr,incremental_ic=cl-cr))
        periods={y:reporting.wide(year) for y,year in context.groupby('test_year')}
        for year,frame in periods.items():
            paired.extend(reporting.inference([(year,reporting.materialize(frame,MAIN))],MAIN,CONTRASTS,config,str(year)))
        use=[(year,reporting.materialize(periods[year],MAIN)) for year in FULL if year in periods]
        if len(use)==4:
            paired.extend(reporting.inference(use,MAIN,CONTRASTS,config,'2022-2025 equal-year mean'))
        for sample,rows in [('full_years_2022_2025',context.loc[context.test_year.isin(FULL)]),('including_partial_2026',context)]:
            base=rows.loc[rows.model_label.eq('A')].set_index('transcriptid')
            for model,g in rows.loc[rows.model_label.isin(MAIN)].groupby('model_label'):
                m=g.copy()
                m['base_raw']=base.loc[m.transcriptid,'raw_prediction'].to_numpy()
                m['base_adjusted']=base.loc[m.transcriptid,'normalized_prediction'].to_numpy()
                within=m.groupby('test_year')[['normalized_prediction','base_adjusted','actual_car']].transform(percentiles)
                aa=annual_here.loc[annual_here.period.isin(m.test_year.unique())&annual_here.model_label.eq(model)]
                equal=aa.rank_ic.mean(); equal_increment=aa.incremental_ic.mean()
                raw=ic(m.raw_prediction,m.actual_car); raw_a=ic(m.base_raw,m.actual_car)
                ranked=ic(within.normalized_prediction,within.actual_car); ranked_a=ic(within.base_adjusted,within.actual_car)
                pooled.append(dict(configuration=config,benchmark=benchmark,horizon=h,sample=sample,model_label=model,events=len(m),
                    issuers=m.gvkey.nunique(),raw_pooled_ic=raw,raw_pooled_increment=raw-raw_a,within_year_percentile_pooled_ic=ranked,
                    within_year_percentile_pooled_increment=ranked-ranked_a,equal_year_mean_ic=equal,equal_year_mean_increment=equal_increment,
                    event_weighted_annual_ic=np.average(aa.rank_ic,weights=aa.events),
                    event_weighted_annual_increment=np.average(aa.incremental_ic,weights=aa.events)))
    b=pd.DataFrame(paired).merge(p[['configuration','benchmark','horizon']].drop_duplicates(),on='configuration',validate='many_to_one')
    t=pd.DataFrame(contrasts)
    full=t.loc[t.scope.eq('annual')&t.period.isin(map(str,FULL))]
    summary=full.groupby(['configuration','benchmark','horizon','left','right'],as_index=False).agg(
        years=('period','size'),event_years=('n','sum'),mean_incremental_ic=('incremental_ic','mean'),
        median_incremental_ic=('incremental_ic','median'),positive_years=('incremental_ic',lambda v:(v>1e-12).sum()),
        negative_years=('incremental_ic',lambda v:(v< -1e-12).sum()),zero_years=('incremental_ic',lambda v:(v.abs()<=1e-12).sum()))
    return pd.DataFrame(pooled),b,t,summary


def model_outputs(p,annual,quarter):
    pooled,intervals,contrasts,summary=performance(p,annual,quarter)
    names={'annual_model_metrics':annual,'quarterly_model_metrics':quarter,'pooled_oos_metrics':pooled,
           'paired_ic_intervals':intervals,'annual_and_quarterly_contrasts':contrasts,'equal_year_mean_ic_increments':summary}
    selection=[]; strategies=[]; features=[]; stability=[]
    for bench,folder in [(MARKET,FROZEN_RUN),(INDEX,MODELS)]:
        path=folder/'annual_selection_history.csv'
        if not path.exists():
            continue
        s=reporting.read(folder,'annual_selection_history')
        d=reporting.read(folder,'cv_winner_runnerup_gaps')
        if bench==MARKET:
            s=s.loc[s.window.eq('Rolling 5Y')];d=d.loc[d.window.eq('Rolling 5Y')]
        _,e,st,f,frequency=reporting.diagnostics(s,d)
        selection.append(s.assign(benchmark=bench)); strategies.append(st.assign(benchmark=bench))
        stability.append(e.assign(benchmark=bench));features.append(f.assign(benchmark=bench))
    names.update(two_benchmark_selection_history=pd.concat(selection,ignore_index=True),
                 estimator_stability=pd.concat(stability,ignore_index=True),selected_features_by_year=pd.concat(features,ignore_index=True),
                 strategy_stability=pd.concat(strategies,ignore_index=True))
    for key,frame in names.items():
        p2c.csv(MODELS/f'{key}.csv',frame)
    print(f'Model-stage reconciliation complete: {len(annual)} annual rows; {len(quarter)} quarterly rows; {len(intervals)} interval rows.',flush=True)
    return pooled,intervals,contrasts,summary


def coefficient_tables():
    market,sector,cuts=inputs()
    rows=[]
    for bench,g in [(MARKET,market),(INDEX,sector)]:
        for horizon in HORIZONS:
            field=f'car_2_{horizon}'
            for year in [*FULL,2026]:
                q=pd.Period(f'{year}Q1',freq='Q')
                cut=cuts[q]
                train,_=p2c.history(g,'Rolling 5Y',q.start_time,cut,horizon)
                period=Design(train,train[list(p2c.FIELDS)],p2c.FIELDS,train[field])
                for scope,fields in [('Controls',p2c.CONTROLS),('LM9',(*p2c.CONTROLS,*p2c.LM)),('FinBERT13',(*p2c.CONTROLS,*p2c.FB))]:
                    x=sm.add_constant(period.train[:,period.columns(fields)],has_constant='add')
                    rank=np.linalg.matrix_rank(x)
                    common=dict(benchmark=bench,horizon=horizon,selection_year=year,fit_cutoff=cut,window='Rolling 5Y',specification=scope,
                                observations=len(x),issuers=train.gvkey.nunique(),max_maturity=train[f'mature_{horizon}'].max(),
                                design_rank=rank,number_of_columns=x.shape[1],condition_number=np.linalg.cond(x))
                    fit=sm.OLS(train[field].to_numpy()*1e4,x).fit(cov_type='cluster',cov_kwds={'groups':train.gvkey,'use_correction':True},use_t=True)
                    bounds=np.asarray(fit.conf_int(alpha=.05))
                    p_values=np.asarray(fit.pvalues)[1:]
                    valid=rank==x.shape[1] and np.isfinite(p_values).all()
                    corrected=multipletests(p_values,method='fdr_bh')[1] if valid else np.full(len(fields),np.nan)
                    for i,(f,padjusted) in enumerate(zip(fields,corrected),1):
                        rows.append(dict(**common,feature=f,feature_family='Controls' if f in p2c.CONTROLS else scope,
                            coefficient_bp=float(fit.params[i]) if valid else np.nan,cluster_se_bp=float(fit.bse[i]) if valid else np.nan,
                            t_statistic=float(fit.tvalues[i]) if valid else np.nan,p_value=p_values[i-1] if valid else np.nan,
                            fdr_bh_within_fit=padjusted,lower_bp=bounds[i,0] if valid else np.nan,upper_bp=bounds[i,1] if valid else np.nan,
                            status='estimated' if valid else 'rank deficient or undefined inference'))
    c=pd.DataFrame(rows)
    sign=c.groupby(['benchmark','horizon','specification','feature_family','feature'],as_index=False).agg(
        fits=('coefficient_bp','count'),sign_positive=('coefficient_bp',lambda v:v.gt(0).sum()),
        sign_negative=('coefficient_bp',lambda v:v.lt(0).sum()),sign_zero=('coefficient_bp',lambda v:v.eq(0).sum()),
        median_coefficient_bp=('coefficient_bp','median'),nominal_p_under_05=('p_value',lambda v:v.lt(.05).sum()),
        fdr_under_05=('fdr_bh_within_fit',lambda v:v.lt(.05).sum()))
    return c,sign


def rank_groups(raw):
    edges=np.quantile(raw,[0,.2,.4,.6,.8,1])
    if np.unique(edges).size!=6:
        return None
    groups=np.searchsorted(edges[1:-1],raw,side='left')
    return groups if np.unique(groups).size==5 else None


def quintiles(pred):
    records,summary,own=[],[],[]
    for (config,bench,h,model),g in pred.loc[pred.model_label.isin(MAIN)].groupby(['configuration','benchmark','horizon','model_label']):
        tags=dict(configuration=config,benchmark=bench,horizon=h,model_label=model, model_family=g.model_family.iloc[0])
        samples=[('annual',str(y),a) for y,a in g.groupby('test_year')]
        samples.extend(('quarterly',str(q),a) for q,a in g.groupby('test_quarter'))
        samples.extend([('pooled','2022-2025',g.loc[g.test_year.isin(FULL)]),('pooled','2022-2026 partial',g)])
        for scope,key,a in samples:
            count,issuers=len(a),a.gvkey.nunique()
            min_n,min_f=(25,15) if scope=='quarterly' else (50,20)
            value=a.groupby('test_year').normalized_prediction.transform(percentiles) if scope=='pooled' else a.normalized_prediction
            ids=rank_groups(value.to_numpy(float)) if count>=min_n and issuers>=min_f else None
            status='available' if ids is not None else 'insufficient sample or score groups'
            if ids is None:
                summary.append(dict(**tags,scope=scope,period=key,events=count,issuers=issuers,status=status))
                continue
            out=a[['transcriptid','keydevid','permno','gvkey','call_date','test_year','test_quarter','actual_car']].assign(
                **tags,scope=scope,period=key,quintile=ids+1,quintile_sort_score=value.to_numpy())
            own.append(out)
            metrics=out.groupby('quintile').agg(events=('actual_car','size'),issuers=('gvkey','nunique'),
                                               mean_car=('actual_car','mean'),median_car=('actual_car','median')).reset_index()
            metrics['mean_car_bp']=metrics.mean_car*1e4
            means=metrics.mean_car.to_numpy()
            direction=np.diff(means)
            trend='increasing' if (direction>0).all() else 'decreasing' if (direction<0).all() else 'mixed'
            summary.append(dict(**tags,scope=scope,period=key,events=count,issuers=issuers,status=status,monotonicity=trend,
                                q5_minus_q1_bp=1e4*(means[-1]-means[0]),rank_ic=ic(value,a.actual_car)))
            records.append(metrics.assign(**tags,scope=scope,period=key))
    bins,local=pd.concat(records,ignore_index=True),pd.concat(own,ignore_index=True)
    summaries=pd.DataFrame(summary)
    key=['configuration','model_label','scope','period','quintile']
    weights=local.groupby(key).actual_car.mean().sort_index()
    pd.testing.assert_series_equal(weights,bins.set_index(key).mean_car.sort_index(),check_names=False,check_exact=True)
    wide=weights.unstack('quintile')
    qualified=summaries.loc[summaries.status.eq('available')].set_index(key[:-1]).sort_index()
    np.testing.assert_array_equal((wide[5]-wide[1])*1e4,qualified.q5_minus_q1_bp)
    p2c.require(not local.duplicated([*key[:-1],'transcriptid']).any(),'Quintile duplicate event')
    return bins,summaries,local


def spread_value(raw,target):
    groups=rank_groups(raw)
    return (target[groups==4].mean()-target[groups==0].mean())*1e4 if groups is not None else np.nan


def quintile_bootstrap(pred):
    p=pred.loc[pred.model_label.isin(['A','C'])]
    keys=['transcriptid','gvkey','call_date','test_year','test_quarter']
    result=[]
    for (config,bench,h),subset in p.groupby(['configuration','benchmark','horizon']):
        wide=subset.pivot(index=keys,columns='model_label',values='normalized_prediction')
        wide['actual_car']=subset.loc[subset.model_label.eq('A')].set_index(keys).actual_car
        wide=wide.reset_index()
        year_samples=dict(list(wide.groupby('test_year')))
        period_specs=[('annual',str(y),[(y,g)]) for y,g in year_samples.items()]
        period_specs.extend(('quarterly',str(q),[(g.test_year.iloc[0],g)]) for q,g in wide.groupby('test_quarter'))
        period_specs.append(('equal_year','2022-2025',[(y,year_samples[y]) for y in FULL]))
        for scope,period,frames in period_specs:
            arrays=[(g.A.to_numpy(),g.C.to_numpy(),g.actual_car.to_numpy()) for _,g in frames]
            prep=[reporting.samples(x) for x in frames]
            firms=sorted(set().union(*(set(q[0]) for q in prep)))
            observed=np.mean([spread_value(c,y)-spread_value(a,y) for a,c,y in arrays])
            for method in ('issuer_cluster','two_month_moving_block'):
                supported=all(len(g)>=50 and len(p[0])>=30 and (method=='issuer_cluster' or (scope!='quarterly' and p[2]>=5))
                              for (_,g),p in zip(frames,prep))
                draws=[]
                rng=np.random.default_rng(SEED)
                for _ in range(999 if supported else 0):
                    shared=rng.choice(firms,size=len(firms),replace=True) if method=='issuer_cluster' else []
                    per=[]
                    for (a,c,y),(index,months,_) in zip(arrays,prep):
                        if method=='issuer_cluster':
                            pool=[index[k] for k in shared if k in index]
                        else:
                            starts=rng.integers(0,len(months)-1,size=(len(months)+1)//2)
                            pool=[months[j] for j in np.column_stack((starts,starts+1)).ravel()]
                        rows=np.concatenate(pool) if pool else np.array([],dtype='int64')
                        per.append(spread_value(c[rows],y[rows])-spread_value(a[rows],y[rows]) if len(rows)>=25 else np.nan)
                    stat=np.mean(per)
                    if np.isfinite(stat):
                        draws.append(stat)
                low,high=np.quantile(draws,[.025,.975]) if len(draws)>=950 else (np.nan,np.nan)
                result.append(dict(configuration=config,benchmark=bench,horizon=h,scope=scope,period=period,method=method,
                                   events=sum(len(y) for _,_,y in arrays),issuer_clusters=len(firms),min_occupied_blocks=min(x[2] for x in prep),
                                   seed=SEED,requested_draws=999,valid_draws=len(draws),confidence=.95,
                                   contrast='C minus A in Q5−Q1',point_bp=observed,lower_bp=low,upper_bp=high,
                                   available=bool(np.isfinite(low)),estimand=f'{scope}; quintile cutpoints recomputed in each resample'))
    return pd.DataFrame(result)


def coefficient_chart(path,title,group,value,uncertainty=False):
    from html import escape

    fields=list(group.feature.unique())
    data=[(i,row) for i,f in enumerate(fields) for row in group.loc[group.feature.eq(f)].itertuples(index=False)]
    delivered=[getattr(row,value) for _,row in data]
    if uncertainty:
        delivered.extend(getattr(row,c) for _,row in data for c in ('lower_bp','upper_bp'))
    extent=max(1,max(abs(v) for v in delivered if np.isfinite(v))*1.13)
    left,right,y0,dy=300,1015,123,37
    width,height=1060,y0+len(fields)*dy+65
    x=lambda y:left+(y+extent)/(2*extent)*(right-left)
    palette={MARKET:'#0f6178',INDEX:'#945532'}
    lines=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
           f'<rect width="{width}" height="{height}" fill="#f8fafb"/>',
           '<g font-family="Inter, Arial, sans-serif" fill="#193349">',f'<text x="30" y="38" font-size="24" font-weight="700">{escape(title)}</text>',
           '<text x="30" y="68" font-size="14">Training before the 2026 annual cutoff | Raw CAR[+2,+20] | GVKEY clustering</text>']
    for i,(bench,color) in enumerate(palette.items()):
        lines.append(f'<circle cx="{42+225*i}" cy="95" r="5" fill="{color}"/><text x="{53+225*i}" y="100" font-size="13">{escape(NAMES[bench])}</text>')
    for v in np.linspace(-extent,extent,5):
        lines.append(f'<path d="M{x(v):.2f},{y0-8} V{height-33}" stroke="{("#8195a5" if abs(v)<1e-9 else "#d9e4eb")}"/><text x="{x(v):.2f}" y="{height-12}" text-anchor="middle" font-size="13">{v:.2f}</text>')
    for i,f in enumerate(fields):
        lines.append(f'<text x="285" y="{y0+i*dy+15}" text-anchor="end" font-size="13">{escape(f)}</text>')
    for i,row in data:
        center=y0+i*dy+(7 if row.benchmark==MARKET else 20)
        val=getattr(row,value)
        if not np.isfinite(val):
            continue
        color=palette[row.benchmark]
        if uncertainty:
            lines.append(f'<path d="M{x(row.lower_bp):.2f},{center} H{x(row.upper_bp):.2f}" stroke="{color}" stroke-width="2"/>')
        lines.append(f'<circle cx="{x(val):.2f}" cy="{center}" r="4.5" fill="{color}"><title>{escape(row.feature)}: {val:.9g}</title></circle>')
    path.write_text('\n'.join([*lines,'</g></svg>'])+'\n',encoding='utf8')


def figures(out,coeff,quint,spread):
    dest=out/'figures'
    dest.mkdir()
    c=coeff.loc[coeff.horizon.eq(20)&coeff.selection_year.eq(2026)]
    for name in ('LM9','FinBERT13','Controls'):
        z=c.loc[c.specification.eq(name)&c.feature_family.eq(name)]
        coefficient_chart(dest/f'{name.lower()}_coefficients.svg',f'{name} coefficients and issuer-clustered 95% intervals',z,'coefficient_bp',True)
        coefficient_chart(dest/f'{name.lower()}_t_statistics.svg',f'{name} issuer-clustered t statistics',z,'t_statistic')
    for benchmark,g in quint.loc[quint.horizon.eq(20)&quint.scope.eq('annual')&quint.model_label.isin(['A','B','C'])].groupby('benchmark'):
        for year in [*FULL,2026]:
            frame=g.loc[g.period.eq(str(year))].pivot(index='quintile',columns='model_label',values='mean_car_bp')
            tag='sp500' if benchmark==MARKET else 'healthcare'
            reporting.chart(dest/f'{tag}_quintiles_{year}.svg',f'{NAMES[benchmark]} prediction quintiles | {year}{" partial" if year==2026 else ""}',
                            'Average realized CAR[+2,+20], basis points | Matched events',list(frame.index),['A','B','C'],frame[['A','B','C']].to_numpy())
        q=spread.loc[spread.benchmark.eq(benchmark)&spread.horizon.eq(20)&spread.scope.eq('quarterly')&spread.model_label.isin(['A','C'])]
        q=q.pivot(index='period',columns='model_label',values='q5_minus_q1_bp')
        reporting.chart(dest/f'{tag}_quarterly_quintile_spreads.svg',f'{NAMES[benchmark]} quarterly Q5−Q1',
                        'Basis points | 2026 ends after Q2 | Event-level diagnostic',list(q.index),['A','C'],q[['A','C']].to_numpy())

    daily=pd.read_csv(BENCHMARK/'daily_benchmark_comparison.csv',parse_dates=['date'])
    v=daily.verified_minus_legacy_bp.to_numpy()
    scale=max(np.max(np.abs(v)),1.)
    x=np.linspace(78,1035,len(v)); y=274-180*v/scale
    trace=' '.join(f'{a:.2f},{b:.2f}' for a,b in zip(x,y))
    ticks=[f'<text x="{a:.2f}" y="480" text-anchor="middle" font-size="12">{date}</text>'
           for a,date in [(x[0],'2010'),*[(x[np.flatnonzero(daily.date.dt.year.eq(k))[0]],str(k)) for k in (2013,2016,2019,2022)],(x[-1],'2026 partial')]]
    axes=[f'<text x="65" y="{y+4:.2f}" text-anchor="end" font-size="12">{lab:.0f}</text>'
          for lab,y in [(scale,94),(0,274),(-scale,454)]]
    (dest/'daily_verified_minus_legacy_trace.svg').write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="520" viewBox="0 0 1080 520"><rect width="1080" height="520" fill="#f8fafb"/>'
        '<g font-family="Inter, Arial, sans-serif" fill="#17374b"><text x="34" y="43" font-size="24" font-weight="700">Verified minus legacy Healthcare benchmark</text>'
        '<text x="34" y="67" font-size="14">Daily differences, basis points | 4,147 trading sessions</text>'
        '<path d="M78,274 H1035" stroke="#8195a5"/>'+''.join(ticks+axes)+
        f'<polyline points="{trace}" stroke="#0d5b76" stroke-width="1" fill="none"/></g></svg>\n',encoding='utf8')


def table(head,rows):
    return reporting.markdown(head,rows)


def dec(x):
    return f'{x:+.4f}' if np.isfinite(x) else '—'


def render(annual,pooled,intervals,contrasts,summary,coeff,sign,spread,qcf):
    validation=json.loads((BENCHMARK/'validation.json').read_text(encoding='utf8'))
    have=annual.benchmark.unique()
    def save(where,name,body):
        with (where/name).open('x',encoding='utf8') as stream:
            stream.write(body)
    annual_tables=[]
    for bench in have:
        for h in HORIZONS:
            d=annual.loc[annual.horizon.eq(h)&annual.benchmark.eq(bench)&annual.model_label.isin(MAIN)]
            if d.empty:
                continue
            a=d.loc[d.model_label.eq('A')].set_index('period')
            w=d.pivot(index='period',columns='model_label',values='rank_ic')
            inc=d.pivot(index='period',columns='model_label',values='incremental_ic')
            annual_tables.append(f'## {NAMES[bench]} | +2 to +{h}\n\n'+table(['Test year','Calls','Issuers',*MAIN],[
                (str(year)+(' partial' if year==2026 else ''),int(a.at[year,'events']),int(a.at[year,'issuers']),
                 *[dec(w.at[year,m]) for m in MAIN]) for year in w.index])+'\n\n'+
                table(['Test year',*[m+' − A' for m in MAIN[1:]],'C − B','D1 − C','D2 − C','D3 − C'],[
                    (str(year)+(' partial' if year==2026 else ''),*[dec(inc.at[year,m]) for m in MAIN[1:]],
                     dec(w.at[year,'C']-w.at[year,'B']),*[dec(w.at[year,x]-w.at[year,'C']) for x in ('D1','D2','D3')]) for year in w.index]))
    ss=intervals.loc[intervals.period.eq('2022-2025 equal-year mean')&intervals.horizon.eq(20)&intervals.method.eq('issuer_cluster')]
    primary_contrasts=summary.loc[summary.horizon.eq(20)].merge(ss[['configuration','left','right','lower','upper']],
                                                                on=['configuration','left','right'],validate='one_to_one')
    summary_table=table(['Benchmark','Contrast','Mean Δ IC','Median','Positive years','Issuer 95% CI'],[
        (NAMES[r.benchmark],f'{r.left} − {r.right}',dec(r.mean_incremental_ic),dec(r.median_incremental_ic),r.positive_years,
         f'[{dec(r.lower)}, {dec(r.upper)}]') for r in primary_contrasts.itertuples()])
    pp=pooled.loc[pooled['sample'].eq('full_years_2022_2025')&pooled.horizon.eq(20)]
    pooled_table=table(['Benchmark','Model','Raw pooled IC','Within-year percentile pooled IC','Equal-year IC','Event-weighted annual IC'],[
        (NAMES[r.benchmark],r.model_label,dec(r.raw_pooled_ic),dec(r.within_year_percentile_pooled_ic),
         dec(r.equal_year_mean_ic),dec(r.event_weighted_annual_ic)) for r in pp.itertuples()])
    model_notes='''The primary comparison is C−A using equal-year mean annual Spearman Rank IC over 2022–2025. The raw pooled statistic ranks all saved raw scores together and is sensitive to refit rank scales. The normalized pooled statistic pools within-year percentiles of both the Phase 2C adjusted score and the realized target. Event-weighted annual IC averages annual ICs by counts. These are distinct estimands. Partial 2026 is reported separately. D1 is the joint raw reference; D2 and D3 are interaction and equal-weight ensemble sub-strategies of D.

Model strategies and features are selected on three earlier validation years, with maturity purging. Only historically mature labels enter quarterly refits. The candidate search, feature definitions and all sixteen control columns are inherited from Phase 2C. Option 1 is the unchanged saved Rolling 5Y quarterly forecasting run. Option 2 differs in the benchmark subtracted from final CAR, with the same event and target-window support. The static Healthcare series is a benchmark/label reference. The conditional issuer and time-block intervals overlap in events and are pointwise.'''
    bodies='\n\n'.join(annual_tables)
    save(MODELS,'two_benchmark_model_comparison.md',f'''# Two-benchmark Healthcare model comparison

{model_notes}

{bodies}

## Complete-year contrasts | +2 to +20

{summary_table}

## Overall OOS estimands | 2022–2025, +2 to +20

{pooled_table}

[Saved verified-Healthcare predictions](oos_predictions.csv) · [Frozen Option 1 predictions](../phase2c_quarterly_models_v2/oos_predictions.csv) · [Annual models](annual_model_metrics.csv) · [Quarterly models](quarterly_model_metrics.csv) · [Paired Rank IC intervals](paired_ic_intervals.csv) · [Selection history](two_benchmark_selection_history.csv)
''')
    qt=spread.loc[spread.scope.eq('annual')&spread.horizon.eq(20)&spread.model_label.isin(['A','B','C'])]
    qwide=qt.pivot(index=['benchmark','period'],columns='model_label',values='q5_minus_q1_bp')
    qannual=table(['Benchmark','Year','A Q5−Q1 bp','B Q5−Q1 bp','C Q5−Q1 bp','C−A bp'],[
        (NAMES[b],y+(' partial' if y=='2026' else ''),*[f'{row[x]:+.2f}' for x in ('A','B','C')],f'{row.C-row.A:+.2f}')
        for (b,y),row in qwide.iterrows()])
    pair=qcf.loc[qcf.scope.eq('equal_year')&qcf.method.eq('issuer_cluster')&qcf.horizon.eq(20)]
    qpair=table(['Benchmark','C minus A mean spread bp','Issuer 95% CI'],[
        (NAMES[r.benchmark],f'{r.point_bp:+.2f}',f'[{r.lower_bp:+.2f}, {r.upper_bp:+.2f}]') for r in pair.itertuples()])
    by_types=sign.loc[sign.horizon.eq(20)&sign.feature_family.isin(['LM9','FinBERT13'])].copy()
    by_types['stable_sign']=by_types[['sign_positive','sign_negative']].max(axis=1).eq(5)
    by_types['all_nominal']=by_types.nominal_p_under_05.eq(5)
    by_types['all_fdr']=by_types.fdr_under_05.eq(5)
    detail=by_types.groupby(['benchmark','feature_family']).agg(features=('feature','size'),stable=('stable_sign','sum'),
                                                               all_nominal=('all_nominal','sum'),all_fdr=('all_fdr','sum'))
    coefficient_summary=table(['Benchmark','Feature block','Features','Same sign all 5 fits','Nominal p<.05 all 5','Within-fit BH q<.05 all 5'],[
        (NAMES[b],f,*map(int,row)) for (b,f),row in detail.iterrows()])
    connecting=qt.loc[qt.period.isin(map(str,FULL))].groupby('benchmark').apply(
        lambda z:ic(z.rank_ic,z.q5_minus_q1_bp),include_groups=False)
    agreement=', '.join(f'{NAMES[k]} {dec(v)}' for k,v in connecting.items())
    comparisons=[]
    full_long=primary_contrasts.set_index(['benchmark','left','right'])
    short=summary.loc[summary.horizon.eq(5)].set_index(['benchmark','left','right'])
    for bench in have:
        bb=full_long.loc[(bench,'B','A')]
        cc=full_long.loc[(bench,'C','A')]
        large=full_long.loc[(bench,'C*','A')]
        joint=full_long.loc[(bench,'D1','C')]
        comparisons.append(f'- **{NAMES[bench]}.** B−A {dec(bb.mean_incremental_ic)}, C−A {dec(cc.mean_incremental_ic)}, '
                           f'C*−A {dec(large.mean_incremental_ic)} with issuer interval [{dec(large.lower)}, {dec(large.upper)}], '
                           f'D1−C {dec(joint.mean_incremental_ic)}. Short-horizon C−A {dec(short.at[(bench,"C","A"),"mean_incremental_ic"])}.')
    conclusion='\n'.join(comparisons)
    decision='''The evidence does not support a generalizable standalone linguistic factor yet. Standard C has a positive long-horizon average on both benchmarks, with intervals that include zero, and loses its mean advantage on the short verified-Healthcare horizon. The full FinBERT block is directionally more consistent at the long horizon; its verified-Healthcare issuer interval clears zero, while the time-block interval includes it. Advanced variants do not show repeatable gains. C's average Q5−Q1 increment versus A is slightly negative under both long-horizon benchmarks, with wide paired intervals. Some feature signs recur, but no linguistic coefficient is nominally significant in all five historical fits.'''
    save(OUT,'feature_and_quintile_diagnostics.md',f'''# Feature significance and prediction quintiles

## Explanatory coefficients

Estimate three prespecified OLS models on each annual Rolling 5Y training sample. The dependent variable is **raw CAR in basis points**. After the existing fit-only transformations, a coefficient gives the conditional change in CAR per training standard deviation. GVKEY-clustered standard errors use the finite-sample correction and t inference. Benjamini–Hochberg is applied within each fit across displayed slope tests. It does not control multiplicity across horizons, years, or the two benchmarks. Successive training windows overlap. Neither nominal significance nor sign repetition establishes OOS importance or a causal effect.

{coefficient_summary}

## Realized CAR by prediction quintile | +2 to +20

{qannual}

{qpair}

Each sort keeps score ties together at prespecified equal-frequency cutpoints. Annual and pooled samples require 50 events and 20 issuers; quarterly diagnostics require 25 and 15. The pooled sort uses within-year score midrank percentiles and still summarizes realized CAR. C–A bootstrap differences resample matched event indices and recalculate quintile cutpoints within each draw. Issuer draws are shared across full years for equal-year averages, while noncircular two-month blocks are drawn within each year. Partial 2026 and quarterly samples cannot supply five time blocks.

Across the twelve complete-year A/B/C model-year points per benchmark, descriptive Spearman association between annual IC and Q5−Q1 is {agreement}. Models share events and these points are dependent. A Q5−Q1 difference is an event-level CAR diagnostic. No portfolio returns, transaction costs, Sharpe ratios or tradable alpha are inferred.

[Coefficients, SEs and intervals](feature_significance.csv) · [Sign stability](feature_sign_stability.csv) · [Quintile events](quintile_membership_local.csv) · [Quintile CAR](annual_quintile_car.csv) · [Quintile figures](figures/) · [Paired Q5−Q1 intervals](paired_q5_q1_intervals.csv)
''')
    compatibility='\n'.join(f'- {NAMES[r.benchmark]} {r.left}−{r.right} mean {dec(r.mean_incremental_ic)}, issuer interval [{dec(r.lower)}, {dec(r.upper)}].'
                           for r in primary_contrasts.loc[primary_contrasts.left.eq('C')&primary_contrasts.right.eq('A')].itertuples())
    save(OUT,'executive_summary.md',f'''# Phase 2F | Healthcare linguistic alpha

The verified-constituent Healthcare benchmark passed the numerical proxy gate for {validation['sessions']:,} dates. It excludes {validation['excluded_unresolved']:,} unresolved security-days and {validation['excluded_confirmed_market_gaps']} confirmed observations with no usable return or prior cap. This is a coverage-limited research benchmark. The Phase 2E potential weight scenario still has a 2.25% median. Legacy results remain available and unchanged.

## Prespecified OOS contrast | 2022–2025, CAR[+2,+20]

{compatibility}

## Paired C versus A quintile-spread comparison

{qpair}

## What survived benchmark and horizon changes

{conclusion}

{decision}

Read the [two-benchmark results](../phase2f_option2_models_v1/two_benchmark_model_comparison.md), [coefficient and quintile diagnostics](feature_and_quintile_diagnostics.md), and [factor readiness](systematic_factor_readiness.md) together. 2026 is partial, through the available June 30 CRSP cut.
''')
    save(OUT,'systematic_factor_readiness.md',f'''# Systematic factor readiness

The evidence is retrospective. An investment factor needs stable incremental ranking and economically meaningful return separation across periods and benchmarks. Compare the fixed primary C−A estimate with the full block, the separate LM estimates, and the issuer and time-block intervals. D1–D3 answer distinct complementarity questions; they are retained as predeclared diagnostics rather than chosen on test performance.

{decision}

{compatibility}

{qpair}

Rank IC and quintile spreads answer different questions. A better rank score does not establish a tradeable return spread. Coefficient inference documents conditional direction in historical fits, while prediction quintile results use held-out scores. The return labels have partial 2026 coverage, repeated issuers and overlap. Unresolved historical GICS may affect industry adjustments. Transcript archive versions and FinBERT processing times cannot establish what was available at the historical trade signal. The Day +2 close-to-close label already starts at the Day +1 close.

Before a portfolio backtest, freeze a simple construction and hold out a genuinely untouched prospective period. Record observable transcript and feature-processing timestamps and use an executable next quote or auction entry. Specify holding and exits, security-level weights across overlapping earnings windows, daily rebalance cadence, market and sector risk limits, gross and net exposure, borrow, liquidity, transaction costs and turnover. Use position-level returns, enforce issuer concentration and capacity, and distinguish gross from net P&L. This phase evaluates a research signal and does not establish live-trading readiness.
''')
    save(OUT,'technical_validation_report.md',f'''# Technical validation

- Benchmark passed the independent Phase 1 and Phase 2E security-day and weight checks. All included weights are on the prior CRSP trading session, positive and normalize to one. The exact GICS and missing-return rules are in [index methodology](../phase2f_verified_benchmark_v1/index_methodology_and_validation.md).
- Replayed frozen market CAR to maximum error {validation['maximum_market_car_replay_error']:.3g}. Matched {validation['legacy_frozen_checks']:,} archived legacy Healthcare labels. Day 0, signal, stock-session support and maturity are unchanged. The IS and OOS control set, including the frozen Early CAR, is the same for both benchmarks.
- Option 1 annual Rank IC is reproduced exactly from its saved original predictions. The comparisons share event keys within a horizon. Annual/quarterly Rank IC uses raw realized CAR and the train-count-adjusted forecasts.
- OLS uses training-only transforms and raw CAR in basis points. Inference clusters on GVKEY, includes a finite-sample correction and reports effective sample sizes and design rank.
- Every saved quintile and spread was independently recomputed from the saved event allocation. The primary paired statistics use issuer and two-month block inference with 999 draws, seed {SEED}. Partial 2026 has insufficient temporal blocks.
- Model inference and preprocessing inherit the Phase 2C protocol. Existing source and frozen outputs were preserved, with information hashes in the local Option 2 experiment manifest. No publication occurred.

Code: [benchmark](../../../scripts/healthcare_phase2f_benchmark.py), [walk-forward fits](../../../scripts/healthcare_phase2f_models.py), [diagnostics](../../../scripts/healthcare_phase2f_diagnostics.py).
''')


def main():
    import argparse

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--render-only',action='store_true',help='Create missing reports from completed tables without re-estimation')
    if parser.parse_args().render_only:
        render(*(reporting.read(MODELS,name) for name in ('annual_model_metrics','pooled_oos_metrics','paired_ic_intervals',
                'annual_and_quarterly_contrasts','equal_year_mean_ic_increments')),
               *(reporting.read(OUT,name) for name in ('feature_significance','feature_sign_stability','quintile_q5_q1_summary',
                                                       'paired_q5_q1_intervals')))
        print('Five reports rendered from saved Phase 2F tables.',flush=True)
        return
    p2c.require(not OUT.exists(),'Use a new Phase 2F diagnostic directory')
    p,annual,quarter=populations()
    pooled,intervals,contrasts,summary=model_outputs(p,annual,quarter)
    coeff,sign=coefficient_tables()
    bins,spread,local=quintiles(p)
    paired=quintile_bootstrap(p)
    fresh_directory(OUT)
    for name,frame in [('feature_significance',coeff),('feature_sign_stability',sign),
                       ('annual_quintile_car',bins.loc[bins.scope.eq('annual')]),('quarterly_quintile_car',bins.loc[bins.scope.eq('quarterly')]),
                       ('pooled_quintile_car',bins.loc[bins.scope.eq('pooled')]),('quintile_q5_q1_summary',spread),
                       ('quintile_membership_local',local),('paired_q5_q1_intervals',paired)]:
        p2c.csv(OUT/f'{name}.csv',frame)
    figures(OUT,coeff,bins,spread)
    render(annual,pooled,intervals,contrasts,summary,coeff,sign,spread,paired)
    print(f'Diagnostics: {len(coeff)} coefficients, {len(bins)} quintiles, {len(paired)} paired spread interval records.',flush=True)


if __name__=='__main__':
    main()
