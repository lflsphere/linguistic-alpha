"""Build the coverage-limited Healthcare index and matched target comparisons."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import healthcare_phase2c as phase2c
from healthcare_phase2c_report import chart, markdown
from healthcare_pit_gics import calendar_and_members
from healthcare_research import fresh_directory
from linguistic_alpha.data.historical_gics import classify_gics, effective_matches, gvkey_strings


ROOT, HERE = phase2c.ROOT, phase2c.HERE
RAW, TEAM = ROOT/'data/raw', ROOT/'data/team_pit/sp500_pit'
OUT = HERE/'phase2f_verified_benchmark_v1'
AUDIT = HERE/'healthcare_benchmark_audit_v1'
PHASE = HERE/'phase1_pit/benchmark_coverage.csv'
LEGACY = ROOT/'outputs/healthcare_original_pierre_replication/earnings_health'
EXT = ROOT/'outputs/healthcare_extended_oos'
FROZEN = ROOT/'outputs/healthcare_window_horizon_comparison/matched_predictions_local.csv'
INDEX = 'healthcare_pit_verified_constituents'
MARKET, OLD = 'sp500_sprtrn', 'healthcare_legacy_static'


def daily_stock(year, modern):
    path = (TEAM/f'crsp_dsf_v2_{year}.parquet') if modern else (RAW/f'crsp_dsf_{year}.parquet')
    columns = {'dlycaldt':'date','dlyret':'ret','dlyprc':'prc','shrout':'shares','dlycap':'vendor_cap',
               'dlydelflg':'ciz_delist_flag','dlyretmissflg':'ciz_missing_flag'} if modern else {
                   'date':'date','ret':'ret','prc':'prc','shrout':'shares'}
    data = pd.read_parquet(path,columns=['permno',*columns]).rename(columns=columns)
    data['date'] = pd.to_datetime(data.date).astype('datetime64[ns]')
    data['source'] = path.relative_to(ROOT).as_posix()
    computed = (data.prc.astype(float).abs()*data.shares.astype(float)).where(data.shares.gt(0))
    cap = data.vendor_cap.astype(float) if modern else computed
    data['cap_method'] = np.where(cap.gt(0),'CRSP DlyCap' if modern else 'abs(PRC) × SHROUT',
                                  np.where(computed.gt(0),'abs(DlyPrc) × SHROUT','unavailable'))
    data['cap_thousands'] = cap.where(cap.gt(0)).combine_first(computed.where(computed.gt(0)))
    data['ret'] = data.ret.astype(float)
    phase2c.require(not data.duplicated(['permno','date']).any() and np.isfinite(data.ret.dropna()).all()
                    and data.ret.dropna().ge(-1).all(),f'Bad stock source {path}')
    return data


def classify_members(days, memberships, links, gics, audit):
    start, stop = days.searchsorted(memberships.start), days.searchsorted(memberships.ending,side='right')
    base = pd.DataFrame(((p,dt) for p,i,j in zip(memberships.permno,start,stop) for dt in days[i:j]),
                        columns=['permno','date']).drop_duplicates().reset_index(drop=True)
    effective = effective_matches(base,links,'permno','date','linkdt','linkenddt')[['_row','gvkey']].drop_duplicates()
    single = effective.loc[~effective._row.duplicated(keep=False)].set_index('_row').gvkey.reindex(base.index)
    base['gvkey'] = single
    codes = classify_gics(base,gics,date='date')
    base['gsector'] = codes.pit_gsector
    base['gics_source'] = codes.gics_source
    base['effective_gics_start'] = codes.pit_indfrom
    base['effective_gics_through'] = codes.pit_indthru
    unknown = base.loc[base.gsector.isna(),['date','permno']].set_index(['date','permno']).index
    earlier = audit.loc[audit.date.isin(days)].set_index(['date','permno'])
    phase2c.require(unknown.is_unique and earlier.index.is_unique and set(unknown)==set(earlier.index),
                    'Phase 2E original unmatched constituent keys drifted')
    phase2c.require(not earlier.historical_gsector.eq('35').any(),'Phase 2E sector-35 rescue needs explicit integration')
    # Phase 2E found new dated non-Healthcare matches, with zero sector-35 additions.
    # Rows whose sector remained unresolved are returned separately from the verified basket.
    later = earlier.loc[earlier.still_unknown].reset_index()
    verified = base.loc[base.gsector.eq('35').fillna(False)].copy()
    phase2c.require(verified.effective_gics_start.le(verified.date).all() and
                    (verified.effective_gics_through.isna()|verified.date.le(verified.effective_gics_through)).all(),
                    'Ineligible GICS spell')
    return verified,later,base.groupby('date').size(),len(unknown)


def price_basket(basket, stock, prior, preceding, delist, modern):
    b = basket.copy()
    b['previous_session'] = b.date.map(preceding)
    present = pd.concat([prior,stock],ignore_index=True)
    lag = present[['permno','date','cap_thousands','cap_method','source']].rename(columns={
        'date':'previous_session','cap_thousands':'previous_cap_usd_thousands','cap_method':'previous_cap_method','source':'previous_cap_source'})
    b = b.merge(lag,on=['permno','previous_session'],how='left',validate='many_to_one')
    b = b.merge(stock,on=['permno','date'],how='left',validate='one_to_one')
    b['benchmark_return_input'] = b.ret
    if not modern:
        b = b.merge(delist,on=['permno','date'],how='left',validate='one_to_one')
        terminal = b.dlstdt.notna()
        reported = terminal&b.dlret.notna()
        adjusted = (1+b.ret)*(1+b.dlret)-1
        b.loc[reported,'benchmark_return_input'] = adjusted.where(b.ret.notna(),b.dlret)
        b.loc[terminal&~reported,'benchmark_return_input'] = np.nan
    cap = b.previous_cap_usd_thousands.gt(0)
    ret = b.benchmark_return_input.notna()
    b['index_included'] = cap&ret
    b['exclusion_reason'] = np.select([cap&ret,~cap&~ret,~cap],['included','missing previous cap and return',
                                       'missing previous cap'],default='missing benchmark return')
    weighted_cap = b.previous_cap_usd_thousands.where(b.index_included)
    b['index_weight'] = weighted_cap/weighted_cap.groupby(b.date).transform('sum',min_count=1)
    b['weighted_return'] = b.index_weight*b.benchmark_return_input
    phase2c.require(b.previous_session.lt(b.date).all() and not b.duplicated(['date','permno']).any(),'Bad cap vintage or constituent key')
    return b


def market_calendar():
    data=[]
    for modern,path in enumerate(phase2c.CRSP):
        date = 'caldt' if modern else 'date'
        v = pd.read_parquet(path,columns=[date,'sprtrn']).rename(columns={date:'date'})
        v['date'] = pd.to_datetime(v.date).astype('datetime64[ns]')
        data.append(v.set_index('date').sprtrn.astype(float))
    return data


def benchmark():
    calendars, memberships = zip(*(calendar_and_members(m) for m in (False,True)))
    calendars = [c.astype('datetime64[ns]') for c in calendars]
    full = calendars[0].union(calendars[1]).sort_values()
    preceding = pd.Series(full[:-1],index=full[1:])
    orig = pd.read_csv(PHASE,parse_dates=['date']).set_index('date')
    phasee = pd.read_csv(AUDIT/'daily_benchmark_coverage.csv',parse_dates=['date']).set_index('date')
    weights = pd.read_csv(AUDIT/'unresolved_weight_exposure.csv',parse_dates=['date']).set_index('date')
    q = pd.read_csv(AUDIT/'unresolved_constituent_days.csv',parse_dates=['date'],usecols=[
        'date','permno','gvkey','historical_gsector','still_unknown','remaining_reason','previous_cap_usd_m','return_for_diagnostic'],
                    dtype={'gvkey':'string','historical_gsector':'string'})
    links = pd.concat([pd.read_parquet(p/'crsp_ccmxpf_lnkhist.parquet') for p in (RAW,TEAM)],ignore_index=True)
    links = links.loc[links.linktype.isin(['LC','LU'])&links.linkprim.isin(['P','C']),['permno','gvkey','linkdt','linkenddt']]
    links['gvkey'] = gvkey_strings(links.gvkey)
    gics = pd.concat([pd.read_parquet(p/'comp_co_hgic.parquet') for p in (RAW,TEAM)],ignore_index=True)
    raw_delist = pd.read_parquet(RAW/'crsp_dsedelist.parquet')
    raw_delist['dlstdt']=pd.to_datetime(raw_delist.dlstdt).astype('datetime64[ns]')
    raw_delist = raw_delist.loc[raw_delist.dlstdt.between(calendars[0][0],calendars[0][-1])].copy()
    raw_delist['date'] = full[full.searchsorted(raw_delist.dlstdt)]
    actual_delist = raw_delist.loc[~raw_delist.dlstcd.isin([100,150])]
    phase2c.require(not actual_delist.duplicated(['permno','date']).any(),'Ambiguous terminal return')
    # Native extraction truncates using dated, observed legacy DLRET records and leaves RET unspliced.
    event_delists=raw_delist.loc[raw_delist.dlret.notna()].sort_values('date').drop_duplicates('permno',keep='last').set_index('permno').date
    prior = daily_stock(2009,False)
    stock_years = {2009:prior[['permno','date','ret']]}
    daily,ledger = [],[]
    for year in range(2010,2027):
        modern = year>=2025
        days = calendars[modern][calendars[modern].year==year]
        stock = daily_stock(year,modern)
        stock_years[year]=stock[['permno','date','ret']]
        if year==2025:
            prior = daily_stock(2024,True)
        confirmed,unknown,member_count,phase1_unknown = classify_members(days,memberships[modern],links,gics,q)
        priced = price_basket(confirmed,stock,prior.loc[prior.date.eq(preceding.at[days[0]])],preceding,actual_delist,modern)
        prior = stock
        group=priced.groupby('date',sort=True)
        weights_sum=group.index_weight.sum(min_count=1)
        np.testing.assert_allclose(weights_sum,1,atol=2e-15,rtol=0)
        totals=pd.DataFrame({INDEX:group.weighted_return.sum(min_count=1),'verified_constituents':group.index_included.sum(),
                             'classified_healthcare':group.size(),'market_members':member_count,'weight_sum':weights_sum,
                             'included_cap_usd_thousands':priced.previous_cap_usd_thousands.where(priced.index_included).groupby(priced.date).sum(min_count=1),
                             'classified_excluded_for_market_gaps':group.size()-group.index_included.sum(),
                             'unresolved_sector_excluded':unknown.groupby('date').size().reindex(days,fill_value=0)})
        np.testing.assert_array_equal(totals.market_members,orig.loc[days,'members'])
        np.testing.assert_array_equal(totals.verified_constituents,phasee.loc[days,'confirmed_HC_return_and_cap'])
        np.testing.assert_array_equal(totals.unresolved_sector_excluded,phasee.loc[days,'residual_unknown'])
        np.testing.assert_array_equal(totals.classified_healthcare,orig.loc[days,'healthcare_identified'])
        np.testing.assert_allclose(totals[INDEX],weights.loc[days,'confirmed_only_observed_return'],rtol=0,atol=2e-14)
        phase2c.require(phase1_unknown==orig.loc[days,'unknown_members'].sum(),'Phase 1 totals differ')
        names=['phase2e_max_exposure_share_measurable_only','max_exposure_share_if_every_cap_observed','unknown_missing_prior_cap']
        daily.append(totals.join(weights[names]))
        ledger.extend([priced,unknown.rename(columns={'previous_cap_usd_m':'phase2e_unknown_cap_usd_m',
            'return_for_diagnostic':'phase2e_unknown_return'}).assign(index_included=False,
            exclusion_reason='unresolved historical GICS',previous_session=lambda z:z.date.map(preceding))])
        print(f'{year}: {len(days)} daily benchmark returns validated',flush=True)
    index = pd.concat(daily).rename_axis('date')
    ledger = pd.concat(ledger,ignore_index=True).sort_values(['date','permno'])
    phase2c.require(len(index)==4147 and np.isfinite(index[INDEX]).all() and not ledger.duplicated(['date','permno']).any(),
                    'Incomplete index or duplicated security-day')
    phase2c.require(len(ledger.loc[ledger.exclusion_reason.eq('unresolved historical GICS')])==7214,'Unresolved exclusions mismatch')
    stock = pd.concat(stock_years.values(),ignore_index=True).set_index(['permno','date']).ret
    phase2c.require(stock.index.is_unique,'Stock-support keys not unique')
    return index,ledger,stock,event_delists


def compare_labels(g,index,stock,delists):
    reference = pd.read_parquet(LEGACY/'health_sector_daily.parquet').assign(
        date=lambda z:pd.to_datetime(z.date)).set_index('date').sector_ret
    late = pd.read_csv(EXT/'sector_benchmark_daily.csv',parse_dates=['date'],float_precision='round_trip').set_index('date').sector_return
    index[OLD] = late.combine_first(reference).reindex(index.index)
    old_calendar,modern_calendar = market_calendar()
    index[MARKET] = pd.concat([old_calendar,modern_calendar.loc[modern_calendar.index.year>=2025]]).reindex(index.index)
    phase2c.require(index[[OLD,MARKET]].notna().all(axis=None),'Incomplete benchmark comparison calendar')
    rows=[]
    for event in g.itertuples(index=False):
        cal = modern_calendar.index if event.year>=2025 else old_calendar.index
        pos = cal.get_loc(event.day0)
        permno = int(event.permno)
        for h in (5,20):
            frozen = getattr(event,f'car_2_{h}')
            y = dict(transcriptid=event.transcriptid,keydevid=event.keydevid,gvkey=event.gvkey,permno=event.permno,call_date=event.call_date,
                     day0=event.day0,signal=event.signal,label_maturity=getattr(event,f'mature_{h}'),
                     year=event.year,quarter=str(event.quarter),horizon=h,eligible=getattr(event,f'eligible_{h}'),
                     car_sp500=frozen,car_legacy=np.nan,car_verified=np.nan,market_replay_error=np.nan,
                     observed_stock_sessions=0,legacy_truncated_at_delist=False,label_status='frozen market label unavailable')
            if np.isfinite(frozen):
                days = cal[pos+2:pos+h+1]
                phase2c.require(len(days)==h-1,f'Frozen label missing a calendar endpoint: {h}, {event.transcriptid}')
                dl = delists.get(permno,pd.NaT)
                if event.year<=2024 and pd.notna(dl) and days[0]<=dl<days[-1]:
                    days = days[days<=dl]
                    y['legacy_truncated_at_delist']=True
                ret = stock.reindex(pd.MultiIndex.from_product([[permno],days])).to_numpy(float)
                mask = np.isfinite(ret)
                y['observed_stock_sessions']=int(mask.sum())
                phase2c.require(mask.all() if event.year>=2025 else mask.sum()>=.8*(h-1) or y['legacy_truncated_at_delist'],
                                f'Frozen label violates original return gate: {h}, {event.transcriptid}')
                raw = ret[mask]
                benchmarks = index.loc[days[mask],[MARKET,OLD,INDEX]].to_numpy(float)
                returns = (raw[:,None]-benchmarks).sum(axis=0)
                error = returns[0]-frozen
                phase2c.require(abs(error)<1e-10,f'Market CAR replay failed: {h}, {event.transcriptid}, {error:.3g}')
                y.update(car_legacy=returns[1],car_verified=returns[2],market_replay_error=error,label_status='matched target')
            rows.append(y)
    labels=pd.DataFrame(rows)
    d=pd.read_csv(FROZEN,usecols=['transcriptid','benchmark','window','horizon','actual_car'],dtype={'transcriptid':'string'},float_precision='round_trip')
    d=d.loc[d.benchmark.eq('Healthcare')&d.window.eq('Rolling 5Y')]
    legacy=labels.merge(d,on=['transcriptid','horizon'],how='inner',validate='one_to_one')
    np.testing.assert_allclose(legacy.car_legacy,legacy.actual_car,rtol=0,atol=1e-10)
    phase2c.require(len(legacy)==1041,'Missing frozen legacy validation events')
    return labels.assign(verified_minus_legacy_bp=lambda z:1e4*(z.car_verified-z.car_legacy),
                         verified_minus_sp500_bp=lambda z:1e4*(z.car_verified-z.car_sp500)),len(legacy)


def stats(frame,a,b):
    d=(frame[a]-frame[b]).dropna()*1e4
    return dict(n=len(d),difference_mean_bp=d.mean(),mean_absolute_difference_bp=d.abs().mean(),
                max_absolute_difference_bp=d.abs().max(),p05_bp=d.quantile(.05),p50_bp=d.quantile(.5),p95_bp=d.quantile(.95),
                spearman=spearmanr(frame[a],frame[b],nan_policy='omit').statistic if len(d)>2 else np.nan)


def main():
    phase2c.require(phase2c.git('branch','--show-current')=='research/healthcare-pit-gics' and not OUT.exists(),'Wrong branch or occupied output path')
    g,_=phase2c.load()
    index,constituents,stock,delists=benchmark()
    labels,nlegacy=compare_labels(g,index,stock,delists)
    cohort=labels.loc[labels.eligible&labels.year.between(2022,2026)]
    phase2c.require(cohort.groupby('horizon').size().to_dict()=={5:936,20:933},'Matched test counts differ from Phase 2C')
    rows=[]
    for scale,key in [('all','horizon'),('year','year'),('quarter','quarter')]:
        groups=cohort.groupby(['horizon',key] if key!='horizon' else ['horizon'])
        for period,sub in groups:
            h=period[0]; tag=period[-1] if scale!='all' else 'all_oos'
            for l,r in [('car_verified','car_legacy'),('car_verified','car_sp500'),('car_legacy','car_sp500')]:
                rows.append(dict(scope=scale,period=tag,horizon=h,comparison=f'{l} vs {r}',**stats(sub,l,r)))
    bstats=pd.DataFrame([dict(comparison=f'{l} vs {r}',**stats(index,l,r)) for l,r in [(INDEX,OLD),(INDEX,MARKET),(OLD,MARKET)]])
    diffs=index.assign(verified_minus_legacy_bp=1e4*(index[INDEX]-index[OLD]),
                       verified_minus_sp500_bp=1e4*(index[INDEX]-index[MARKET]),legacy_minus_sp500_bp=1e4*(index[OLD]-index[MARKET]))
    largest=pd.concat([x.loc[x.verified_minus_legacy_bp.abs().nlargest(20).index] for _,x in cohort.groupby('horizon')])
    validation=dict(status='passed_coverage_limited_proxy',benchmark=INDEX,market=MARKET,legacy=OLD,sessions=len(index),
                    excluded_unresolved=7214,excluded_confirmed_market_gaps=int(index.classified_excluded_for_market_gaps.sum()),
                    eligible_targets={str(k):int(v) for k,v in labels.loc[labels.eligible].groupby('horizon').size().items()},
                    matched_oos={'5':936,'20':933},legacy_frozen_checks=nlegacy,
                    maximum_market_car_replay_error=float(labels.market_replay_error.abs().max()),
                    data_stop='2026-06-30')
    fresh_directory(OUT)
    for name,frame in [('verified_constituent_daily_index',index.reset_index()),('constituent_coverage_records',constituents),
                       ('daily_benchmark_comparison',diffs.reset_index()),('daily_benchmark_summary',bstats),
                       ('matched_car_labels',labels),('matched_car_label_comparison',pd.DataFrame(rows)),('largest_oos_label_changes',largest)]:
        phase2c.csv(OUT/f'{name}.csv',frame)
    (OUT/'validation.json').write_text(json.dumps(validation,indent=2)+'\n',encoding='utf8')
    phase2c.require(pd.read_csv(OUT/'constituent_coverage_records.csv',usecols=['index_included','exclusion_reason']).index_included.sum()==index.verified_constituents.sum(),'Constituent CSV readback failed')
    calendar_year=diffs.groupby(diffs.index.year).verified_minus_legacy_bp.agg(lambda s:s.abs().mean())
    chart(OUT/'daily_difference_by_year.svg','Mean absolute daily benchmark difference','Basis points | Verified Healthcare minus legacy Healthcare',
          list(calendar_year.index),['Mean absolute difference'],calendar_year.to_numpy()[:,None])
    delta=diffs.verified_minus_legacy_bp
    bins=pd.cut(delta,[-np.inf,-20,-10,-5,-2,0,2,5,10,20,np.inf]).value_counts(sort=False)
    chart(OUT/'daily_difference_distribution.svg','Distribution of daily benchmark differences','Sessions | Verified Healthcare minus legacy Healthcare, basis points',
          [str(x) for x in bins.index],['Trading sessions'],bins.to_numpy()[:,None])
    chart(OUT/'daily_difference_time_series.svg','Daily difference by calendar year','Signed basis points | Mean within each year, 2026 partial',
          list(range(2010,2027)),['Yearly mean of daily differences'],delta.groupby(delta.index.year).mean().to_numpy()[:,None])
    documentation=f'''# Verified-constituent Healthcare benchmark

Validated as a coverage-limited research proxy on 4,147 trading dates. Its name is {INDEX}. Phase 2E independently classified historical membership and supplied the 7,214 unresolved keys, all explicitly excluded. Effective dates are inclusive. Phase 2E recovered zero additional sector 35 observations. This script independently revalidates the Phase 1 eligible basket and re-aggregates its returns from security-level CRSP observations. The two saved comparison series are {MARKET} and {OLD}.

Current-session S&P 500 membership determines eligibility. Each included PERMNO uses its exact previous market session cap, even on the first eligible day, and its own share-class capitalization. All 28 confirmed constituent-days missing a cap or usable return remain visible and are excluded from the weight denominator. After 2024 use CIZ DlyRet as observed, without appending DelRet a second time. Through 2024 compound actual legacy delisting records with RET when both are available, use the observed DLRET alone when applicable, and leave true terminal rows with missing DLRET unavailable. Active-state records are excluded from terminal handling. No stake is imputed, and this research proxy does not assign future terminal proceeds to a security already outside the date-effective membership. The 2024 CIZ shard provides the exact prior session for the January 2025 handoff.

The CAR bridge independently replays raw stock-session support and Option 1 targets. It replaces the benchmark only. Legacy retains the observed-session threshold and the frozen delisting truncation; CIZ requires all observations. Event Day 0, prediction time, label maturity, phase-vintage and financial controls (including Early CAR) are inherited from Phase 2C. The legacy return series and {nlegacy:,} archived legacy test labels were reconciled separately. No Phase 1, 2C or 2E file is altered.

{markdown(['Comparison','Days','Mean abs. bp','Max abs. bp'],[(r.comparison,r.n,f'{r.mean_absolute_difference_bp:.3f}',f'{r.max_absolute_difference_bp:.3f}') for r in bstats.itertuples()])}

The preserved Phase 2E all-unknown-inclusion weight scenario has a median near 2.25%; complete valuation is unavailable on 71 days. Unknown securities are left unclassified. A fully validated historical sector index remains blocked. Adjustment diagnostics isolating weights, dated links, industry switches and terminal handling are in the linked Phase 2E coverage table. The fixed numerical gate here permits only the explicitly limited proxy. All analytical CSVs use decimal returns and signed differences in basis points where named.

Sources are listed in the [Phase 2E methodology](../healthcare_benchmark_audit_v1/legacy_vs_pit_methodology.md). The executable lineage is [healthcare_phase2f_benchmark.py](../../../scripts/healthcare_phase2f_benchmark.py). The row-level index and label files remain local.
'''
    (OUT/'index_methodology_and_validation.md').write_text(documentation,encoding='utf8')
    print(json.dumps(validation),flush=True)


if __name__=='__main__':
    main()
