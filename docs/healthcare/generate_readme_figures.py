"""Render the GitHub README graphics from committed Healthcare result tables.

Run from any directory with Python 3.11+; use --check to verify the saved SVGs.
"""

import argparse
from collections import Counter
import csv
from datetime import date, datetime
from html import escape
import math
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / 'outputs/healthcare_pit_gics/final_alignment_v1'
CONFIGS = ('market_rolling', 'market_expanding', 'sector_rolling', 'sector_expanding')
BENCHMARKS = ('S&P 500 Benchmark', 'Healthcare Benchmark')
WINDOWS = ('Rolling 5Y', 'Expanding')
MODELS = ('A', 'B', 'B*', 'B v2', 'C', 'C*', 'C v2', 'D')
YEARS = range(2022, 2027)
NAVY, MUTE, TEAL = '#142e45', '#486477', '#08786f'
POS, NEG, ZERO = '#16835d', '#b94444', '#667085'
LINE, PALE, MINT = '#d4e3e9', '#f1f6f8', '#e3f2ee'
W = 900


def load(name):
    with (RESULTS / f'{name}.csv').open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def level(value, places):
    return round(value, places)


def signed(value, places=4):
    value = level(value, places)
    sign = '+' if value > 0 else '−' if value < 0 else ''
    return f'{sign}{abs(value):.{places}f}'


def sign_color(value, places=4):
    value = level(value, places)
    return POS if value > 0 else NEG if value < 0 else ZERO


def text(x, y, copy, size=16, color=NAVY, weight=400, anchor='start'):
    return (f'<text x="{x:.3f}" y="{y:.3f}" fill="{color}" font-size="{size}" '
            f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(copy))}</text>')


def number(x, y, value, places=4, anchor='end', size=16):
    return text(x, y, signed(value, places), size, sign_color(value, places), 700, anchor)


def rect(x, y, w, h, fill, radius=0, stroke='none'):
    return (f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" '
            f'rx="{radius}" fill="{fill}" stroke="{stroke}"/>')


def line(x, y, x2, y2, stroke=LINE, width=1, dash=''):
    return (f'<line x1="{x:.3f}" y1="{y:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" '
            f'stroke="{stroke}" stroke-width="{width}" stroke-dasharray="{dash}"/>')


def dot(x, y, fill, radius=4, diamond=False):
    if diamond:
        points = f'{x},{y-radius} {x+radius},{y} {x},{y+radius} {x-radius},{y}'
        return f'<polygon points="{points}" fill="{fill}" stroke="white" stroke-width="1"/>'
    return f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{radius}" fill="{fill}" stroke="white" stroke-width="1"/>'


def svg(height, title, subtitle, body):
    parts = [rect(0,0,W,height,'#ffffff',12), rect(1,1,W-2,height-2,'none',12,LINE),
             rect(18,19,5,46,TEAL,2), text(35,37,title,26,NAVY,750), text(35,62,subtitle,15,MUTE), *body]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}" '
            f'role="img" font-family="Arial, sans-serif"><title>{escape(title)}</title>'
            f'<desc>{escape(subtitle)}</desc>\n'+'\n'.join(parts)+'\n</svg>\n')


def arrow(x, y, x2, y2):
    angle = math.atan2(y2-y, x2-x)
    return [line(x,y,x2,y2,TEAL,2), *[line(x2,y2,x2-7*math.cos(angle+d),y2-7*math.sin(angle+d),TEAL,2) for d in (-.55,.55)]]


def card(x, y, w, h, title, notes, accent=False):
    return [rect(x,y,w,h,MINT if accent else PALE,7,LINE), text(x+13,y+24,title,16,NAVY,750),
            *[text(x+13,y+46+i*17,n,14,MUTE) for i,n in enumerate(notes)]]


def panel_title(x, y, i):
    return [text(x,y,BENCHMARKS[i//2],18,NAVY,750),text(x,y+22,WINDOWS[i%2],15,MUTE,600)]


def protocol_data():
    primary='market_rolling'
    quarters = {r['test_quarter']:r for r in load('quarterly_fitted_specifications') if r['model_label']=='A' and r['configuration']==primary}
    assert set(quarters)=={f'{y}Q{k}' for y in YEARS for k in range(1,3 if y==2026 else 5)}
    folds = load('inner_fold_boundaries')
    for config in CONFIGS:
        for y in YEARS:
            found=[r for r in folds if r['configuration']==config and int(r['test_year'])==y]
            assert [int(r['validation_year']) for r in found]==list(range(y-3,y))
            assert all(r['max_fit_maturity']<r['inner_fit_cutoff'] and r['max_validation_maturity']<r['selection_cutoff'] for r in found)
    for r in load('quarterly_fitted_specifications'):
        assert r['refit_cutoff']==quarters[r['test_quarter']]['refit_cutoff']
        assert r['max_fit_maturity']<r['refit_cutoff']
    audits=RESULTS.parent/'phase2b_feasibility/training_window_feasibility.csv'
    with audits.open(encoding='utf-8', newline='') as f:
        windows={(r['outer_quarter'],r['window']):r for r in csv.DictReader(f)
                 if r['outer_quarter'] in quarters and r['horizon']=='20' and r['refit_schedule']=='B/C'
                 and r['window'] in ('Rolling 5Y','Expanding from 2010')}
    assert len(windows)==36
    for (q,_),r in windows.items():
        assert r['refit_cutoff_utc']==quarters[q]['refit_cutoff']
    with (audits.parent/'outer_test_coverage.csv').open(encoding='utf-8',newline='') as handle:
        last,=[r for r in csv.DictReader(handle) if r['period']=='2026Q2']
    assert last['h20_eligible_after_quarter_cutoff']==quarters['2026Q2']['test_events']
    return quarters, windows, date.fromisoformat(last['h20_last_scored_call'])


def timeline(rolling, quarters, windows, partial_end):
    mode=WINDOWS[0 if rolling else 1]
    key=mode if rolling else 'Expanding from 2010'
    start=date(2016 if rolling else 2010,1,1)
    end=date(2027,1,1)
    loc=lambda d:142+606*(d-start).days/(end-start).days
    art=[]
    for year in range(start.year,2027):
        x=loc(date(year,1,1))
        if rolling or year%2==0 or year>=2023:
            art.append(text(x,107,str(year),12,MUTE,650,'middle'))
        art.append(line(x,118,x,425,LINE,.7))
    for i,y in enumerate(YEARS):
        yy=142+i*60
        audit=windows[f'{y}Q1',key]
        a=date.fromisoformat(audit['train_calendar_start_inclusive'])
        b=date.fromisoformat(audit['train_calendar_end_exclusive'])
        assert a==date(y-5 if rolling else 2010,1,1) and b==date(y,1,1)
        cut=datetime.fromisoformat(quarters[f'{y}Q1']['selection_cutoff']).date()
        assert audit['selection_annual_cutoff_utc']==quarters[f'{y}Q1']['selection_cutoff']
        art.extend([text(35,yy+3,str(y)+(' partial' if y==2026 else ''),16,NAVY,750),
                    text(35,yy+22,cut.strftime('%b %d, %Y'),13,MUTE),
                    rect(loc(a),yy-13,loc(b)-loc(a),20,NAVY,4)])
        for j,v in enumerate(range(y-3,y),1):
            lo=loc(date(v,1,1)); hi=loc(date(v+1,1,1))
            art.extend([rect(lo+1,yy-12,hi-lo-2,18,'#388e87',2),text((lo+hi)/2,yy+1,f'F{j}',11,'#ffffff',750,'middle')])
        q=[r for k,r in quarters.items() if k.startswith(str(y))]
        last=partial_end if y==2026 else date(y+1,1,1)
        assert len(q)==(2 if y==2026 else 4)
        lo,hi=loc(cut),loc(last)
        art.extend([rect(lo,yy-13,hi-lo,20,'#d8ece8',3,TEAL),dot(lo,yy-3,'#c87f27',5,True),
                    text(875,yy+2,f'{sum(int(r["test_events"]) for r in q)} calls',15,NAVY,700,'end')])
        for r in q[1:]:
            art.append(dot(loc(datetime.fromisoformat(r['refit_cutoff']).date()),yy-3,TEAL,3.4))
        art.append(text(875,yy+20,f'{len(q)} quarterly refits',12,MUTE,400,'end'))
    art.extend([rect(35,448,15,11,NAVY,2),text(58,458,'Eligible history',13),
                rect(182,448,15,11,'#388e87',2),text(205,458,'Three validation years',13),
                dot(388,453,'#c87f27',5,True),text(401,458,'Selection + Q1 refit',13),dot(565,453,TEAL,4),
                text(577,458,'Later quarterly refits',13),rect(742,448,15,11,'#d8ece8',2,TEAL),text(766,458,'OOS period',13),
                rect(35,475,830,40,PALE,6),text(49,500,'Label maturity: call → Day +20 close bound → eligible for fitting only if the label matures before the cutoff.',15,NAVY,650)])
    subtitle=('Prior five calendar years at each annual boundary; the start advances again each quarterly refit.' if rolling else
              'Eligible history starts on 1 Jan 2010 and expands at each refit.')
    return svg(530,f'{mode} · annual selection and quarterly refits',subtitle,art)


def data_diagram():
    items=[('Earnings-call timestamp',['Convert to New York time.']),('CRSP trading sessions',['Day 0: before 16:00 ET on a session.', 'Otherwise use the next session.']),
           ('Historical Healthcare eligibility',['Date-effective GICS on the call date;', 'historical S&P 500 membership.']),
           ('Financial and text features',['Use dated financial inputs;', 'score each call section for language.']),
           ('Mature CAR[+2,+20]',['Align stock and benchmark returns;', 'use the Day +20 close bound.']),
           ('Matched OOS evaluation',['Freeze annual recipes; refit quarterly.', 'Compare models on the same calls.'])]
    art=[]
    for i,(title,lines) in enumerate(items):
        row,col=divmod(i,3)
        col=2-col if row else col
        x=30+col*292; y=97+row*119
        art.extend(card(x,y,256,88,title,lines,accent=i==5))
        if i in (0,1): art.extend(arrow(x+261,y+44,x+286,y+44))
        if i==2: art.extend(arrow(x+128,y+91,x+128,y+114))
        if i in (3,4): art.extend(arrow(x-5,y+44,x-30,y+44))
    return svg(332,'From earnings-call timestamp to matched forecasts','Healthcare event eligibility, feature construction and label maturity',art)


def architecture():
    art=card(34,111,225,79,'A · financial baseline',['16 financial and call controls'],True)
    art+=card(304,86,246,95,'LM dictionary · LM9',['B: selected  ·  B*: full block','B v2: advanced LM strategies'])
    art+=card(304,202,246,95,'FinBERT13 · sentence scoring',['C: selected  ·  C*: full block','C v2: advanced FinBERT strategies'])
    art+=card(614,143,250,95,'D · combined language',['Joint interaction model or the','B v2 / C v2 prediction ensemble'],True)
    art+=arrow(263,144,299,130)+arrow(263,168,299,240)+arrow(555,133,609,178)+arrow(555,251,609,204)
    return svg(315,'One financial baseline, two language families','Selected, full-block and advanced recipes share the same financial controls.',art)


def panel_bars(title, subtitle, names, values, span, ticks):
    h=76+len(names)*24
    art=[]
    for i,c in enumerate(CONFIGS):
        xx=26+i%2*439; yy=100+i//2*(h+26)
        plot_left,plot_right=xx+120,xx+340
        x=lambda v:(plot_left+plot_right)/2+(plot_right-plot_left)*v/(2*span)
        art.extend(panel_title(xx,yy,i))
        bottom=yy+51+24*len(names)
        for tick in ticks:
            p=x(tick)
            art.extend([line(p,yy+37,p,bottom,ZERO if tick==0 else LINE,1.2 if tick==0 else .8),number(p,bottom+19,tick,2,'middle',12)])
        for j,m in enumerate(names):
            v=values(c,m)
            assert abs(v)<=span
            y=yy+45+j*24
            x0,x1=x(0),x(v)
            art.append(text(xx,y+5,m,15,NAVY,750))
            art.append(dot(x0,y,ZERO,3.6) if level(v,4)==0 else rect(min(x0,x1),y-6,abs(x1-x0),12,sign_color(v),2))
            art.append(number(xx+402,y+5,v,4,'end',15))
    return svg(100+2*(h+26),title,subtitle,art)


def interval_spotlight(summary):
    ci={ (r['configuration'],r['method']):r for r in load('paired_rank_ic_intervals')
         if r['left']=='C*' and r['right']=='A' and 'mean' in r['period']}
    assert len(ci)==8
    art=[]
    left,right,span=280,640,.14
    x=lambda v:(left+right)/2+(right-left)*v/(2*span)
    for tick in [-.12,-.06,0,.06,.12]:
        p=x(tick)
        art.extend([line(p,99,p,345,ZERO if tick==0 else LINE,1.2),number(p,367,tick,2,'middle',13)])
    for i,c in enumerate(CONFIGS):
        y=118+i*60
        art.extend(panel_title(35,y-2,i))
        for method,offset,diamond in [('issuer_cluster',-6,False),('two_month_moving_block',11,True)]:
            r=ci[c,method]
            lo,hi,v=(float(r[k]) for k in ('lower','upper','point'))
            assert r['available']=='True' and abs(v-summary(c,'C*','mean_incremental_ic'))<1e-12
            crosses=lo<=0<=hi
            yy=y+offset
            color=ZERO if crosses else NAVY
            art.extend([line(x(lo),yy,x(hi),yy,color,2.2,'5 4' if crosses else ''),line(x(lo),yy-4,x(lo),yy+4,color,1.5),
                        line(x(hi),yy-4,x(hi),yy+4,color,1.5),dot(x(v),yy,sign_color(v),5,diamond)])
            art.extend([text(680,yy+4,'[',13,MUTE),number(733,yy+4,lo,4,'end',13),text(744,yy+4,',',13,MUTE),
                        number(820,yy+4,hi,4,'end',13),text(825,yy+4,']',13,MUTE)])
    art.extend([dot(45,390,TEAL),text(58,395,'Issuer cluster',14,MUTE),dot(210,390,TEAL,4,True),text(223,395,'Two-month time block',14,MUTE),
                line(420,390,453,390,ZERO,2,'5 4'),text(461,395,'Crosses zero',14,MUTE),line(619,390,651,390,NAVY,2),text(660,395,'Excludes zero',14,MUTE)])
    return svg(415,'C* − A · paired 95% Rank IC intervals','Equal-weighted 2022–2025 annual differences. Pointwise intervals are unadjusted across comparisons.',art)


def progression(data, points, title, subtitle, span, ticks, tick_places):
    art=[]
    for i,c in enumerate(CONFIGS):
        xx=28+i%2*435; yy=99+i//2*215
        art.extend(panel_title(xx,yy,i))
        left,right=xx+62,xx+393
        top,bottom=yy+48,yy+167
        x=lambda j:left+(right-left)*j/(len(points)-1)
        y=lambda v:(top+bottom)/2-(bottom-top)*v/(2*span)
        for v in ticks:
            art.extend([line(left,y(v),right,y(v),ZERO if v==0 else LINE,1.2 if v==0 else .8),
                        number(left-8,y(v)+5,v,tick_places,'end',13)])
        for j,p in enumerate(points):
            art.append(text(x(j),bottom+21,p,13,MUTE,600,'middle'))
        for m,shape_fill in [('A',NAVY),('C*',TEAL)]:
            series=[data(c,m,j) for j in range(len(points))]
            assert all(abs(v)<=span for v in series)
            for j,v in enumerate(series):
                if j: art.append(line(x(j-1),y(series[j-1]),x(j),y(v),shape_fill,2.1,'6 4' if m=='C*' else ''))
                art.append(dot(x(j),y(v),sign_color(v),4.7,m=='C*'))
    art.extend([line(35,541,63,541,NAVY,2),dot(49,541,NAVY),text(73,546,'A',15,MUTE,700),
                line(123,541,151,541,TEAL,2,'6 4'),dot(137,541,TEAL,4.5,True),text(161,546,'C*',15,MUTE,700),
                text(227,546,'Point color indicates sign.',14,MUTE)])
    return svg(567,title,subtitle,art)


def advanced_diagram(selections):
    examples=[('B v2','hedging_prepared × vol_pre','Do the effects of hedging vary with pre-call volatility?'),
              ('C v2','fb_sent_answers_chg × car_-1_1','Do changes in answer tone vary with the early price reaction?'),
              ('C v2','fb_sent_gap × vol_pre','Does the prepared-versus-answer gap vary with pre-call volatility?')]
    art=[]
    for i,(m,term,question) in enumerate(examples):
        chosen=[r for r in selections if r['model_label']==m]
        appearances=sum(term in r['interactions'].split('|') for r in chosen)
        assert len(chosen)==20 and appearances
        yy=91+i*54
        art.extend([rect(29,yy,842,44,PALE,5),text(40,yy+27,m,15,NAVY,750),text(98,yy+27,term,15,NAVY,700),
                    text(414,yy+27,question,13,MUTE),text(853,yy+27,f'{appearances}/20',15,TEAL,750,'end')])
    art.extend(card(30,267,195,78,'Residualization',['Subtract language predicted','from controls using fit data.']))
    art.extend(card(245,267,195,78,'Shallow trees',['XGBoost candidates at','depths 1 and 2.']))
    art.extend(card(460,267,195,78,'Meta-ensemble',['Average distinct qualifying','advanced recipes.']))
    art.extend(card(675,267,195,78,'Annual choice',['Historical validation IC;','standard-model fallback.'],True))
    return svg(367,'How the advanced recipes use language','Examples from Healthcare selection records. Counts include appearances inside ensembles.',art)


def combined_diagram():
    picked=Counter(r['strategy'] for r in load('combined_candidate_validation') if r['selected']=='True')
    assert picked=={'D-Joint':9,'D-Ensemble':11}
    art=card(40,89,386,97,'Joint interaction model',[f'{picked["D-Joint"]} selections · LM9 and FinBERT13 × financial controls',
                                                    'Fold-local screening and joint forward selection.'])
    art+=card(474,89,386,97,'Prediction ensemble',[f'{picked["D-Ensemble"]} selections · B v2 and C v2 forecasts',
                                                   'Equal weighting on a shared training-rank scale.'])
    art+=arrow(233,189,355,222)+arrow(666,189,550,222)
    art+=card(272,226,356,63,'Historical selection · best mean fold Rank IC',['Freeze strategy for the test year; refit quarterly.'],True)
    art+=arrow(450,293,450,322)+card(272,326,356,54,'Model D · one reported model',[],True)
    return svg(400,'Two candidates feed one Model D','20 annual choices across both benchmarks and both training windows.',art)


def features(selections):
    named={
        'B': [('tone_prepared_chg','Change in prepared tone'),('hedging_prepared','Prepared hedging'),('uncertainty_answers','Answer uncertainty')],
        'C': [('fb_sent_std_prepared','Prepared sentiment dispersion'),('fb_sent_prepared_chg','Change in prepared sentiment'),('fb_n_sent_answers','Answer sentence count')],
    }
    art=[]
    for i,m in enumerate(('B','C')):
        x=32+i*438
        selected=[r for r in selections if r['model_label']==m]
        assert len(selected)==20
        counts=Counter(f for r in selected for f in r['linguistic_features'].split('|') if f)
        art.append(text(x,101,'B · selected LM9' if m=='B' else 'C · selected FinBERT13',18,NAVY,750))
        for j,(f,label) in enumerate(named[m]):
            y=133+j*37
            art.extend([text(x,y,label,15,NAVY,600),rect(x,y+6,300,9,PALE,3),
                        rect(x,y+6,300*counts[f]/20,9,TEAL if m=='C' else NAVY,3),text(x+390,y+16,f'{counts[f]}/20',15,MUTE,750,'end')])
    coeff=load('feature_significance')
    art.append(text(32,270,'Illustrative coefficient signs · each cell reports the signed clustered t-statistic',17,NAVY,750))
    for i,b in enumerate(BENCHMARKS):
        x=32+i*438
        art.append(text(x,303,b,16,NAVY,750))
        for j,y in enumerate(YEARS): art.append(text(x+193+j*47,329,y,13,MUTE,650,'middle'))
        for j,(f,title) in enumerate([('tone_prepared_chg','LM prepared tone change'),('fb_sent_prepared','FinBERT prepared tone')]):
            lookup={int(r['selection_year']):r for r in coeff if r['benchmark']==b and r['feature']==f}
            assert set(lookup)==set(YEARS)
            y=340+33*j
            art.append(text(x,y+20,title,13,NAVY,700))
            for k,yr in enumerate(YEARS):
                r=lookup[yr]; t=float(r['t_statistic']); cp=float(r['coefficient_bp'])
                assert math.copysign(1,t)==math.copysign(1,cp)
                xx=x+172+47*k
                art.extend([rect(xx,y,43,26,'#e8f4ee' if t>0 else '#faeeee' if t<0 else PALE,4,NAVY if float(r['p_value'])<.05 else 'none'),
                            number(xx+21.5,y+18,t,1,'middle',13)])
    art.append(text(32,433,'Outlined cells: nominal p < 0.05 within that fit. Selection frequency and coefficient signs measure different things.',14,MUTE))
    return svg(453,'Which language features recur?','Top appearances in selected recipes and two coefficient examples from five historical fits.',art)


def economic(spreads, summary):
    art=[]; left,right,span=275,764,160
    x=lambda v:(left+right)/2+(right-left)*v/(2*span)
    for v in (-150,-75,0,75,150):
        xx=x(v)
        art.extend([line(xx,105,xx,368,ZERO if v==0 else LINE,1.2),number(xx,388,v,0,'middle',13)])
    for i,c in enumerate(CONFIGS):
        y=132+65*i
        art.extend(panel_title(32,y-7,i))
        for m,d,diamond in [('A',-9,False),('C*',13,True)]:
            v=spreads[c,m]; yy=y+d
            art.extend([line(x(0),yy,x(v),yy,sign_color(v,1),3),dot(x(v),yy,sign_color(v,1),5,diamond),
                        text(791,yy+4,m,13,NAVY,700),number(861,yy+4,v,1,'end',15)])
    art.extend([dot(42,416,NAVY),text(54,421,'A',14,MUTE,700),dot(104,416,TEAL,5,True),text(118,421,'C*',14,MUTE,700),
                text(180,421,'Circle and diamond distinguish models; color marks the sign of the spread.',14,MUTE)])
    c='sector_expanding'; d='sector_rolling'
    art.extend([rect(31,443,838,62,PALE,6),text(44,465,'Healthcare Benchmark example',15,NAVY,750),
                text(44,489,'Expanding',14,NAVY,700),number(198,489,summary(c,'C*','mean_incremental_ic'),4,'end',14),
                text(210,489,'IC lift',14,MUTE),number(339,489,spreads[c,'C*'],1,'end',14),text(351,489,'bp spread',14,MUTE),
                text(477,489,'Rolling 5Y',14,NAVY,700),number(631,489,summary(d,'C*','mean_incremental_ic'),4,'end',14),
                text(642,489,'IC lift',14,MUTE),number(778,489,spreads[d,'C*'],1,'end',14),text(790,489,'bp spread',14,MUTE)])
    return svg(522,'A versus C* · realized Q5−Q1','Basis points. Mean of annual event spreads, 2022–2025. C*−A paired spread intervals are unavailable.',art)


def figures():
    mean_rows={(r['configuration'],r['model_label']):r for r in load('mean_annual_rank_ic')}
    summary=lambda c,m,k='mean_annual_ic':float(mean_rows[c,m][k])
    assert set(mean_rows)=={(c,m) for c in CONFIGS for m in MODELS}
    annual={(r['configuration'],r['model_label'],int(r['test_year'])):r for r in load('annual_rank_ic')}
    for c in CONFIGS:
        assert sum(int(annual[c,'A',y]['events']) for y in YEARS)==933
        for m in MODELS:
            assert abs(mean(float(annual[c,m,y]['rank_ic']) for y in range(2022,2026))-summary(c,m))<1e-13
    bins=load('quintile_car')
    quintiles={(c,m,k):mean(float(r['mean_car_bp']) for r in bins if (r['configuration'],r['model_label'],r['quintile'])==(c,m,str(k)) and r['scope']=='Annual' and r['partial']=='False')
               for c in CONFIGS for m in ('A','C*') for k in range(1,6)}
    source_spreads=load('quintile_spreads')
    spreads={(c,m):mean(float(r['q5_minus_q1_bp']) for r in source_spreads if (r['configuration'],r['model_label'])==(c,m) and r['scope']=='Annual' and r['partial']=='False')
             for c in CONFIGS for m in ('A','C*')}
    assert all(abs(v-(quintiles[c,m,5]-quintiles[c,m,1]))<1e-10 for (c,m),v in spreads.items())
    chosen=load('selection_stability')
    q,w,partial_end=protocol_data()
    d_intervals=[r for r in load('paired_rank_ic_intervals') if r['left']=='D' and r['right']=='A' and 'mean' in r['period']]
    assert len(d_intervals)==8 and all(r['available']=='True' and float(r['lower'])<=0<=float(r['upper']) for r in d_intervals)
    assert all(summary(c,'C*')>summary(c,'D') for c in CONFIGS)
    contrasts={'B v2 − B':('B v2','B'),'C v2 − C':('C v2','C'),'C v2 − C*':('C v2','C*')}
    return {
        'research-flow.svg':data_diagram(),
        'model-architecture.svg':architecture(),
        'timeline-expanding.svg':timeline(False,q,w,partial_end),
        'timeline-rolling.svg':timeline(True,q,w,partial_end),
        'mean-rank-ic.svg':panel_bars('Model scoreboard · mean annual Rank IC','Equal-weighted 2022–2025 annual Spearman Rank IC. Same scale and model order in every panel.',MODELS,summary,.13,(-.12,-.06,0,.06,.12)),
        'incremental-rank-ic.svg':panel_bars('Model scoreboard · incremental Rank IC','Mean annual Rank IC minus matched Model A. Sign color describes the value.',MODELS,lambda c,m:summary(c,m,'mean_incremental_ic'),.09,(-.08,-.04,0,.04,.08)),
        'c-star-intervals.svg':interval_spotlight(summary),
        'advanced-recipes.svg':advanced_diagram(chosen),
        'advanced-comparison.svg':panel_bars('Do advanced variants add to their language families?','Difference in 2022–2025 mean annual Rank IC. Positive values favor the advanced variant.',tuple(contrasts),lambda c,m:summary(c,contrasts[m][0])-summary(c,contrasts[m][1]),.105,(-.10,-.05,0,.05,.10)),
        'model-d-architecture.svg':combined_diagram(),
        'model-d-comparison.svg':panel_bars('Model D alongside financial and language references','2022–2025 mean annual Rank IC. C* exceeds D in all four settings.',('A','B v2','C*','C v2','D'),summary,.13,(-.12,-.06,0,.06,.12)),
        'annual-rank-ic.svg':progression(lambda c,m,k:float(annual[c,m,2022+k]['rank_ic']),tuple(range(2022,2026)),'Annual Rank IC · A and C*','Four complete test years. Partial 2026 is reported separately in the README.',.30,(-.30,-.15,0,.15,.30),2),
        'feature-evidence.svg':features(chosen),
        'quintile-profile.svg':progression(lambda c,m,k:quintiles[c,m,k+1],('Q1','Q2','Q3','Q4','Q5'),'Realized CAR by predicted quintile','Mean annual realized CAR in basis points. Events are sorted into quintiles within each year.',200,(-200,-100,0,100,200),0),
        'quintile-spreads.svg':economic(spreads,summary),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='Compare with the committed SVGs without writing.')
    args=parser.parse_args()
    generated=figures()
    for name,content in generated.items():
        target=HERE/name
        if args.check:
            if target.read_text(encoding='utf-8')!=content:
                raise SystemExit(f'Figure differs: {target}')
        else:
            target.write_bytes(content.encode('utf-8'))
    print(f'{"Verified" if args.check else "Rendered"} {len(generated)} Healthcare README figures.')


if __name__=='__main__':
    main()
