"""Compare biochar rates on a fixed area and under a fixed supply.

Run with the supplied data and study-held-out predictions. Outputs go to tables/.
"""
from pathlib import Path
import sys
import itertools
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root/'tables'
df = pd.read_csv(root / 'data_clean/biochar_clean.csv', low_memory=False)
ref = pd.read_csv(root / 'tables/T23_per_tonne_allocation.csv').set_index('endpoint').loc['CropYield']
eps = 1e-9
keys = ['StudyID', 'ExpID', 'base', 'Treatment', 'Type_biochar',
        'PyrolysisTemperature_biochar', 'CropType', 'TrialDuration', 'SoilDepth']
s = df.loc[(df.CropYield_T > 0) & (df.CropYield_CK > 0) & (df.BiocharAddition > 0)].copy()
s['base'] = s.CropYield_CK.round(8)
rows = []
for key, g in s.dropna(subset=keys).groupby(keys):
    if g.BiocharAddition.nunique() < 2:
        continue
    group = g.groupby('BiocharAddition')
    med = group[['CropYield_T', 'CropYield_CK']].median()
    gain = med.CropYield_T / med.CropYield_CK - 1
    ids = group.row_id.apply(lambda x: ','.join(map(str, x)))
    for low, high in itertools.combinations(gain.index, 2):
        if high <= 1.01 * low:
            continue
        rows.append([*key, g.Country.iloc[0], low, high, ids[low], ids[high], gain[low], gain[high]])
p = pd.DataFrame(rows, columns=keys + ['Country', 'low', 'high', 'row_id_low', 'row_id_high', 'bL', 'bH'])
p['high_wins_area'] = p.bH > p.bL + eps
p['low_wins_tonne'] = p.bL / p.low > p.bH / p.high + eps
p['both_positive'] = (p.bL > 0) & (p.bH > 0)
p['subset_414'] = p.high_wins_area & p.both_positive
p['switch_to_low'] = p.high_wins_area & p.low_wins_tonne
assert len(p) == ref.n_pairs and p.StudyID.nunique() == ref.n_studies
assert np.isclose(p.high_wins_area.mean(), ref.per_ha_hi_wins)
assert np.isclose(p.low_wins_tonne.mean(), ref.per_tonne_lo_wins)
assert p.both_positive.sum() == ref.n_both_pos
# q is additional-land absolute yield gain at the lower rate divided by
# original-land absolute yield gain at that rate. Equal control means within pairs.
elig = p.subset_414
p.loc[elig, 'q_break_even'] = (p.bH[elig] - p.bL[elig]) / ((p.high[elig] / p.low[elig] - 1) * p.bL[elig])
response_rows=[]
for q in np.linspace(0,1,101):
    diff = (p.bL * (1 + (p.high/p.low - 1) * q) - p.bH) / p.high
    col = f'choice_q{q:g}'
    if q in [.25,.5,.75,1]:
        p.loc[elig, col] = np.select([diff[elig] > eps, diff[elig] < -eps], ['low', 'high'], default='tie')
    t = p[elig].copy()
    t['win']=diff[elig]>eps
    st=t.groupby('StudyID').win.agg(['sum','size'])
    if q == 0:
        ix=np.random.default_rng(42).integers(0,len(st),(10000,len(st)))
    draws=st['sum'].to_numpy()[ix].sum(axis=1)/st['size'].to_numpy()[ix].sum(axis=1)
    response_rows.append([q,len(t),t.win.sum(),(diff[elig]<-eps).sum(),(diff[elig].abs()<=eps).sum(),t.win.mean(),*np.percentile(draws,[2.5,97.5])])
pd.DataFrame(response_rows,columns=['q','pairs','lower','higher','tie','share','lo','hi']).to_csv(out/'Allocation_land.csv',index=False)
assert (p.loc[elig, 'choice_q1'].eq('low') == p.loc[elig, 'low_wins_tonne']).all()
p.to_csv(out / 'Allocation_yield_pairs.csv', encoding='utf-8-sig', index=False, float_format='%.12g')
x = p[elig].copy()
print('All pairs, higher wins area, positive & higher wins, switch',
      len(p), p.high_wins_area.sum(), len(x), x.switch_to_low.sum())
print('Matched settings, q median', x.groupby(keys).ngroups, x.q_break_even.median())
print('Equal setting', x.groupby(keys).switch_to_low.mean().mean())
checks=[]
for label, z in [('All', x), ('China', x[x.Country == 'China']), ('Outside China', x[x.Country != 'China']),
                 ('Omit 51,81,96', x[~x.StudyID.isin([51,81,96])]),
                 ('Exact doubling', x[np.isclose(x.high, 2*x.low)]),
                 ('Gains larger than 5 percentage points', x[(x.bL > .05) & (x.bH - x.bL > .05)])]:
    st = z.groupby('StudyID').switch_to_low.agg(['sum', 'size', 'mean'])
    rng = np.random.default_rng(42)
    draw = rng.integers(0, len(st), (10000, len(st)))
    ratio = st['sum'].to_numpy()[draw].sum(axis=1) / st['size'].to_numpy()[draw].sum(axis=1)
    checks.append([label, len(z), len(st), z.switch_to_low.sum(), z.switch_to_low.mean(), *np.percentile(ratio,[2.5,97.5]), st['mean'].mean()])
    print(label, 'studies', len(st), 'switch', z.switch_to_low.sum(), '/', len(z),
          'share', z.switch_to_low.mean(), 'cluster interval', np.percentile(ratio, [2.5, 97.5]),
          'equal study', st['mean'].mean())
pd.DataFrame(checks,columns=['subset','pairs','studies','lower','share','lo','hi','equal_study']).to_csv(out/'Allocation_checks.csv',index=False)
print('Leave-one-study-out range', pd.Series([
    x[x.StudyID != st].switch_to_low.mean() for st in x.StudyID.unique()]).agg(['min','max']).to_dict())

a = pd.read_csv(root / 'tables/joint_rates/Joint_rate_profiles.csv')
joint_keys = list(a.columns[:11])
countries = df.groupby('StudyID').Country.first()
rows = []
for key, g in a.groupby(joint_keys):
    g = g.sort_values('BiocharAddition')
    b = np.expm1(g[['lnRR_CropYield','lnRR_SOC','lnRR_N2O']].values) * [1,1,-1]
    r = g.BiocharAddition.to_numpy()
    rec = dict(zip(joint_keys, key))
    rec.update(Country=countries.loc[key[0]], n_rates=len(r), low=min(r), high=max(r))
    for scale, v in [('area', b), ('tonne', b / r[:,None])]:
        gap = v[0] - v[-1]
        rec[scale+'_majority'] = 'low' if (gap > 1e-10).sum() >= 2 else (
            'high' if (gap < -1e-10).sum() >= 2 else 'none')
        rec[scale+'_joint_best_including_ties'] = (v >= v.max(axis=0)-1e-10).all(axis=1).any()
    rows.append(rec)
j = pd.DataFrame(rows)
j['switch_to_low'] = (j.area_majority == 'high') & (j.tonne_majority == 'low')
j.to_csv(out / 'Allocation_three_outcomes.csv', encoding='utf-8-sig', index=False)
print(pd.crosstab(j.area_majority, j.tonne_majority))
print('Study-weighted switch', j.groupby('StudyID').switch_to_low.mean().mean())
print('Two rates only', j.loc[j.n_rates == 2,'switch_to_low'].sum(), (j.n_rates == 2).sum())
print(j.groupby('Country').switch_to_low.agg(['sum','size']))
print(j.filter(like='joint_best').sum())

# Conditional held-out choice. One distinct observation per rate avoids pooling anchors.
D=df[df.y_CropYield.notna()].reset_index(drop=True).copy()
D['base']=D.CropYield_CK.round(8)
F=pd.read_csv(root/'results/nested_pairs_CropYield.csv')
R=F.merge(pd.read_csv(root/'results/equalised_pairs_CropYield.csv'),
          on=['t','a','rep','fold'],validate='one_to_one')
assert np.allclose(D.y_CropYield.to_numpy()[R.t],R.y)
assert np.allclose(D.y_CropYield.to_numpy()[R.a],R.ya)
assert (D.StudyID.to_numpy()[R.t] == R.study).all()
assert (D.StudyID.to_numpy()[R.a] == R.study).all()
assert R.groupby(['rep','study']).fold.nunique().max()==1
assert R.groupby(['a','t']).rep.nunique().min()==3
models={'Covariates':'mundlak4_zero','Persistence':'persist','Mundlak BLUP':'mundlak4','TRACE':'TRACE'}
prs=R.groupby(['a','t'])[list(models.values())].mean()
choices=[]
for key,g in D.dropna(subset=keys).groupby(keys+['ExpKey']):
    g=g.sort_values('BiocharAddition')
    if len(g)<3 or g.BiocharAddition.duplicated().any():continue
    rid=g.index.to_numpy()
    doses=g.BiocharAddition.values
    if np.any(doses<=0) or (doses[1:]/doses[:-1]<=1.01).any():continue
    mid=rid[1:-1][np.argmin(np.abs(np.log(doses[1:-1])-(np.log(doses[0])+np.log(doses[-1]))/2))]
    cases=[('Interior anchor',mid,rid[0],rid[-1])]
    if len(rid)>=4:
        cases+=[('Low anchor',rid[0],rid[1],rid[-2]),('High anchor',rid[-1],rid[1],rid[-2])]
    for tag,a,l,h in cases:
        if (a,l) not in prs.index or (a,h) not in prs.index:continue
        low,high=D.at[l,'BiocharAddition'],D.at[h,'BiocharAddition']
        truthL,truthH=D.at[l,'y_CropYield'],D.at[h,'y_CropYield']
        diff=np.expm1(truthL)-low/high*np.expm1(truthH)
        row=dict(design=tag,study=key[0],exp=key[-1],country=D.at[l,'Country'],
                 anchor_id=D.at[a,'row_id'],low_id=D.at[l,'row_id'],high_id=D.at[h,'row_id'],
                 anchor=D.at[a,'BiocharAddition'],low=low,high=high,observed_gap=diff)
        for model,name in models.items():
            v1,v2=prs.at[(a,l),name],prs.at[(a,h),name]
            row[model]=np.expm1(v1)-low/high*np.expm1(v2)
            row[model+'_mse']=((truthL-v1)**2+(truthH-v2)**2)/2
        choices.append(row)
c=pd.DataFrame(choices)
assert set(c[c.design=='High anchor'].low_id)==set(c[c.design=='Low anchor'].low_id)
c.to_csv(out/'Allocation_choices.csv',index=False)
scores=[]
for tag,z in c.groupby('design'):
    # Positive gap favours spreading. Both choices correct on observed ties.
    actual=z.observed_gap.values
    sid=z.study.values
    u=np.unique(sid)
    codes=np.searchsorted(u,sid)
    rng=np.random.default_rng(42)
    counts=rng.multinomial(len(u),np.ones(len(u))/len(u),10000)[:,codes]
    counts=counts/counts.sum(axis=1)[:,None]
    losses={}
    for m in ['Always low','Always high',*models]:
        pred=np.full(len(z),1 if m=='Always low' else -1) if m.startswith('Always') else z[m].values
        wrong=np.where(pred>=0,actual<-1e-9,actual>1e-9)
        losses[m]=100*wrong*np.abs(actual)
        rmse=np.nan if m.startswith('Always') else np.sqrt(z[m+'_mse'].mean())
        scores.append(dict(design=tag,method=m,n=len(z),studies=len(u),accuracy=1-wrong.mean(),
                   rmse=rmse,mean_loss=losses[m].mean(),choose_low=(pred>=0).mean()))
    for r in scores[-6:]:
        for base,nam in [('Always low','low'),('Covariates','cov')]:
            delta=losses[r['method']]-losses[base]
            r['delta_'+nam]=delta.mean()
            r['lo_'+nam],r['hi_'+nam]=np.percentile(counts@delta,[2.5,97.5])
scores=pd.DataFrame(scores)
scores.to_csv(out/'Allocation_loss.csv',index=False)
print(scores[['design','method','n','studies','accuracy','rmse','mean_loss','lo_low','hi_low','lo_cov','hi_cov']].round(4).to_string(index=False))

cost=[]
for q in [0.25,0.5,0.75,1]:
    for f in [0,.01,.025,.05]:
        w=(x.bL + (x.high/x.low-1)*(q*x.bL-f)-x.bH)/x.high
        cost.append([q,f,len(x),sum(w>1e-9),sum(w< -1e-9),sum(abs(w)<=1e-9),(w>1e-9).mean()])
pd.DataFrame(cost,columns=['response_fraction','cost_fraction','pairs','low','high','tie','low_share']).to_csv(out/'Allocation_cost.csv',index=False)
# Test sensitivity to dose spacing on the original 329 common-target set.
g=R[D.Treatment.to_numpy()[R.a]==D.Treatment.to_numpy()[R.t]].copy()
g['grp']=D.ExpKey.astype(str).to_numpy()[g.a]+'_'+D.Treatment.astype(str).to_numpy()[g.a]
g['a_rate']=D.BiocharAddition.to_numpy()[g.a]
g['t_rate']=D.BiocharAddition.to_numpy()[g.t]
g=g.groupby(['grp','a','t'],as_index=False)[['study','y','a_rate','t_rate','TRACE']].mean()
mids=[]
for name,b in g.groupby('grp'):
    rates=np.union1d(b.a_rate,b.t_rate)
    for m in rates[1:-1]:
        lo,hi=rates[0],rates[-1]
        L=b[np.isclose(b.t_rate,m)&np.isclose(b.a_rate,lo)]
        H=b[np.isclose(b.t_rate,m)&np.isclose(b.a_rate,hi)]
        if not len(L) or not len(H):continue
        pos=np.log(m/lo)/np.log(hi/lo)
        mids.append([int(L.study.iloc[0]),name,lo,m,hi,pos,max(len(L),len(H)),
                     (L.y.mean()-L.TRACE.mean())**2,(L.y.mean()-H.TRACE.mean())**2])
z=pd.DataFrame(mids,columns=['study','experiment','low','mid','high','position','multiplicity','sqL','sqH'])
assert len(z)==329 and np.isclose(np.sqrt(z.sqL.mean()),.163498492)
z.to_csv(out/'Allocation_spacing_targets.csv',index=False)
sens=[]
for label,d0 in [('All',z),('One observation per rate',z[z.multiplicity==1]),('Below central band',z[z.position<.4]),('Central band',z[z.position.between(.4,.6)]),('Above central band',z[z.position>.6]),('Geometric midpoint',z[np.isclose(z.position,.5)])]:
    a=d0.groupby('study')[['sqL','sqH']].sum().values
    if not len(a):continue
    ix=np.random.default_rng(42).integers(0,len(a),(10000,len(a)))
    v=a[ix].sum(axis=1)
    sims=100*(np.sqrt(v[:,1]/v[:,0])-1)
    sens.append([label,len(d0),len(a),np.sqrt(d0.sqL.mean()),np.sqrt(d0.sqH.mean()),
                 100*(np.sqrt(d0.sqH.mean()/d0.sqL.mean())-1),*np.percentile(sims,[2.5,97.5])])
se=pd.DataFrame(sens,columns=['subset','targets','studies','rmse_low','rmse_high','change','lo','hi'])
se.to_csv(out/'Allocation_spacing.csv',index=False)
print(se.round(4).to_string(index=False))
