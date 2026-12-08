"""06. 웹페이지용 집계 결과 JSON (원자료·개인 단위 값 미포함)."""
import pandas as pd, numpy as np, json, warnings
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
warnings.filterwarnings('ignore')
df = pd.read_pickle('/home/claude/pa/hccp_panel.pkl')
L = ['peer_coach', 'sup_coach', 'know_share', 'platform', 'rotation']
KO = dict(peer_coach='동료 코칭', sup_coach='상사 코칭', know_share='노하우 공유', platform='플랫폼 공유', rotation='직무순환')
CTRL = 'age + I(age**2) + tenure + female + C(edu_grp) + C(rank_grp) + C(ind) + C(size) + C(year)'

def ci(m, v, key='cluster'):
    lo, hi = m.conf_int().loc[v]
    return dict(b=round(float(m.params[v]), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), p=round(float(m.pvalues[v]), 4))

def cross(data, y='sat', ctrl=CTRL):
    return smf.ols(f'{y} ~ ' + ' + '.join(L) + ' + ' + ctrl, data).fit(cov_type='cluster', cov_kwds={'groups': data.firm})

def fe(data, y='sat'):
    p = data[data.n_waves >= 2].set_index(['pid', 'year'])
    r = PanelOLS(p[y], p[L + ['tenure']], entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)
    ci_ = r.conf_int()
    return {v: dict(b=round(float(r.params[v]), 4), lo=round(float(ci_.loc[v, 'lower']), 4),
                    hi=round(float(ci_.loc[v, 'upper']), 4), p=round(float(r.pvalues[v]), 4)) for v in L}

out = dict(meta=dict(source='한국직업능력연구원 인적자본기업패널 2기(HCCPⅡ) 근로자 1~4차 (2020~2023)',
                     n=int(len(df)), workers=int(df.pid.nunique()), firms=int(df.firm.nunique()),
                     panel_workers=int(df[df.n_waves >= 2].pid.nunique()), labels=KO,
                     sat_mean=round(float(df.sat.mean()), 3), sat_high=round(float(df.sat_high.mean()), 4)))
m = cross(df)
out['cross'] = {v: ci(m, v) for v in L}
out['fe'] = fe(df)
out['cross_high'] = {v: ci(cross(df, 'sat_high'), v) for v in L}
out['fe_high'] = fe(df, 'sat_high')
out['participation'] = {str(y): {v: round(float(g[v].mean()), 4) for v in L} for y, g in df.groupby('year')}
out['by_year'] = {str(y): {v: ci(cross(g, ctrl=CTRL.replace(' + C(year)', '')), v) for v in L} for y, g in df.groupby('year')}
out['by_size'] = {s: {v: ci(cross(g, ctrl=CTRL.replace(' + C(size)', '')), v) for v in L} for s, g in df.groupby('size_lbl')}
out['by_ind'] = {s: {v: ci(cross(g, ctrl=CTRL.replace(' + C(ind)', '')), v) for v in L} for s, g in df.groupby('ind_lbl')}
for k in ['by_size', 'by_ind']:
    col = 'size_lbl' if k == 'by_size' else 'ind_lbl'
    out[k + '_n'] = df[col].value_counts().astype(int).to_dict()
sem = pd.read_csv('/home/claude/pa/sem.csv', index_col=0)
out['sem'] = {v: {k: round(float(sem.loc[v, k]), 4) for k in sem.columns} for v in L}
json.dump(out, open('/home/claude/pa/results.json', 'w'), ensure_ascii=False, indent=1)
print('saved', len(json.dumps(out)), 'bytes')
print('FE(만족 4~5점 확률):', {KO[v]: out['fe_high'][v]['b'] for v in L})
