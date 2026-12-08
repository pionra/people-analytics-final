"""03. 반복 응답자 패널: 개인 고정효과, 교차지연(2021->2022)."""
import pandas as pd, numpy as np, warnings
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
warnings.filterwarnings('ignore')

df = pd.read_pickle('/home/claude/pa/hccp_panel.pkl')
L = ['peer_coach', 'sup_coach', 'know_share', 'platform', 'rotation']
KO = dict(peer_coach='동료 코칭', sup_coach='상사 코칭', know_share='노하우 공유', platform='플랫폼 공유', rotation='직무순환')

p = df[df.n_waves >= 2].copy()
rk = {'사원': 0, '주임대리': 1, '과장이상': 2, '생산반장': 1}
p['rank_n'] = p.rank_grp.map(rk).astype(float)
p = p.set_index(['pid', 'year'])
print('패널 표본: 관측', len(p), '근로자', p.index.get_level_values(0).nunique())
for v in L:
    ch = p[v].groupby(level=0).agg(['min', 'max'])
    print(f'  {KO[v]} 참여 상태가 바뀐 근로자 비율: {((ch["min"] != ch["max"]).mean() * 100):.1f}%')
fe = PanelOLS(p.sat, p[L + ['tenure', 'rank_n']], entity_effects=True, time_effects=True).fit(
    cov_type='clustered', cluster_entity=True)
r = pd.DataFrame({'b': fe.params[L], 'lo': fe.conf_int().loc[L, 'lower'], 'hi': fe.conf_int().loc[L, 'upper'], 'p': fe.pvalues[L]})
print('-- 개인 고정효과 (within R2=%.3f)' % fe.rsquared_within); print(r.rename(index=KO).round(3))
pool = smf.ols('sat ~ ' + ' + '.join(L) + ' + tenure + rank_n + C(year)', p.reset_index()).fit(
    cov_type='cluster', cov_kwds={'groups': p.reset_index().pid})
print('-- 같은 패널 표본의 통합 OLS(비교용)'); print(pool.params[L].rename(index=KO).round(3))
pd.DataFrame({'FE': fe.params[L], 'FE_p': fe.pvalues[L], 'pooled': pool.params[L]}).to_csv('/home/claude/pa/fe.csv')

# 교차지연: 2021 -> 2022
a = df[df.year == 2021].set_index('pid'); b = df[df.year == 2022].set_index('pid')
m = a.join(b, lsuffix='_t1', rsuffix='_t2', how='inner')
m['rel_t1'] = m[['peer_coach_t1', 'sup_coach_t1', 'know_share_t1']].sum(axis=1)
m['rel_t2'] = m[['peer_coach_t2', 'sup_coach_t2', 'know_share_t2']].sum(axis=1)
m['sys_t1'] = m[['platform_t1', 'rotation_t1']].sum(axis=1)
m['sys_t2'] = m[['platform_t2', 'rotation_t2']].sum(axis=1)
for v in ['sat', 'rel', 'sys']:
    m[f'{v}_t1z'] = (m[f'{v}_t1'] - m[f'{v}_t1'].mean()) / m[f'{v}_t1'].std()
    m[f'{v}_t2z'] = (m[f'{v}_t2'] - m[f'{v}_t2'].mean()) / m[f'{v}_t2'].std()
print('\n-- 교차지연 (2021->2022, n=%d, 표준화 계수)' % len(m))
c = {'cluster': m.firm_t1}
for y, xs in [('sat_t2z', 'sat_t1z + rel_t1z + sys_t1z'), ('rel_t2z', 'rel_t1z + sat_t1z + sys_t1z'), ('sys_t2z', 'sys_t1z + sat_t1z + rel_t1z')]:
    f = smf.ols(f'{y} ~ {xs}', m).fit(cov_type='cluster', cov_kwds={'groups': m.firm_t1})
    print(y, f.params.drop('Intercept').round(3).to_dict(), 'p', f.pvalues.drop('Intercept').round(4).to_dict())
