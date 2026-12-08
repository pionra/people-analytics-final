"""04. 조절효과: 소통 풍토(H4), 기업규모(H5). 횡단 + 개인 고정효과."""
import pandas as pd, numpy as np, warnings
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS
warnings.filterwarnings('ignore')

df = pd.read_pickle('/home/claude/pa/hccp_panel.pkl')
L = ['peer_coach', 'sup_coach', 'know_share', 'platform', 'rotation']
KO = dict(peer_coach='동료 코칭', sup_coach='상사 코칭', know_share='노하우 공유', platform='플랫폼 공유', rotation='직무순환')
CTRL = 'age + I(age**2) + tenure + female + C(edu_grp) + C(rank_grp) + C(ind) + C(size) + C(year)'

comm_items = ['comm_org', 'voice', 'comm_dept']
print('소통 척도 alpha:', end=' ')
it = df[comm_items].dropna(); k = len(comm_items)
print(round(k / (k - 1) * (1 - it.var().sum() / it.sum(axis=1).var()), 3))
df['comm'] = df[comm_items].mean(axis=1)
df['comm_z'] = (df.comm - df.comm.mean()) / df.comm.std()
df['small'] = (df['size'] == 1).astype(int)
d = df.dropna(subset=['comm_z'])

out = {}
for mod in ['comm_z', 'small']:
    inter = ' + '.join(f'{v}:{mod}' for v in L)
    m = smf.ols(f'sat ~ {" + ".join(L)} + {mod} + {inter} + {CTRL}', d).fit(cov_type='cluster', cov_kwds={'groups': d.firm})
    out[mod] = pd.DataFrame({'주효과': m.params[L].values,
                             '상호작용': [m.params[f'{v}:{mod}'] for v in L],
                             'p': [m.pvalues[f'{v}:{mod}'] for v in L]}, index=[KO[v] for v in L])
    print(f'\n-- 횡단 조절: {mod}'); print(out[mod].round(3))

# 규모별 하위표본 계수 (웹 필터용)
size_tab = {}
for s, g in d.groupby('size_lbl'):
    m = smf.ols('sat ~ ' + ' + '.join(L) + ' + ' + CTRL.replace(' + C(size)', ''), g).fit(cov_type='cluster', cov_kwds={'groups': g.firm})
    size_tab[s] = pd.Series({KO[v]: f'{m.params[v]:.3f}' + ('*' if m.pvalues[v] < .05 else '') for v in L})
    size_tab[s]['n'] = len(g)
print('\n-- 기업규모별 계수'); print(pd.DataFrame(size_tab))

# 개인 고정효과에서의 조절 (규모는 개인 내 불변이므로 소통만)
p = d[d.n_waves >= 2].set_index(['pid', 'year'])
X = p[L + ['comm_z', 'tenure']].copy()
for v in L: X[f'{v}_x_comm'] = p[v] * p.comm_z
fe = PanelOLS(p.sat, X, entity_effects=True, time_effects=True).fit(cov_type='clustered', cluster_entity=True)
print('\n-- 개인 고정효과 + 소통 조절')
print(pd.DataFrame({'b': fe.params, 'p': fe.pvalues}).round(3))
