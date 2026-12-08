"""05. SEM: 학습 -> 조직 신뢰 풍토(잠재) -> 직무만족(잠재). 2023 횡단, 부트스트랩 간접효과."""
import pandas as pd, numpy as np, warnings, semopy
warnings.filterwarnings('ignore')
df = pd.read_pickle('/home/claude/pa/hccp_panel.pkl')
L = ['peer_coach', 'sup_coach', 'know_share', 'platform', 'rotation']
KO = dict(peer_coach='동료 코칭', sup_coach='상사 코칭', know_share='노하우 공유', platform='플랫폼 공유', rotation='직무순환')
d = df[df.year == 2023].dropna(subset=['trust_coop', 'trust_peer', 'fair', 'trust_mgmt', 'sat_work', 'sat_pay', 'sat_rel']).copy()
d['small'] = (d['size'] == 1).astype(int)
for c in ['age', 'tenure']: d[c] = (d[c] - d[c].mean()) / d[c].std()
X = ' + '.join(L)
desc = f"""
TRUST =~ trust_coop + trust_peer + fair + trust_mgmt
SAT =~ sat + sat_work + sat_pay + sat_rel
TRUST ~ {X} + age + tenure + female + small
SAT ~ TRUST + {X} + age + tenure + female + small
"""
m = semopy.Model(desc); m.fit(d, obj='MLW')
st = semopy.calc_stats(m).T
print('n', len(d)); print(st.loc[['CFI', 'TLI', 'RMSEA', 'chi2', 'DoF']].round(3))
est = m.inspect(std_est=True)
reg = est[est.op == '~']
a = reg[(reg.lval == 'TRUST') & reg.rval.isin(L)].set_index('rval')
b = reg[(reg.lval == 'SAT') & (reg.rval == 'TRUST')].iloc[0]
c = reg[(reg.lval == 'SAT') & reg.rval.isin(L)].set_index('rval')
print('TRUST -> SAT: b=%.3f (std %.3f)' % (b.Estimate, b['Est. Std']))
print('측정모형 적재치(표준화):'); print(est[est.op == '=~'][['lval', 'rval', 'Est. Std']].round(2).to_string(index=False))

def indirect(data):
    mm = semopy.Model(desc); mm.fit(data, obj='MLW'); e = mm.inspect()
    r = e[e.op == '~']
    bb = r[(r.lval == 'SAT') & (r.rval == 'TRUST')].Estimate.iloc[0]
    return {v: r[(r.lval == 'TRUST') & (r.rval == v)].Estimate.iloc[0] * bb for v in L}
rng = np.random.default_rng(42); boots = []
firms = d.firm.unique()
for i in range(200):  # 기업 단위 군집 부트스트랩
    s = rng.choice(firms, len(firms), replace=True)
    boots.append(indirect(pd.concat([d[d.firm == f] for f in s])))
B = pd.DataFrame(boots)
ind = indirect(d)
res = pd.DataFrame({'a(학습→신뢰)': a.Estimate[L], '직접(학습→만족)': c.Estimate[L], '간접(a×b)': pd.Series(ind),
                    '간접 95%CI 하한': B.quantile(.025), '간접 95%CI 상한': B.quantile(.975)})
res['간접 비중'] = res['간접(a×b)'] / (res['간접(a×b)'] + res['직접(학습→만족)'])
print(res.rename(index=KO).round(3))
res.to_csv('/home/claude/pa/sem.csv')
