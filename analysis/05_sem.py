"""05. 구조방정식 (보고서 4.5절). 2023년 횡단 자료.
1) 측정모형 비교: 1요인 / 2요인(신뢰·만족) / 3요인(조직 신뢰·동료 신뢰·만족)
2) 구조모형: 학습 -> 조직 신뢰(O), 동료 신뢰(P) -> 직무만족(S), 기업 단위 군집 부트스트랩 간접효과."""
import pandas as pd, numpy as np, warnings, semopy
warnings.filterwarnings('ignore')
df = pd.read_pickle('output/hccp_panel.pkl')
L = ['peer_coach', 'sup_coach', 'know_share', 'platform', 'rotation']
KO = dict(peer_coach='동료 코칭', sup_coach='상사 코칭', know_share='노하우 공유', platform='플랫폼 공유', rotation='직무순환')
ITEMS = ['trust_coop', 'trust_peer', 'fair', 'trust_mgmt', 'sat', 'sat_work', 'sat_pay', 'sat_rel']
d = df[df.year == 2023].dropna(subset=ITEMS).copy()
d['small'] = (d['size'] == 1).astype(int)
for c in ['age', 'tenure']: d[c] = (d[c] - d[c].mean()) / d[c].std()

def fit_stats(desc, data):
    m = semopy.Model(desc); m.fit(data, obj='MLW'); st = semopy.calc_stats(m).T
    return m, {k: round(float(st.loc[k].iloc[0]), 3) for k in ['CFI', 'TLI', 'RMSEA']}

S_ITEMS = 'S =~ sat + sat_work + sat_pay + sat_rel'
MEAS = {
    '1요인': 'G =~ ' + ' + '.join(ITEMS),
    '2요인(신뢰·만족)': 'T =~ trust_coop + trust_peer + fair + trust_mgmt\n' + S_ITEMS,
    '3요인(조직 신뢰·동료 신뢰·만족)': 'O =~ fair + trust_mgmt\nP =~ trust_coop + trust_peer\n' + S_ITEMS + '\nfair ~~ sat_pay',
}
print('n', len(d)); print('== 측정모형 비교')
meas_rows = []
for k, desc in MEAS.items():
    m, st = fit_stats(desc, d); meas_rows.append({'모형': k, **st}); print(' ', k, st)
pd.DataFrame(meas_rows).to_csv('output/sem_measurement.csv', index=False)
m3, _ = fit_stats(MEAS['3요인(조직 신뢰·동료 신뢰·만족)'], d)
e = m3.inspect(std_est=True)
lat = ['O', 'P', 'S']
print('표준화 적재치:'); print(e[(e.op == '~') & e.rval.isin(lat)][['rval', 'lval', 'Est. Std']].round(2).to_string(index=False))
print('잠재변수 상관:'); print(e[(e.op == '~~') & e.lval.isin(lat) & e.rval.isin(lat) & (e.lval != e.rval)][['lval', 'rval', 'Est. Std']].round(2).to_string(index=False))

X = ' + '.join(L); C = 'age + tenure + female + small'
STRUCT = MEAS['3요인(조직 신뢰·동료 신뢰·만족)'] + f"""
O ~ {X} + {C}
P ~ {X} + {C}
S ~ O + P + {X} + {C}
O ~~ P
"""
ms, st = fit_stats(STRUCT, d)
print('== 구조모형 적합도', st)
pd.Series(st).to_csv('output/sem_fit.csv')

def paths(model):
    r = model.inspect(); r = r[r.op == '~']
    g = lambda l, rv: r[(r.lval == l) & (r.rval == rv)].Estimate.iloc[0]
    bO, bP = g('S', 'O'), g('S', 'P')
    return {v: dict(aO=g('O', v), aP=g('P', v), direct=g('S', v), indO=g('O', v) * bO, indP=g('P', v) * bP) for v in L}, bO, bP

est, bO, bP = paths(ms)
print(f'조직 신뢰 -> 만족 b={bO:.3f}, 동료 신뢰 -> 만족 b={bP:.3f}')
rng = np.random.default_rng(42); firms = d.firm.unique(); boots = []
for i in range(200):  # 기업 단위 군집 부트스트랩
    s = rng.choice(firms, len(firms), replace=True)
    bd = pd.concat([d[d.firm == f] for f in s])
    mm = semopy.Model(STRUCT); mm.fit(bd, obj='MLW')
    pe, _, _ = paths(mm); boots.append({f'{v}|{k}': pe[v][k] for v in L for k in ['indO', 'indP']})
B = pd.DataFrame(boots)
rows = []
for v in L:
    rows.append({'type': v, '학습→조직신뢰': est[v]['aO'], '학습→동료신뢰': est[v]['aP'], '직접(학습→만족)': est[v]['direct'],
                 '간접_조직': est[v]['indO'], '간접_조직_lo': B[f'{v}|indO'].quantile(.025), '간접_조직_hi': B[f'{v}|indO'].quantile(.975),
                 '간접_동료': est[v]['indP'], '간접_동료_lo': B[f'{v}|indP'].quantile(.025), '간접_동료_hi': B[f'{v}|indP'].quantile(.975)})
res = pd.DataFrame(rows).set_index('type')
print(res.rename(index=KO).round(3).to_string())
res.to_csv('output/sem.csv')
pd.Series({'bO': bO, 'bP': bP}).to_csv('output/sem_b.csv')
