"""07. 보강 분석 (보고서 4.1절 기여 인식, 4.3절 지연효과).
1) 참여자의 직무능력 기여 인식 (Q15A2~E2, 참여자만 응답하는 구조적 비응답 → 참여자로 한정)
2) 이전 시점 참여 → 다음 시점 만족 (이전 만족 통제, 기업 군집 SE), 연도 쌍별 및 2021→2022 제외 통합."""
import pandas as pd, numpy as np, json, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
df = pd.read_pickle('output/hccp_panel.pkl')
L = ['peer_coach', 'sup_coach', 'know_share', 'platform', 'rotation']
KO = dict(peer_coach='동료 코칭', sup_coach='상사 코칭', know_share='노하우 공유', platform='플랫폼 공유', rotation='직무순환')
EFF = dict(peer_coach='eff_peer', sup_coach='eff_sup', know_share='eff_share', platform='eff_plat', rotation='eff_rot')

print('== 1) 참여율과 참여자의 직무능력 기여 인식(1~5점)')
perc = {}
for y, g in df.groupby('year'):
    perc[str(y)] = {v: dict(rate=round(float(g[v].mean()), 4), eff=round(float(g.loc[g[v] == 1, EFF[v]].mean()), 3),
                            n=int(g.loc[g[v] == 1, EFF[v]].notna().sum())) for v in L}
    print(y, {KO[v]: (f"{perc[str(y)][v]['rate']*100:.1f}%", perc[str(y)][v]['eff']) for v in L})
print('비참여자의 기여 인식 응답 수(0이어야 함):', {KO[v]: int(df.loc[df[v] == 0, EFF[v]].notna().sum()) for v in L})

print('\n== 2) 이전 시점 참여 → 다음 시점 만족 (이전 만족 통제)')
CT = 'sat_t1 + age + tenure + female + C(rank_grp) + C(ind) + C(size)'
pairs = {}
for a, b in [(2020, 2021), (2021, 2022), (2022, 2023)]:
    x = df[df.year == a].set_index('pid'); y = df[df.year == b].set_index('pid')
    m = x.join(y[['sat']].rename(columns={'sat': 'sat_t2'}), how='inner').rename(columns={'sat': 'sat_t1'})
    m['pair'] = f'{a}-{b}'; pairs[f'{a}-{b}'] = m
lag = {}
def fit(d, label, extra=''):
    f = smf.ols('sat_t2 ~ ' + ' + '.join(L) + ' + ' + CT + extra, d).fit(cov_type='cluster', cov_kwds={'groups': d.firm})
    ci = f.conf_int()
    lag[label] = {'n': int(len(d)), 'stability': round(float(f.params.sat_t1), 3),
                  **{v: dict(b=round(float(f.params[v]), 4), lo=round(float(ci.loc[v, 0]), 4), hi=round(float(ci.loc[v, 1]), 4), p=round(float(f.pvalues[v]), 4)) for v in L}}
    print(f"  {label} (n={len(d)}, 이전 만족 계수 {f.params.sat_t1:.2f}):",
          {KO[v]: f"{f.params[v]:.3f}{'*' if f.pvalues[v] < .05 else ''}" for v in L})
for k, d in pairs.items(): fit(d, k)
fit(pd.concat([pairs['2020-2021'], pairs['2022-2023']]), '통합(2021-2022 제외)', ' + C(pair)')
fit(pd.concat(pairs.values()), '통합(전체)', ' + C(pair)')

R = json.load(open('output/results.json'))
R['perception'] = perc; R['lagged'] = lag
json.dump(R, open('output/results.json', 'w'), ensure_ascii=False, indent=1)
print('\nresults.json에 perception, lagged 추가')
