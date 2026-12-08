"""03. 반복 응답자 패널: 개인 고정효과(보고서 4.3절, 그림 1).
모형: 직무만족 ~ 학습 5유형 + 근속 + 개인 고정효과 + 연도 고정효과.
보고서·웹 리포트(06_export)와 같은 모형입니다."""
import pandas as pd, numpy as np, warnings
from linearmodels.panel import PanelOLS
warnings.filterwarnings('ignore')

df = pd.read_pickle('output/hccp_panel.pkl')
L = ['peer_coach', 'sup_coach', 'know_share', 'platform', 'rotation']
KO = dict(peer_coach='동료 코칭', sup_coach='상사 코칭', know_share='노하우 공유', platform='플랫폼 공유', rotation='직무순환')

p = df[df.n_waves >= 2].set_index(['pid', 'year'])
print('패널 표본: 관측', len(p), '근로자', p.index.get_level_values(0).nunique())
for v in L:
    ch = p[v].groupby(level=0).agg(['min', 'max'])
    print(f'  {KO[v]} 참여 상태가 바뀐 근로자 비율: {((ch["min"] != ch["max"]).mean() * 100):.1f}%')

mod = PanelOLS(p.sat, p[L + ['tenure']], entity_effects=True, time_effects=True)
fe = mod.fit(cov_type='clustered', cluster_entity=True)
fe_firm = mod.fit(cov_type='clustered', clusters=p[['firm']])   # 보수적 점검: 기업 단위 군집
r = pd.DataFrame({'b': fe.params[L], 'lo': fe.conf_int().loc[L, 'lower'], 'hi': fe.conf_int().loc[L, 'upper'],
                  'p(근로자 군집)': fe.pvalues[L], 'p(기업 군집)': fe_firm.pvalues[L]})
print('-- 개인 고정효과 (근속, 연도 통제)'); print(r.rename(index=KO).round(3))
r.to_csv('output/fe.csv')
