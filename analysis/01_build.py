"""01. HCCPⅡ 근로자 1~4차 통합 및 분석용 데이터 구축."""
import pandas as pd, numpy as np

import os
os.makedirs('output', exist_ok=True)
U = os.environ.get('HCCP_DIR', 'data') + '/'  # HCCP 원자료 폴더 (기본: ./data)
FILES = {2020: (20, 'HCCP_2ndWave_Work_1st_v2.txt'),
         2021: (21, 'HCCP_2ndWave_Work_2nd_v2.txt'),
         2022: (22, 'HCCP_2ndWave_Work_3rd_v3.txt'),
         2023: (23, 'HCCP_2ndWave_Work_4th.txt')}
LEARN = {'Q15A1': 'peer_coach', 'Q15B1': 'sup_coach', 'Q15C1': 'know_share',
         'Q15D1': 'platform', 'Q15E1': 'rotation'}
EFFECT = {'Q15A2': 'eff_peer', 'Q15B2': 'eff_sup', 'Q15C2': 'eff_share', 'Q15D2': 'eff_plat', 'Q15E2': 'eff_rot'}
OTHER = {'ID1': 'firm', 'ID3': 'pid', 'IND1': 'ind', 'SCALE': 'size',
         'Q261': 'sat', 'Q26A': 'sat_work', 'Q26B': 'sat_pay', 'Q26C': 'sat_rel',
         'Q22D': 'trust_coop', 'Q22F': 'comm_org', 'Q24B': 'voice', 'Q24C': 'comm_dept',
         'Q24D': 'trust_peer', 'Q24E': 'fair', 'Q24F': 'trust_mgmt',
         'DQ01': 'sex', 'DQ02A': 'birth', 'DQ04': 'edu', 'Q01A': 'entry', 'Q03B': 'rank'}

frames, flow = [], []
for year, (yy, f) in FILES.items():
    p = f'W{yy}'
    cols = {p + k: v for k, v in {**OTHER, **LEARN, **EFFECT}.items()}
    d = pd.read_csv(U + f, sep='\t', usecols=list(cols), low_memory=False).rename(columns=cols)
    for c in d.columns:
        if c != 'pid':
            d[c] = pd.to_numeric(d[c].astype(str).str.strip().replace('', np.nan), errors='coerce')
    d['year'] = year
    flow.append((year, len(d)))
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
n0 = len(df)

# 코딩: 참여 1/2 -> 1/0
for v in LEARN.values():
    df[v] = (df[v] == 1).astype(int)
# 특수결측(-9 등) 및 범위 밖 값 -> NaN
likert = ['sat', 'sat_work', 'sat_pay', 'sat_rel', 'trust_coop', 'comm_org', 'voice', 'comm_dept',
          'trust_peer', 'fair', 'trust_mgmt'] + list(EFFECT.values())
for v in likert:
    df.loc[~df[v].between(1, 5), v] = np.nan
df.loc[df.birth < 1900, 'birth'] = np.nan
df.loc[(df.entry < 1950) | (df.entry > df.year), 'entry'] = np.nan
df['age'] = df.year - df.birth
df['tenure'] = df.year - df.entry
df['female'] = (df.sex == 2).astype(int)
df['edu_grp'] = pd.cut(df.edu, [0, 3, 4, 5, 7], labels=['고졸이하', '전문대', '대졸', '대학원'])
df['rank'] = df['rank'].where(df['rank'].between(1, 8))
df['rank_grp'] = df['rank'].map({1: '사원', 2: '주임대리', 3: '주임대리', 4: '과장이상', 5: '과장이상',
                                 6: '과장이상', 7: '과장이상', 8: '생산반장'})
df['ind_lbl'] = df.ind.map({1: '제조', 2: '금융', 3: '비금융서비스'})
df['size_lbl'] = df['size'].map({1: '100~299인', 2: '300~999인', 3: '1000인이상'})
df['relational'] = df[['peer_coach', 'sup_coach', 'know_share']].sum(axis=1)
df['systemic'] = df[['platform', 'rotation']].sum(axis=1)
df['n_learn'] = df.relational + df.systemic
df['sat_mean3'] = df[['sat_work', 'sat_pay', 'sat_rel']].mean(axis=1)
df['sat_high'] = (df.sat >= 4).astype(float).where(df.sat.notna())

core = ['sat', 'age', 'tenure', 'female', 'edu_grp', 'rank_grp', 'ind', 'size']
an = df.dropna(subset=core).copy()

# 반복 응답 구조
an['n_waves'] = an.groupby('pid').year.transform('nunique')
an.to_pickle('output/hccp_panel.pkl')

print('원자료 응답 수:', flow, '합계', n0)
for c in core:
    print(f'  결측 {c}: {df[c].isna().sum()}')
print('분석 표본:', len(an), f'(제외 {n0 - len(an)}건)', '고유 근로자', an.pid.nunique(), '기업', an.firm.nunique())
print('응답 차수 분포:', an.drop_duplicates('pid').n_waves.value_counts().sort_index().to_dict())
print('비금융서비스:', (an.ind == 3).sum())
