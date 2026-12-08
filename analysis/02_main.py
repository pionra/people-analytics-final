"""02. 기술통계, 주분석(OLS·HLM), 강건성."""
import pandas as pd, numpy as np, warnings
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
warnings.filterwarnings('ignore')

df = pd.read_pickle('/home/claude/pa/hccp_panel.pkl')
L = ['peer_coach', 'sup_coach', 'know_share', 'platform', 'rotation']
KO = dict(peer_coach='동료 코칭', sup_coach='상사 코칭', know_share='노하우 공유', platform='플랫폼 공유', rotation='직무순환')
CTRL = 'age + I(age**2) + tenure + female + C(edu_grp) + C(rank_grp) + C(ind) + C(size) + C(year)'
SD = df.sat.std()

print('== 기술통계')
print('만족 평균 %.2f, SD %.2f, 4~5점 비율 %.1f%%' % (df.sat.mean(), SD, df.sat_high.mean() * 100))
print((df.groupby('year')[L].mean() * 100).round(1).rename(columns=KO))
print('유형 간 상관(phi):'); print(df[L].corr().round(2).rename(index=KO, columns=KO))
print('참여 유형 수 분포(%):', (df.n_learn.value_counts(normalize=True).sort_index() * 100).round(1).to_dict())
raw = pd.DataFrame({KO[v]: [df.loc[df[v] == 1, 'sat'].mean(), df.loc[df[v] == 0, 'sat'].mean()] for v in L},
                   index=['참여', '비참여']).T
raw['차이'] = raw['참여'] - raw['비참여']; raw['d'] = raw['차이'] / SD
print('단순 평균 비교:'); print(raw.round(3))

def ols(data, y='sat', extra=''):
    f = f'{y} ~ ' + ' + '.join(L) + ' + ' + CTRL + extra
    return smf.ols(f, data).fit(cov_type='cluster', cov_kwds={'groups': data.firm})

def tab(m, label):
    r = pd.DataFrame({'b': m.params[L], 'lo': m.conf_int().loc[L, 0], 'hi': m.conf_int().loc[L, 1], 'p': m.pvalues[L]})
    r['b_sd'] = r.b / SD
    r.index = [KO[i] for i in r.index]
    print(f'-- {label} (n={int(m.nobs)}, R2={m.rsquared:.3f})'); print(r.round(3))
    return r

print('\n== 주분석')
m0 = smf.ols('sat ~ ' + CTRL, df).fit()
m1 = ols(df); tab(m1, 'M1 OLS 전체, 기업 군집 SE')
print('ΔR2 (학습 5유형 추가):', round(m1.rsquared - m0.rsquared, 4))
print('H2 Wald: 시스템평균 - 관계평균 =',
      m1.t_test('(platform + rotation)/2 - (peer_coach + sup_coach + know_share)/3 = 0').summary_frame().round(4).to_dict('records'))

hlm0 = smf.mixedlm('sat ~ 1', df, groups=df.firm).fit()
icc = hlm0.cov_re.iloc[0, 0] / (hlm0.cov_re.iloc[0, 0] + hlm0.scale)
print('ICC(기업):', round(icc, 3))
hlm = smf.mixedlm('sat ~ ' + ' + '.join(L) + ' + ' + CTRL, df, groups=df.firm).fit()
print('-- M2 HLM 기업 무선절편'); print(pd.DataFrame({'b': hlm.params[L], 'p': hlm.pvalues[L]}).rename(index=KO).round(3))

print('\n== 강건성')
res = {}
res['M1 전체'] = m1.params[L]
nf = df[df.ind == 3]; res['비금융서비스'] = ols(nf).params[L]
res['만족 3문항 평균'] = ols(df, 'sat_mean3').params[L]
for y in sorted(df.year.unique()):
    d = df[df.year == y]
    res[str(y)] = smf.ols('sat ~ ' + ' + '.join(L) + ' + ' + CTRL.replace(' + C(year)', ''), d).fit(
        cov_type='cluster', cov_kwds={'groups': d.firm}).params[L]
X = pd.get_dummies(df[L + ['age', 'tenure', 'female', 'edu_grp', 'rank_grp', 'ind', 'size', 'year']].astype(
    {'ind': 'category', 'size': 'category', 'year': 'category'}), drop_first=True).astype(float)
om = OrderedModel(df.sat, X, distr='logit').fit(method='bfgs', disp=False, maxiter=500)
res['순서형 로짓(OR)'] = np.exp(om.params[L])
print(pd.DataFrame(res).rename(index=KO).round(3))
pd.DataFrame(res).to_csv('/home/claude/pa/robust.csv')
