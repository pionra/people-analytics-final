import json, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import logging, platform as _pf; logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
plt.rcParams['font.family']=(['AppleGothic'] if _pf.system()=='Darwin' else ['Pretendard','Malgun Gothic','NanumGothic'])+['sans-serif']  # 설치된 한글 글꼴 사용
plt.rcParams['axes.unicode_minus']=False
R=json.load(open('output/results.json')); L=['sup_coach','platform','know_share','peer_coach','rotation']; KO=R['meta']['labels']
fig,ax=plt.subplots(figsize=(7.2,3.4),dpi=220)
for i,v in enumerate(L):
    for k,(key,col,lab,dy) in enumerate([('cross','#257de0','횡단 분석 (전체 38,785건)',-0.16),('fe','#f47230','개인 고정효과 (반복 응답 8,206명)',0.16)]):
        e=R[key][v]; y=i+dy
        ax.plot([e['lo'],e['hi']],[y,y],color=col,lw=2,solid_capstyle='round')
        ax.plot(e['b'],y,'o',ms=7,color=col,mec='white',mew=1.5,label=lab if i==0 else None)
        ax.text(e['hi']+0.006,y,f"{e['b']:.3f}"+('' if e['p']<.05 else ' (n.s.)'),va='center',fontsize=7.5,color='#444')
ax.axvline(0,color='#999',lw=0.8)
ax.set_yticks(range(len(L))); ax.set_yticklabels([KO[v] for v in L],fontsize=9); ax.invert_yaxis()
ax.set_xlabel('직무만족(5점 척도) 차이: 참여 − 비참여, 95% 신뢰구간',fontsize=8.5,color='#444')
ax.tick_params(axis='x',labelsize=8,colors='#666'); ax.tick_params(axis='y',length=0)
for s in ['top','right','left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color('#bbb'); ax.grid(axis='x',color='#eee',lw=0.6); ax.set_axisbelow(True)
ax.set_xlim(-0.07,0.27)
ax.legend(loc='lower right',fontsize=7.8,frameon=False)
plt.tight_layout(); plt.savefig('output/fig1.png',facecolor='white')
