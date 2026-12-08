"""전체 분석 실행.

어디서 실행해도 됩니다. 이 파일이 analysis/ 안에 있든 프로젝트 최상위에 있든,
프로젝트 폴더(analysis/와 data/가 있는 곳)를 스스로 찾아 그 위치에서 실행합니다.
원자료 TXT 4개는 프로젝트의 data/ 폴더에 두거나, 환경변수 HCCP_DIR로 위치를 지정하세요.
"""
import os, subprocess, sys, time
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parent if here.name == 'analysis' else here
if not (root / 'analysis').is_dir():
    sys.exit(f'analysis 폴더를 찾지 못했습니다: {root}')
os.chdir(root)
print(f'프로젝트 폴더: {root}')
print(f'파이썬: {sys.executable} ({sys.version.split()[0]})')

data_dir = Path(os.environ.get('HCCP_DIR', 'data'))
need = ['HCCP_2ndWave_Work_1st_v2.txt', 'HCCP_2ndWave_Work_2nd_v2.txt',
        'HCCP_2ndWave_Work_3rd_v3.txt', 'HCCP_2ndWave_Work_4th.txt']
missing = [f for f in need if not (data_dir / f).exists()]
if missing:
    sys.exit(f'원자료가 없습니다 ({data_dir.resolve()}): {missing}')

try:
    import pandas, statsmodels, linearmodels, semopy, matplotlib  # noqa: F401
except ImportError as e:
    sys.exit(f'패키지가 없습니다: {e.name}. 가상환경에서 "uv pip install -r requirements.txt"를 먼저 실행하세요.')

steps = ['01_build', '02_main', '03_panel', '04_moderation', '05_sem', '06_export', '07_extensions', 'fig1']
for s in steps:
    t = time.time(); print(f'\n===== {s} =====', flush=True)
    subprocess.run([sys.executable, str(root / 'analysis' / f'{s}.py')], check=True)
    print(f'({time.time() - t:.0f}초)')
print('\n완료: output/ 폴더에 결과가 저장되었습니다.')
