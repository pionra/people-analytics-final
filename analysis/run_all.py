"""전체 분석 실행: python analysis/run_all.py (저장소 최상위 폴더에서 실행)
원자료(TXT 4개)는 ./data 폴더에 두거나, 환경변수 HCCP_DIR로 위치를 지정하세요."""
import subprocess, sys, time
steps = ['01_build', '02_main', '03_panel', '04_moderation', '05_sem', '06_export', 'fig1']
for s in steps:
    t = time.time(); print(f'\n===== {s} =====', flush=True)
    subprocess.run([sys.executable, f'analysis/{s}.py'], check=True)
    print(f'({time.time() - t:.0f}초)')
print('\n완료: output/ 폴더에 결과가 저장되었습니다.')
