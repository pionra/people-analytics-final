# 비공식 학습은 직무만족을 바꾸는가

피플애널리틱스 People Analytics 기말 개인프로젝트 웹 리포트 · 나인경 (U2025038)

- 웹 리포트: https://pa.pionra.work
- 데이터: 한국직업능력연구원 인적자본기업패널 2기(HCCPⅡ) 근로자 1~4차 원자료 (2020–2023), 실데이터

## 구성
| 경로 | 내용 |
|---|---|
| `index.html` | 웹 리포트 (Plotly.js, 서버 없이 작동) |
| `results.json` | 페이지에 쓰인 집계 결과 (계수·신뢰구간·집단별 표본 수) |
| `analysis/01_build.py` | 1~4차 통합, 변수 코딩, 표본 확정 |
| `analysis/02_main.py` | 기술통계, OLS·HLM, 강건성 |
| `analysis/03_panel.py` | 개인 고정효과, 반복 응답 구조 점검 |
| `analysis/04_moderation.py` | 소통·기업규모 조절 |
| `analysis/05_sem.py` | 구조방정식, 기업 군집 부트스트랩 |
| `analysis/06_export.py` | 웹용 집계 결과 생성 |

## 분석 재현 방법
1. 한국직업능력연구원(https://da.krivet.re.kr)에서 HCCPⅡ 근로자 1~4차 원자료를 내려받아, 저장소 최상위에 `data/` 폴더를 만들고 아래 4개 파일을 넣습니다.
   - `HCCP_2ndWave_Work_1st_v2.txt`, `HCCP_2ndWave_Work_2nd_v2.txt`, `HCCP_2ndWave_Work_3rd_v3.txt`, `HCCP_2ndWave_Work_4th.txt`
2. 패키지 설치: `pip install -r requirements.txt`
3. 저장소 최상위 폴더에서 실행: `python analysis/run_all.py`
4. 결과는 `output/` 폴더에 저장됩니다 (`results.json`, `robust.csv`, `fe.csv`, `sem.csv`, `sem_measurement.csv`, `fig1.png` 등). 전체 실행 시간은 약 1~2분입니다.

| 스크립트 | 내용 | 보고서 위치 |
|---|---|---|
| `01_build.py` | 1~4차 통합, 변수 코딩, 결측 처리, 표본 확정 | 3.1, 3.4절 |
| `02_main.py` | 기술통계, OLS·HLM, ICC, 순서형 로짓, 하위표본 | 4.1, 4.2, 4.6절 |
| `03_panel.py` | 개인 고정효과(근로자·기업 군집 표준오차) | 4.3절 |
| `04_moderation.py` | 소통·기업규모 조절 | 4.4절 |
| `05_sem.py` | 측정모형 비교(1·2·3요인), 구조방정식, 기업 군집 부트스트랩 | 3.5, 4.5절 |
| `06_export.py` | 웹 리포트용 집계 결과 | 웹 리포트 |
| `07_extensions.py` | 참여자 기여 인식, 다음 해 만족과의 관계(지연효과) | 4.1, 4.3절 |
| `fig1.py` | 그림 1 | 4.3절 |

## 재현 실행 기록
`logs/run_log_2026-12-10.txt`는 제출자가 개인 컴퓨터에서 `python analysis/run_all.py`를 실행한 전체 출력입니다(2026-12-10 00:04 KST, Python 3.12). 표본 수, 계수, 적합도 등 집계 결과만 담겨 있으며, 최종보고서의 수치와 일치합니다.

## 원자료 안내
HCCP 원자료는 이 저장소에 포함하지 않습니다(`.gitignore`로 제외). 원자료는 KRIVET에서 직접 신청해 주세요.
