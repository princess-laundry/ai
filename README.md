# 사이드포커스 (SideFocus) · AI 파트

**측면 자세 인식 기반 집중 관리 앱**

> 건국대학교 2026학년도 2학기 졸업프로젝트 I (3177-003)

책상 옆에 세운 스마트폰 하나로 공부 중 거북목을 알려 주고, 공부 시간과 자세를 한 기록으로 남기는 Android 앱이에요. 이 저장소는 그중 **AI 파트(자세 판정)**예요.

| 저장소 | 내용 |
|---|---|
| **[ai](https://github.com/princess-laundry/ai)** (이 저장소) | 자세 판정기(Kotlin·Python), 판정 기준값을 정하는 PC 분석 도구, 검증 |
| [frontend](https://github.com/princess-laundry/frontend) | Android 앱 (화면, 카메라, 기록 저장·업로드) |
| [backend](https://github.com/princess-laundry/backend) | 서버 (인증, 세션·통계 저장, 판정 기준값 배포) |

## 프로젝트 소개

- **문제:** 공부 타이머는 시간만, 자세 교정 앱은 자세만 기록하고, 전용 센서는 기기를 사서 몸에 붙여야 해요.
- **해결:** 스마트폰 카메라로 옆모습을 보고 거북목을 판정하고, 공부 세션 기록에 자세 비율을 함께 남겨요(예: 공부 1시간 중 바른 자세 72%).
- **개인정보:** 카메라 영상과 관절 좌표는 폰 메모리에서만 쓰고 버려요. 서버에는 시간과 자세 상태만 저장해요.
- 의료 진단이 아니라, 공부 중 자세 습관을 바로 알려 주는 것이 목표예요.

## 주요 기능 (AI 파트)

1. **자세 판정기:** 앱에 들어가는 Kotlin 판정기와, 똑같이 동작하는 PC용 Python 판정기
   - MediaPipe Pose(lite)가 찾은 코·귀·어깨·골반 좌표로 판정해요(초당 5프레임).
   - 상태는 바른 자세 / 거북목 / 자리비움이에요.
2. **판정 기준값 분석 도구:** 촬영 영상 → 관절 추출 → 정답 라벨 → 기준값 탐색 → 머신러닝(SVM·RF)·개인 기준(캘리브레이션)과 비교 → 서버 등록용 SQL
3. **고정 기준값 평가:** 외부 테스터 영상에 앱과 같은 판정기를 돌려 정확도·오탐·미탐을 계산해요.
4. **검증:** Python과 Kotlin 판정기가 같은 입력에 같은 결과를 내는지 자동 테스트(오차 10⁻⁶)
5. **실기기 처리 지연 측정 코드:** 앱에서 프레임 분석 시간의 p50·p95를 기록해요.

## 판정 방식

![판정 규칙 모식도](docs/images/judge-examples.png)

- **① 골반→귀 기울기:** 골반과 귀를 이은 선이 수직에서 앞으로 기운 각도. 머리를 내밀어도, 허리를 숙여도 커져요. 기준 **15°** (서버 설정 `t2_angle`, 버전 2)
- **② 고개 숙임:** 귀와 코를 이은 선이 수평에서 아래로 숙인 각도. 허리는 편 채 고개만 숙인 자세를 잡아요. 기준 **42°**
- 둘 중 하나라도 넘은 프레임이 **최근 2초 중 70% 이상**이면 거북목으로 바꿔요. 잠깐 움직인 것으로 경고가 깜빡이지 않게 하기 위해서예요.
- 처리 순서: 신뢰도 0.5 미만 점 제외 → 잘 보이는 쪽 몸 선택 → 코 위치로 앞쪽 방향 통일(왼쪽·오른쪽 어느 쪽에서 찍어도 같은 값) → 최근 5프레임 중앙값 → 판정
- 예외: 2초 넘게 사람이 안 보이면 자리비움, 어깨–골반 길이가 처음보다 30% 넘게 바뀌면 구도 재설정 안내

자세한 정의는 [feature-spec.md](docs/feature-spec.md)에 있어요.

## 결과

기준값은 **팀원 영상**으로 정하고, 평가는 **팀원이 아닌 3명의 영상**에 기준값을 고정한 채 했어요.

| 목표 (계획서) | 결과 | 판정 |
|---|---|---|
| 자세별 정확도 ≥ 85% | 바른 자세 90.4% · 거북목 96.1% (Macro F1 0.953) | 달성 |
| 미탐률 ≤ 20% | 0% (거북목 구간 5건 모두 검출) | 달성 |
| 오탐 ≤ 3회/시간 | 6.6회/시간 (18분 자유 공부 영상에서 2회) | 미달 |
| 처리 지연 p95 ≤ 200ms | 측정 코드 연결 완료, 실기기 측정 전 | 판단 보류 |

개발 단계 비교 (팀원 3명, 2초 구간 113개, 한 명씩 빼고 평가):

| 방식 | Macro F1 | 결론 |
|---|---|---|
| **규칙 (15°·42°)** | **0.970** (정확도 97.3%) | 앱에 적용 |
| Random Forest | 0.951 | 미적용 (규칙 대비 +0.05 이상일 때만 교체) |
| SVM | 0.909 | 미적용 |
| 규칙 + 개인 기준(캘리브레이션) | 0.890 | 미적용 (코드는 유지) |

> 표본이 작아(3명, 약 5분) 예비 결과예요. 파일럿과 본 테스트(8~10명)에서 같은 방법으로 다시 평가해요.

## Demo

- **판정 방식:** 위의 [판정 규칙 모식도](docs/images/judge-examples.png)
- **앱 실행 화면·시연 영상:** [frontend 저장소](https://github.com/princess-laundry/frontend)
- **직접 실행해 보기:** 영상 없이 합성 데이터로 전체 분석 흐름(관절 → 기준값 탐색 → 머신러닝 비교 → 앱 시뮬레이션 → 서버 SQL)을 끝까지 돌려 볼 수 있어요. 결과는 `outputs/demo/report.md`에 생겨요. 합성 데이터라 나오는 수치는 실제 성능이 아니에요.
  ```powershell
  cd python
  python -m venv .venv
  .venv\Scripts\python -m pip install -r requirements.txt
  .venv\Scripts\python -m pip install -e .
  .venv\Scripts\python -m posture_ai demo
  ```

실험 영상과 사진은 촬영 동의 범위(팀 PC에만 보관, 프로젝트 종료 시 삭제)에 따라 올리지 않아요.

## 참여 팀원

| 이름 | 학번 | 담당 |
|---|---|---|
| 이지민 | 202312368 | 백엔드 |
| 정유빈 | 202312376 | AI (자세 판정) |
| 신보연 | 202412362 | Android 앱 |

## 개발 기간

2026년 9월 ~ 2026년 12월 (2026학년도 2학기)

---

## 저장소 구조

```
ai/
├── docs/
│   ├── feature-spec.md        전처리·특징값·판정 규칙 (앱·PC 공통 기준)
│   ├── recording-protocol.md  실험 촬영 방법
│   ├── labeling-guide.md      정답 라벨 기준, Cohen's κ
│   ├── integration.md         프론트·백엔드 연동 안내
│   └── images/                README 그림
├── python/                    PC 분석 도구 (posture_ai 패키지) + 테스트
├── kotlin/                    앱에 넣는 판정기(com.sidefocus.core) + 테스트
└── fixtures/golden/           Python ↔ Kotlin 일치 검증 데이터
```

| 파일 | 역할 |
|---|---|
| `kotlin/.../PostureEstimator.kt` | 앱 판정기 (상태 머신) |
| `kotlin/.../PostureFeatures.kt` | 각도 계산, 방향 통일, 측면 선택 |
| `kotlin/.../PostureCalibration.kt` | 개인 기준 측정 (현재 앱에서는 끔) |
| `kotlin/.../PostureLatency.kt` | 실기기 처리 지연 측정 |
| `python/src/posture_ai/` | 위와 같은 판정기(Python), 관절 추출, 라벨, 기준값 탐색, 머신러닝 비교, 평가, 내보내기 |

## 시작하기 (Windows)

```powershell
cd python
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pytest            # Python 테스트
.venv\Scripts\python -m posture_ai demo   # 합성 데이터로 전체 파이프라인 → outputs/demo/report.md
```

Kotlin 판정기 테스트(JDK 21 필요):

```powershell
cd kotlin
$env:JAVA_HOME = "C:\Program Files\Java\jdk-21"   # JAVA_HOME이 잘못 잡혀 있을 때만
.\gradlew test                    # 단위 테스트 + Python golden 일치 테스트
.\gradlew verifyAgainstFrontend   # 옆 폴더 ../frontend/core 소스·테스트와 함께 컴파일·테스트
```

> 경로에 한글이 있으면 Gradle 테스트가 클래스를 못 찾는 문제가 있어서, 빌드 결과물은 자동으로 사용자 임시 폴더에 생겨요.

## 실제 데이터로 분석하기

촬영 방법은 [recording-protocol.md](docs/recording-protocol.md), 라벨 기준은 [labeling-guide.md](docs/labeling-guide.md)에 있어요.

```powershell
cd python
.venv\Scripts\python -m posture_ai model                       # MediaPipe lite 모델 준비(앱과 같은 파일인지 SHA 확인)
.venv\Scripts\python -m posture_ai extract                     # data/videos → data/landmarks (5fps)
.venv\Scripts\python -m posture_ai label-whole S1_normal --posture normal   # 자세별로 나눠 찍은 영상
.venv\Scripts\python -m posture_ai label-script S1_R --start 4.2 --repeats 3  # 한 영상에서 자세를 바꿔 찍은 경우
.venv\Scripts\python -m posture_ai visualize S1_R              # 스켈레톤·상태·라벨을 겹친 검수 영상
.venv\Scripts\python -m posture_ai kappa A.csv B.csv           # 라벨러 일치도
.venv\Scripts\python -m posture_ai analyze --version 2         # → outputs/real/report.md, thresholds.sql, model_*.onnx
.venv\Scripts\python -m posture_ai evaluate --device-p95 118   # 파일럿·본 테스트: 기준값 고정 평가 → outputs/evaluation/evaluation.md
```

`data/`와 `outputs/`는 git에 올라가지 않아요. 영상을 OneDrive 밖(예: `C:\posture-data`)에 두려면 명령마다 `--data C:\posture-data`를 붙여요.

- **외부 테스터(파일럿·본 테스트) 평가는 `evaluate`로 해요.** `analyze`는 기준값을 그 데이터로 다시 골라서 성능이 부풀려져요.

## 판정 규칙을 고칠 때

1. `python/src/posture_ai/features.py`·`estimator.py`를 수정해요.
2. `python -m posture_ai golden`으로 golden 파일을 다시 만들어요.
3. `kotlin/.../PostureFeatures.kt`·`PostureEstimator.kt`를 같은 규칙으로 고쳐요.
4. `pytest`와 `gradlew test`가 모두 통과해야 해요. golden이 오래됐거나 두 언어 결과가 다르면 테스트가 실패해요.
5. [feature-spec.md](docs/feature-spec.md)도 함께 고쳐요.

## 한계와 향후 과제

- **작은 표본:** 기준값은 팀원 3명, 평가는 외부 테스터 3명(약 5분)이에요. 본 테스트(8~10명)에서 같은 방법으로 다시 평가해요.
- **오탐(6.6회/시간):** 2회 모두 고개나 몸을 카메라 쪽으로 돌려 옆모습이 무너진 순간이었어요. 옆모습에서 가려진 반대쪽 몸에도 MediaPipe가 높은 신뢰도를 줘서 판정기가 좌우를 번갈아 고르는 문제가 겹쳤어요. 측면 선택을 고정하고, 옆모습이 아닌 순간에는 판정을 보류하는 방향으로 보완할 계획이에요.
- **필기 중 경고:** 필기할 때는 실제로 자세가 무너져 경고가 계속 이어질 수 있어요. 알림은 30초 간격으로 제한했고, 경고 간격과 문구는 파일럿에서 조정해요.
- **실기기 성능:** 처리 지연·배터리·발열은 실기기에서 아직 재지 않았어요.
- **환경:** 폰 1대, 실내 몇 곳에서만 시험했어요. 카메라는 정확히 옆(90°), 1~1.5m, 책상 높이에 두는 것을 전제로 해요.
