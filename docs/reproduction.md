# 실행 및 재현 상세 설명

## 이미지 속 물체 개수를 강화학습으로 맞출 수 있을까?

인지검사에 쓸 이미지를 만들다 보니, 이미지 생성 모델이 그림은 자연스럽게 그려도 물체를 정확한 개수로 그리는 데에는 어려움이 있었습니다. 그래서 그림을 그리는 모델은 그대로 두고, 지금 그림을 보고 **하나를 추가할지, 삭제할지, 아니면 그만할지** 고르는 방법을 학습해봤습니다.

**Q-learning, SARSA, 규칙, 무작위를 같은 조건에서 비교했습니다. RL은 무작위보다 잘했지만, 이번 실험에서는 규칙보다 높은 성공률을 얻지는 못했습니다.**

팀원: `박*연` · `이*석`

이 저장소에는 최종 PPT의 Method와 Experiments를 재현하는 코드만 정리했습니다. 초기 원 실험, 프롬프트 탐색, 이전 파일럿, GPU 대기·추적 스크립트와 PPT 생성 코드는 제외했습니다. PPT 부록에 언급한 사전 도구 탐색은 이 저장소의 재현 범위가 아닙니다.

## 1. 먼저 실행해보기: GPU 없이 결과 재현

Python **3.11 이상**이면 됩니다. 아래 세 명령에는 추가 패키지, CUDA, 모델 다운로드가 필요하지 않습니다.

```bash
git clone https://github.com/Lucypothesis/Fall2026_RL_Final_Project.git
cd Fall2026_RL_Final_Project

python -m rl_count_control verify
python -m rl_count_control reproduce --output runs/reproduced
python -m unittest discover -s tests -v
```

`reproduce`는 저장된 Q-table과 실제로 생성해 기록한 이미지 편집 결과를 사용합니다. **이미지 자체를 새로 생성하는 명령은 아닙니다.**

- Q-learning·SARSA·규칙·무작위의 행동을 다시 실행합니다.
- 최종 이미지의 개수와 품질을 기존 Human evaluation과 대조합니다.
- 7,200개 관련 평가 기록과 18개 조건별 결과가 보고된 결과와 일치하는지 확인합니다.
- `runs/reproduced/`에 `comparison.csv`, `summary.json`, 전체 행동 기록과 검증 결과를 저장합니다.

출력 폴더가 이미 있으면 덮어쓰지 않습니다. 다시 실행할 때는 다른 `--output` 경로를 사용하세요.

## 2. Q-learning과 SARSA 다시 학습하기

```bash
python -m rl_count_control train --output runs/retrained
```

최대 편집 2·3·4회 × 알고리즘 2개 × 개수 표현 방식 2개 × seed 5개, 총 **60개 Q-table**을 학습합니다. 각 설정은 10,000 episode입니다. CPU에서 실행되며 이미지 모델을 호출하지 않습니다.

기본 설정으로 실행하면 재학습한 Q-table, 학습 곡선, Test 평가 결과가 기존 최종 실험과 일치하는지도 검사합니다. 모델은 `runs/retrained/models/`에 저장됩니다.

설치나 코드 연결만 빠르게 확인하고 싶다면:

```bash
python -m rl_count_control train --episodes 30 --output runs/smoke
```

이 짧은 실행은 소프트웨어 확인용이고, **PPT에 나온 학습 결과가 아닙니다.**

### 학습 설정

| 항목 | 설정 |
|---|---|
| 알고리즘 | 표형 Q-learning / SARSA |
| 학습 횟수 | 설정별 10,000 episode |
| 학습 seed | 11, 23, 37, 53, 71 |
| α / γ | 0.3 / 1.0 |
| ε | episode에 따라 1.0 → 0.05로 선형 감소 |
| 행동 | `add`, `remove`, `stop` |
| 편집 비용 | 편집할 때마다 −0.05 |
| 종료 보상 | 마지막 자동 확인 개수가 목표와 같으면 +1 |
| 최대 편집 | 각각 2회, 3회, 4회로 따로 학습 |

목표에 도달했더라도 RL에 정답 종료 행동을 강제로 넣지 않았습니다. `stop`도 학습할 행동입니다. 마지막 허용 편집으로 목표에 도달하면 그 단계 보상은 `−0.05 + 1 = +0.95`입니다. `stop` 자체에는 편집 비용이 없습니다. Q값 동점일 때는 무작위로 선택합니다.

### 무엇을 보고 행동을 고르나?

공통으로 물체 종류, 배경, 남은 편집 기회, 지금까지 추가한 횟수를 봅니다. 개수 정보만 다음 두 방식으로 바꿨습니다.

- `count_goal`: 현재 개수와 목표 개수를 각각 알려줍니다. 예: `(3, 5)`.
- `delta`: 둘의 차이만 알려줍니다. `현재 − 목표`이므로 같은 예에서는 `−2`, 즉 2개 부족입니다.

원본 ID, 이미지 파일명, Train/Test 구분, Human evaluation 정답, 다음 편집 결과는 Q-table의 state에 넣지 않았습니다. 이 간단한 state가 완전한 Markov state라고 증명한 것은 아닙니다.

Q-learning과 SARSA는 같은 표 구조와 탐색 설정을 사용합니다. Q-learning은 다음 state의 최대 Q값, SARSA는 실제로 고른 다음 action의 Q값으로 갱신합니다. Test에서는 탐색을 끄고 greedy로 실행합니다.

## 3. 데이터와 Human evaluation

- 물체: 사과 / 컵. 배경: 흰 배경 / 테이블.
- 서로 다른 원본 **16장**, Train 8장 / Test 8장.
- 원본마다 처음 자동으로 확인한 개수의 `−2, −1, 0, +1, +2`를 목표로 정했습니다. 목표는 편집 중에 바꾸지 않았습니다.
- 원본마다 서로 다른 편집 seed 기록을 2세트 모았습니다. seed는 [configs/experiment.json](../configs/experiment.json)에 있습니다.
- 각 단계에서 추가와 삭제 두 갈래를 실제로 실행했습니다. 추가했으니 개수가 반드시 +1이 됐다고 가정하지 않습니다.
- 1·2회차까지 192회, 3회차에서 256회, 4회차에서 512회를 더해 **총 960회 편집**했습니다. 원본까지 합치면 **976장**입니다.
- Train과 Test는 각각 `8장 × 목표 5개 × 편집 기록 2세트 = 80개 과제`입니다. **원본 80장이나, 서로 독립된 80개 장면이 아닙니다.**

학습과 행동 선택, 보상에는 **자동 모델이 확인한 개수**만 사용했습니다. 최종 평가는 [data/human_review.csv](../data/human_review.csv)의 Human evaluation으로 진행했습니다.

**성공 = 실제 개수가 목표와 같음 + 품질 정상(`yes`)**입니다. 품질은 물체의 모양·스타일과 기존 대상·배경이 보존됐는지 확인했습니다. 삭제하기로 한 대상은 보존 판정에서 제외했습니다. 평균 편집 횟수에는 실패와 조기 종료도 포함합니다. 따라서 평균이 낮다는 것만으로 더 효율적이라고 판단하지 않습니다.

95% 구간은 같은 원본의 목표·편집 기록·학습 seed를 먼저 묶고, **Test 원본 8장 단위**로 bootstrap했습니다. 여러 번 확인한 동일 Test를 재사용한 탐색적 비교입니다. 일반적인 이미지 전체에 대한 정확도나 Q-learning의 통계적 우위를 주장하는 결과는 아닙니다.

## 4. 최종 결과

아래 성공률은 Human evaluation 결과이며, 4회 조건의 평균 편집은 실패도 포함한 값입니다.

| 방법 | 개수를 알려준 방식 | 최대 2회 성공률 | 최대 3회 성공률 | 최대 4회 성공률 | 4회 조건 평균 편집 |
|---|---|---:|---:|---:|---:|
| 규칙 | 적으면 추가 / 많으면 삭제 / 같으면 종료 | 88.75% | 97.50% | **98.75%** | 1.39 |
| Q-learning | 개수 차이만 | 84.50% | 93.00% | **96.50%** | 1.39 |
| SARSA | 개수 차이만 | 84.25% | 91.50% | **94.75%** | 1.33 |
| Q-learning | 현재·목표를 각각 | 62.50% | 70.50% | 68.75% | 1.31 |
| SARSA | 현재·목표를 각각 | 61.50% | 67.50% | 68.25% | 1.26 |
| 무작위 | 개수 정보로 선택하지 않음 | 18.75% | 19.50% | 19.25% | 1.63 |

개수 차이만 알려준 쪽이 이번 Test에서는 더 잘 맞췄습니다. 편집 기회를 늘리면 좋아지는 경우가 많았지만, 모든 방법이 계속 좋아진 것은 아니었습니다. RL이 규칙을 앞서지는 못했다는 결과도 그대로 남겼습니다.

### 그래프 만들기

```bash
python -m pip install -e '.[plots]'
python -m rl_count_control plot --output runs/figures
```

학습 곡선은 **Train에서 자동으로 개수를 확인한 성공률**입니다. 선은 학습 seed 5개의 평균, 음영은 평균 ± 표본 표준편차입니다. Test의 Human evaluation 성공률과는 다릅니다. 학습 곡선 6개, 최대 편집 횟수 비교, 개수 표현 방식 비교 그림을 저장합니다.

![실제 기록으로 그린 2·3·4회 조건의 학습 곡선](../assets/learning_curves.png)

## 5. 저장된 학습 결과 다운로드

이번 프로젝트는 **이미지 모델을 새로 학습하거나 fine-tuning하지 않았습니다.** 학습한 것은 신경망이 아니라 Q-table입니다. 그래서 별도 학습 신경망 가중치는 없고, 실제 사용한 **Q-table 60개**를 모두 공개합니다.

- [최대 2회 Q-tables](../artifacts/models/horizon2.json)
- [최대 3회 Q-tables](../artifacts/models/horizon3.json)
- [최대 4회 Q-tables](../artifacts/models/horizon4.json)
- [학습된 Q-table 전체 ZIP 다운로드](https://github.com/Lucypothesis/Fall2026_RL_Final_Project/releases/download/v1.0.0/trained_q_tables.zip)
- [전체 학습 곡선 CSV](../artifacts/learning_curve.csv)
- [조건별 성공률·평균 편집·95% 구간](../artifacts/reference_summary.json)

예를 들어 `horizon4.json`의 `q_delta__seed11`은 최대 4회 조건에서, 개수 차이를 보고 학습한 Q-learning 모델입니다. JSON에는 학습 설정과 state별 action 점수가 들어 있습니다. 원본 이미지나 Human evaluation 정답을 모델 파일에 저장한 것은 아닙니다.

## 6. 원본 이미지 다운로드와 선택 GPU 실행

### 실제로 사용한 976장 확인하기

이미지는 Git 저장소 용량을 줄이기 위해 Release에 따로 두었습니다. **CPU 학습·결과 재현에는 다운로드하지 않아도 됩니다.**

[실제 이미지 캐시 다운로드 — 약 761 MiB](https://github.com/Lucypothesis/Fall2026_RL_Final_Project/releases/download/v1.0.0/final_image_cache.tar.gz)

```bash
python -m rl_count_control download-images
python -m rl_count_control verify --images
```

다운로드 시 압축파일 SHA-256과 976장 각각의 픽셀 파일 해시를 확인합니다. 파일은 Git에서 제외한 `data/images/`에 저장됩니다. 자동 개수 확인의 원문 응답은 [data/counter_predictions.json](../data/counter_predictions.json), 편집 프롬프트와 seed는 [data/collection.json](../data/collection.json)에 있습니다.

### 이미지를 새로 모으기: 비용이 큰 선택 실행

사용한 고정 모델은 다음과 같습니다. 두 모델 모두 이 프로젝트에서 가중치를 업데이트하지 않았습니다.

| 역할 | 공식 모델 / 고정 revision |
|---|---|
| 생성·편집 | [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/tree/e7b7dc27f91deacad38e78976d1f2b499d76a294) |
| 개수 확인 | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) |

CUDA PyTorch와 [requirements-images.txt](../requirements-images.txt)의 선택 패키지가 필요합니다. 기존 환경은 PyTorch 2.6.0+cu124, Diffusers 0.37.1, Transformers 5.9.0이었습니다. 모델 사용 조건과 접근 권한은 각 공식 모델 페이지를 확인하세요. 모델 가중치는 이 저장소에 재배포하지 않습니다.

```bash
python -m pip install -r requirements-images.txt

# 계획 확인만: GPU 모델을 로드하거나 호출하지 않습니다.
python -m rl_count_control collect --output runs/new_collection

# 실제 새 이미지 생성: 여유 VRAM30 GiB와 충분한 RAM/저장공간이 필요합니다.
# 모델이 캐시에 없을 때만 --download-models로 공식 모델을 다운로드합니다.
CUDA_VISIBLE_DEVICES=0 python -m rl_count_control collect \
  --output runs/new_collection --gpu 0 --execute --download-models
```

전체 실행은 최대 원본 생성 16회, 편집 960회, 개수 확인 976회를 사용합니다. 추가는 아래쪽 좌우 위치를 번갈아 지정하고, 삭제는 오른쪽 물체 하나를 짧게 지시합니다. 이 위치 선택은 RL 행동이 아니라 고정 편집 규칙입니다. 개수 확인에는 최종 목표나 Human evaluation 정답을 전달하지 않습니다.

새 수집 결과의 `human_review.csv`는 **빈칸**으로 만듭니다. 새 픽셀에 기존 정답을 붙이거나 미판정을 `yes`로 처리하지 않습니다. 아래처럼 로컬 검수 화면을 열 수 있습니다.

```bash
python -m http.server 8000 --directory runs/new_collection
# 브라우저에서 http://localhost:8000/review.html
```

중단된 추론은 자동 재시도하지 않습니다. 모델 revision과 seed가 같아도 환경에 따라 픽셀이 달라질 수 있으므로, 새 이미지의 결과가 PPT와 같다고 가정하지 않습니다. **PPT 숫자를 정확히 재현하려면 위의 저장된 실제 기록을 사용하세요.** 새 수집 자료를 새 실험으로 쓰려면 별도의 Human evaluation과 데이터 검증·학습 설정이 필요합니다.

공개 준비 과정에서는 새 GPU 추론을 하지 않았습니다. GPU 호출부는 최종 실험 코드를 정리한 것이고, 검증은 기존 실제 기록의 재실행, CPU 재학습, 유닛 테스트와 mock 수집 테스트로 진행했습니다.

## 7. 코드 구성

```text
rl_count_control/
  core.py          # State, 환경, Q-learning, SARSA, 규칙·무작위, source-group bootstrap
  data.py          # 측정 데이터·정답 분리와 무결성 검사
  experiment.py    # 학습, 저장 정책 재실행, Human evaluation
  plots.py         # 기록으로 그래프 생성
  images.py        # 고정 FLUX·Qwen 호출과 최종 프롬프트
  collection.py    # 선택 GPU 수집; 자동 재시도·자동 정답 채우기 없음
  review.py        # 새 이미지의 로컬 검수 화면
  download.py      # 선택 이미지 다운로드·해시 검사
configs/           # 실제 모델 revision, 프롬프트, seed와 학습 설정
data/              # 측정 전이, 자동 개수 응답, Human evaluation, 해시
artifacts/         # 실제 학습된 Q-tables와 보고된 기준 결과
tests/             # 알고리즘·재현·정답 누출 방지 테스트
```

기존 경로에 의존하지 않는 독립 정리본입니다. 핵심 TD 구현의 난수 사용 순서와 동점 선택 방식까지 유지해서, 저장 모델과 재학습 결과를 대조할 수 있게 했습니다. 테스트의 mock 데이터는 소프트웨어 확인용이며 실험 결과에 포함하지 않습니다.

공개 전 확인한 내용은 [artifacts/reproduction_checks.json](../artifacts/reproduction_checks.json)에 정리했습니다. 저장 정책의 7,200개 평가 기록뿐 아니라, 60개 Q-table을 각각 10,000 episode로 다시 학습했을 때의 모델과 학습 곡선도 모두 일치했습니다.

향후에는 새 물체·배경과 독립적인 Test에서 다시 비교하고, 보상값과 편집 비용을 바꿔보려 합니다. 위치나 지시문 선택까지 행동을 넓히는 것도 생각해볼 수 있지만, 그 경우에도 강한 규칙 기준선과 함께 비교해야 한다고 생각했습니다.

이 저장소는 별도 소스 코드 라이선스를 지정하지 않았습니다. 외부 패키지와 모델에는 각 프로젝트의 라이선스가 적용됩니다.
