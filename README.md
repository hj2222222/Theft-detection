# hand-proximity-detector — 손/객체 근접 이벤트 탐지 (실험)

> **이름 변경 및 범위 정정 (2027-01-01):** 이 프로젝트는 원래 "절도 탐지"로 불렸지만,
> 실제 구현은 **두 탐지 박스의 중심 거리가 임계값 이내이면 이벤트로 표시하는 근접 규칙**뿐입니다.
> 손/사람 근접만으로 절도를 확정할 수 없으며, "훔치는 손"을 직접 탐지하는 모델도 없습니다.
> 따라서 절도 확정 기능은 보류하고, 근접 이벤트 탐지 실험으로 이름을 바꾸었습니다.
> 절도 행동(시간축) 모델 고도화는 별도 과제로 미룹니다.

<img src='./thief.png'>

## 개요

- 데이터: AI Hub 실내사람 이상행동 데이터
  https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71550
- Google Colab에서 진행한 관계로 동영상 데이터는 6개만 뽑아서 활용
- 데이터는 각 프레임별로 사진을 가져와 저장 후 3프레임씩 묶음
- 라벨링은 XML 파일의 theft start/end 태그를 사용해 절도 시작과 끝의 데이터를 가져와 라벨링

## 파일

| 파일 | 설명 |
|---|---|
| `절도탐지_학습.ipynb` | Colab에서 학습한 노트북 (ResNet50 + Conv3D + LSTM, torchvision 기반) |
| `detect.py` | YOLO 기반 추론 스크립트 (손 2개 탐지 + 중심 거리 판정) |
| `model.png` | 모델 구조도 |
| `thief.png` | 결과 예시 이미지 |

## 사용법

```bash
pip install -r requirements.txt
python detect.py --model best.pt --source test2.mp4
```

옵션:

- `--model`: YOLO 가중치 경로 (기본 `./best.pt`)
- `--source`: 입력 영상 경로 또는 카메라 인덱스 (기본 `./test2.mp4`, 예: `0`)
- `--conf`: 탐지 신뢰도 임계값 (기본 `0.35`)
- `--distance-threshold`: 두 탐지 중심 거리 임계값, 프레임 너비 대비 비율 (기본 `0.15`)
- `--output`: 주석 처리된 영상을 저장할 경로
- `--no-show`: 화면 표시 끄기

## best.pt 새로 만들기

레포에는 학습 데이터와 `best.pt`가 없습니다 (`datasets/README.md` 참조). AI Hub
**실내사람 이상행동** 데이터를 받아 아래 순서로 학습하면 `best.pt`가 생성됩니다.

```bash
pip install -r requirements.txt
python prepare_dataset.py --data-root ./data --out datasets   # mp4 + XML -> YOLO 형식
python train_yolo.py --data datasets/data.yaml --epochs 50    # -> best.pt
python detect.py --model best.pt --source test2.mp4
```

- `prepare_dataset.py`는 XML의 `theft_start`/`theft_end` 박스를 추출합니다. `detect.py`의
  "손 2개 근접" 판정은 손(hand) 라벨 데이터가 필요합니다.
- 학습 노트북의 `best_model_weights2.pth`(torchvision)는 `detect.py`와 형식이 달라 사용할 수 없습니다.

## 주의사항

- `best.pt`와 `test2.mp4`는 레포에 포함되어 있지 않습니다. 실행하려면 학습된 가중치와 테스트 영상을 직접 준비해야 합니다.
- 학습 노트북(torchvision)과 추론 스크립트(Ultralytics YOLO)의 프레임워크가 서로 다릅니다. 추론 모델을 재현하려면 `detect.py`와 동일한 YOLO 학습 파이프라인이 필요합니다.
- `.gitignore`에 `*.pt`, `*.mp4`가 포함되어 있어 앞으로의 가중치/영상 커밋은 차단됩니다. 공유가 필요하면 GitHub Release에 업로드하세요.

## 트러블 슈팅

- 과제 진행 학습을 진행할 때 accuracy가 계속 일정하게 나오는 문제가 있었음
  - 학습률 그리고 데이터 클래스 불균형의 문제
- 학습률을 더 작게 조정, 그리고 절도 라벨링된 파일 개수와 동일하게 파일을 랜덤 샘플링하여 학습을 진행
