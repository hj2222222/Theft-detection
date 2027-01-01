# resnet50 + conv3d LSTM을 이용한 절도탐지 시스템 과제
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
- `--distance-threshold`: 두 손 중심 거리 임계값, 픽셀 (기본 `150`)
- `--output`: 주석 처리된 영상을 저장할 경로
- `--no-show`: 화면 표시 끄기

## 주의사항

- `best.pt`와 `test2.mp4`는 레포에 포함되어 있지 않습니다. 실행하려면 학습된 가중치와 테스트 영상을 직접 준비해야 합니다.
- 학습 노트북(torchvision)과 추론 스크립트(Ultralytics YOLO)의 프레임워크가 서로 다릅니다. 추론 모델을 재현하려면 `detect.py`와 동일한 YOLO 학습 파이프라인이 필요합니다.
- `.gitignore`에 `*.pt`, `*.mp4`가 포함되어 있어 앞으로의 가중치/영상 커밋은 차단됩니다. 공유가 필요하면 GitHub Release에 업로드하세요.

## 트러블 슈팅

- 과제 진행 학습을 진행할 때 accuracy가 계속 일정하게 나오는 문제가 있었음
  - 학습률 그리고 데이터 클래스 불균형의 문제
- 학습률을 더 작게 조정, 그리고 절도 라벨링된 파일 개수와 동일하게 파일을 랜덤 샘플링하여 학습을 진행
