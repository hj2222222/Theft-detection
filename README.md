# hand-proximity-detector

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![YOLO](https://img.shields.io/badge/YOLO-Ultralytics-green)](https://www.ultralytics.com/)
[![Status](https://img.shields.io/badge/Status-experiment-orange)]()

**두 탐지 박스가 얼마나 가까이 있는지를 판정하는 근접 이벤트 탐지 실험**입니다.

> **범위 정정 (2027-01-01):** 원래 "절도 탐지"로 불렸지만, 실제 구현은 중심 거리
> 임계값 + 히스테리시스 판정 규칙뿐입니다. 손/사람 근접만으로 절도를 확정할 수
> 없으며, "훔치는 손"을 직접 탐지하는 모델도 없습니다. 절도 행동(시간축) 모델
> 고도화는 별도 과제로 미뤄 두었습니다.

## 목차

- [개요](#개요)
- [구조](#구조)
- [판정 로직](#판정-로직)
- [사용법](#사용법)
- [best.pt 새로 만들기](#bestpt-새로-만들기)
- [테스트](#테스트)
- [알려진 한계](#알려진-한계)
- [이력](#이력)

## 개요

- YOLO 탐지 결과에서 **가장 가까운 두 박스 쌍**의 중심 거리를 계산합니다.
- 거리가 프레임 너비 대비 비율(기본 `0.15`) 이내이면 이벤트 후보로 봅니다.
- **히스테리시스**를 적용해 한 프레임의 깜빡임으로 상태가 바뀌지 않습니다.
  - 조건 `on-frames`(기본 3) 연속 충족 → 이벤트 ON
  - 조건 미충족 `off-frames`(기본 10) 연속 → 이벤트 OFF
- 데이터 출처는 AI Hub **실내사람 이상행동** 데이터이며, 레포에는 가중치와
  원본 영상이 포함되어 있지 않습니다.

## 구조

```
hand-proximity-detector/
├── detect.py                    # YOLO 추론 + 근접 판정 CLI
├── detection_logic.py           # 순수 판정 로직 (cv2/torch 없이 테스트 가능)
├── prepare_dataset.py           # XML theft 구간 → YOLO 형식 변환
├── train_yolo.py                # YOLO 학습
├── tests/test_detection_logic.py
├── reports/hand-dataset-feasibility.md   # 손 데이터셋(HaGRIDv2) 사용 가능성 조사
├── datasets/README.md
└── requirements.txt
```

## 판정 로직

`detection_logic.py`는 의존성이 없어 단위 테스트로 검증합니다.

| 함수 / 클래스 | 역할 |
|---|---|
| `box_center(box)` | 박스 중심점 계산 |
| `closest_pair_distance(boxes)` | 가장 가까운 쌍의 중심 거리 |
| `is_close_pair(boxes, frame_width, threshold_ratio=0.15)` | 비율 임계값 판정 |
| `ThiefState(on_frames, off_frames)` | 히스테리시스 상태 전이 |

## 사용법

```bash
pip install -r requirements.txt
python detect.py --model best.pt --source test2.mp4 --no-show
```

주요 옵션:

| 옵션 | 기본값 | 설명 |
|---|---|---|
| `--model` | `./best.pt` | YOLO 가중치 경로 |
| `--source` | `./test2.mp4` | 입력 영상 경로 또는 카메라 인덱스 (예: `0`) |
| `--conf` | `0.35` | 탐지 신뢰도 임계값 |
| `--distance-threshold` | `0.15` | 프레임 너비 대비 비율 (픽셀 고정값 아님) |
| `--on-frames` | `3` | 이벤트 켜짐에 필요한 연속 충족 프레임 수 |
| `--off-frames` | `10` | 이벤트 꺼짐에 필요한 연속 미충족 프레임 수 |
| `--verbose` | — | 프레임별 탐지 수 로깅 |
| `--output` | — | 주석 처리된 영상 저장 경로 |

## best.pt 새로 만들기

```bash
python prepare_dataset.py --data-root ./data --out datasets   # mp4 + XML -> YOLO 형식
python train_yolo.py --data datasets/data.yaml --epochs 50    # -> best.pt
python detect.py --model best.pt --source test2.mp4
```

- `prepare_dataset.py`는 XML의 `theft_start`/`theft_end` 박스(사람 박스)를
  추출하므로, 손(`hand`) 판정을 재현하려면 손 라벨 데이터셋이 별도로 필요합니다.
  가능성은 [`reports/hand-dataset-feasibility.md`](reports/hand-dataset-feasibility.md)에 정리했습니다.
- `절도탐지_학습.ipynb`(ResNet50 + Conv3D + LSTM)는 Google Drive 전용 경로를
  사용해 재현이 안 되며, 가중치 형식도 `detect.py`와 다릅니다.

## 테스트

```bash
python -m pytest tests/ -q   # 4 passed
```

## 알려진 한계

- **절도 확정이 아닙니다.** 근접 이벤트 후보 표시까지만 합니다.
- 학습 라벨(`person`)과 추론 가정(`hand`)이 서로 달라, 기존 `best.pt`로는
  손 판정을 재현할 수 없습니다.
- 실제 YOLO 추론·영상 실행은 검증하지 않았습니다. 순수 로직 단위 테스트와
  `--help` 동작만 확인했습니다.
- `.gitignore`에 `*.pt`, `*.mp4`가 포함되어 가중치·영상은 커밋되지 않습니다.
  공유가 필요하면 GitHub Release를 사용하세요.

## 이력

- T2: 판정 로직 분리, 히스테리시스, 너비 대비 비율 임계값, 로깅
- T1: 손 데이터셋(HaGRIDv2) 사용 가능성 조사 — 절도 판정으로는 부적합 판정
- 프로젝트명 변경: `Theft-detection` → `hand-proximity-detector`
