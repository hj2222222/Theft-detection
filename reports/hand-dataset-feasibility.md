# 손 데이터셋 사용 가능성 조사 (T1, 2027-01-01)

전제: 추론 기준을 "손 2개 근접"으로 유지하고, 학습 라벨을 `person`에서 `hand`로 통일한다.
판정은 "절도 확정"이 아니라 "의심 구간"으로 표기한다 (근접만으로 절도는 확정 불가).

## 결론

**가능하다.** HaGRIDv2가 사실상 유일하게 실용적인 후보로, 바운딩 박스 + COCO/YOLO 변환기까지 제공해
`prepare_dataset.py`의 `hand` 라벨 경로와 그대로 맞닿는다. 다만 전체 1.5TB라 클래스 부분 다운로드가 필수이며,
실제 절도 상황(진열대·물건)과 거리가 있어 추가 도메인 데이터(자작 촬영/라벨링)가 병행되어야 한다.

## 후보 비교

| 데이터셋 | 규모 | 라벨 | 라이선스 | 접근성 | 적합도 |
|---|---|---|---|---|---|
| **HaGRIDv2** | 1,086,158장, 1.5TB (FullHD) | 제스처 33클래스 + 바운딩 박스, `no_gesture` 200,390 박스 | CC-BY 4.0 (수정본 CC-BY-SA 변형) — 원문 PDF 확인 필요 | 클래스별 zip 부분 다운로드, `hagrid_to_yolo.py` 제공 | **높음** (부분 다운로드 시) |
| HaGRIDv2 512px | 119.4GB | 동일 | 동일 | 단일 zip | 중간 (용량은 줄지만 여전히 큼) |
| EgoHands | 4,800장 (Roboflow 공개본) | hand 박스 | 원본 논문 데이터 — Roboflow 공개본 라이선스 별도 확인 필요 | Roboflow 공개 페이지 | 중간 (1인칭 카메라, CCTV와 도메인 괴리) |
| Roboflow Universe 기타 hand | 수천 장 | hand | 대부분 CC BY 4.0 | API 키 + 다운로드 | 낮음 (품질·규모 검증 필요) |

## 검증한 사실

- HaGRIDv2 README: train 821,458 / val 99,200 / test 165,500, `user_id` 기준 분할, 65,977명, 거리 0.5~4m.
- 클래스별 zip이 실제로 응답함: `no_gesture.zip` HTTP 200, Content-Length 517,860,551 (약 494MB).
- `converters/hagrid_to_yolo.py` 존재 — YOLO 변환 지원.
- 이 컨테이너 디스크는 519GB 여유, RAM 31GB, CPU 24코어. 전체 1.5TB는 불가, 클래스 2~3개(약 100GB)는 가능.
- 다운로드 서버는 Sber Cloud OBS(러시아) — 네트워크/정책상 접근성은 이 환경에서 `no_gesture.zip` HEAD만 확인했고, 대량 다운로드 실측은 안 했다.

## 권장 경로

1. `no_gesture` + `grabbing` + `palm` 등 2~3개 클래스만 받아 `hand` 단일 클래스(YOLO) 로 부분 검증.
   - `no_gesture`는 자연스러운 손 자세 포함이라 도메인에 가장 가까움.
2. 변환 후 `prepare_dataset.py`의 `hand` 분기 재활용 → `train_yolo.py` 학습 → `detect.py`의 `ThiefState` 판정.
3. CCTV 도메인 괴리 보완: 자작 촬영 200~500장 라벨링을 섞는 것을 최종 단계로 둔다 (작업자 시간 필요).
4. 판정 문구는 "절도"가 아니라 "의심 구간"으로 바꿀 것 (T2에서 이미 히스테리시스로 깜빡임은 완화됨).

## 미확인 사항

- HaGRID 원 라이선스 PDF의 상업/재배포 조건 (CC-BY-SA 변형인지 최종 확인 필요).
- Sber OBS에서 대량 다운로드의 안정성·속도 (실측 미수행).
- EgoHands 원본 라이선스 (Roboflow 공개본과 다를 수 있음).
