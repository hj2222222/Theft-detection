# 학습 데이터 안내

이 레포에는 **학습 데이터가 포함되어 있지 않습니다.**

- 원본 학습 노트북(`절도탐지_학습.ipynb`)은 Google Drive 전용 경로
  (`/content/drive/MyDrive/ai기반 ocr/컴퓨터비전/이상행동감지/data`)에서만 실행됐고,
  AI Hub **실내사람 이상행동** 데이터(`image_id/*.mp4` + `labels_id/*.xml`)를 사용했습니다.
  Colab에서 뽑은 영상 6개만 활용했고, 데이터 파일 자체는 레포에 업로드되지 않았습니다.
- 원본 노트북이 만든 가중치는 `best_model_weights2.pth`(torchvision ResNet50+Conv3D+LSTM)이며,
  `detect.py`가 찾는 `best.pt`(Ultralytics YOLO)와 형식이 달라 사용할 수 없습니다.

## best.pt 새로 만들기

1. AI Hub에서 **실내사람 이상행동** 데이터셋을 신청·다운로드합니다.
   https://www.aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&aihubDataSe=data&dataSetSn=71550
2. `image_id/`, `labels_id/` 구조를 유지한 채 `data/`에 둡니다.
3. YOLO 형식으로 변환합니다.

   ```bash
   python prepare_dataset.py --data-root ./data --out datasets
   ```

4. 학습합니다.

   ```bash
   pip install -r requirements.txt
   python train_yolo.py --data datasets/data.yaml --epochs 50
   ```

   완료 후 `best.pt`가 레포 루트에 복사됩니다.

> 참고: XML의 `theft_start`/`theft_end` 박스는 절도 이벤트 구간의 사람 박스입니다.
> `detect.py`의 "손 2개 중심 거리 <= 150px" 판정은 손(hand) 라벨 데이터가 필요하므로,
> 손 데이터셋으로 교체해 학습해야 합니다. `prepare_dataset.py --class-name hand`로
> 클래스 이름을 바꿀 수 있습니다.
