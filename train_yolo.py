"""YOLO 학습 스크립트 — detect.py가 사용하는 best.pt를 새로 학습합니다.

기존 학습 노트북은 torchvision ResNet50+Conv3D+LSTM을 Google Drive 경로에서
학습해 `best_model_weights2.pth`를 만들었으므로, detect.py(Ultralytics YOLO)가
사용하는 `best.pt`와는 맞지 않았습니다. 이 스크립트는 YOLO 형식 데이터셋으로
학습해 `runs/detect/train/weights/best.pt`를 생성합니다.

사용 예:
    python train_yolo.py --data datasets/data.yaml --epochs 50 --model yolo11n.pt
    python train_yolo.py --data datasets/data.yaml --epochs 50 --model yolo11n.pt --device cpu
"""

import argparse
import shutil
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO 학습 (best.pt 생성)")
    parser.add_argument("--data", default="datasets/data.yaml", help="YOLO 데이터셋 설정 파일")
    parser.add_argument("--model", default="yolo11n.pt", help="기초 모델 (예: yolo11n.pt, yolov8n.pt)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="cuda / cpu (미지정 시 자동)")
    parser.add_argument("--name", default="train", help="runs/detect/<name> 하위 폴더 이름")
    parser.add_argument("--copy-best-to", default="best.pt",
                        help="학습 완료 후 best.pt를 복사할 경로 (기본: best.pt, 빈 문자열이면 복사 안 함)")
    return parser.parse_args()


def main():
    args = parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/detect",
        name=args.name,
        exist_ok=True,
    )

    best = Path("runs") / "detect" / args.name / "weights" / "best.pt"
    if args.copy_best_to and best.is_file():
        shutil.copy2(best, args.copy_best_to)
        print(f"best.pt를 {args.copy_best_to} 로 복사했습니다: {best}")
    else:
        print(f"best.pt 위치: {best} (존재: {best.is_file()})")


if __name__ == "__main__":
    main()
