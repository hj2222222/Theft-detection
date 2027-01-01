"""절도 탐지 추론 스크립트.

YOLO 모델이 손(hand) 2개를 동시에 탐지하고, 두 손 중심 사이 거리가
임계값 이내이면 'caution!'을 표시한다.

사용 예:
    python detect.py --model best.pt --source test2.mp4
    python detect.py --model best.pt --source 0 --output result.mp4 --no-show
"""

import argparse
import math


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO 기반 절도(손 2개 근접) 탐지")
    parser.add_argument("--model", default="./best.pt", help="YOLO 가중치 경로 (기본: ./best.pt)")
    parser.add_argument("--source", default="./test2.mp4", help="입력 영상 경로 또는 카메라 인덱스 (예: 0)")
    parser.add_argument("--conf", type=float, default=0.35, help="탐지 신뢰도 임계값 (기본: 0.35)")
    parser.add_argument("--distance-threshold", type=float, default=150.0,
                        help="두 손 중심 거리 임계값, 픽셀 단위 (기본: 150)")
    parser.add_argument("--output", default=None, help="주석 처리된 영상 저장 경로 (지정 시 저장)")
    parser.add_argument("--show", action=argparse.BooleanOptionalAction, default=True,
                        help="프레임을 화면에 표시 (기본: 표시, --no-show로 끄기)")
    return parser.parse_args()


def main():
    args = parse_args()

    import cv2
    import torch
    from ultralytics import YOLO

    if torch.cuda.is_available():
        device = torch.device("cuda")
        print("GPU를 사용", torch.cuda.get_device_name(0))
    else:
        device = torch.device("cpu")
        print("GPU를 사용할 수 없습니다, CPU를 사용합니다.")

    model = YOLO(args.model)

    source = int(args.source) if str(args.source).isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"입력 영상을 열 수 없습니다: {args.source}")

    writer = None
    if args.output:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        writer = cv2.VideoWriter(
            args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )

    thief = False
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            result = model.predict(frame, save=False, conf=args.conf, device=device)
            boxes = result[0].boxes
            print(len(boxes))
            if len(boxes) == 2:
                print("손 2개 인식!")
                box_coordinates = boxes.xyxy.cpu().numpy()
                xmin1, ymin1, xmax1, ymax1 = box_coordinates[0]
                xmin2, ymin2, xmax2, ymax2 = box_coordinates[1]
                centerx1 = (xmin1 + xmax1) / 2
                centery1 = (ymin1 + ymax1) / 2
                centerx2 = (xmin2 + xmax2) / 2
                centery2 = (ymin2 + ymax2) / 2
                distance = math.sqrt((centerx2 - centerx1) ** 2 + (centery2 - centery1) ** 2)
                print(distance)
                if distance <= args.distance_threshold:
                    thief = True
                    print(thief)

            if thief:
                height, width = frame.shape[:2]
                text = "caution!"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 1
                font_color = (0, 0, 255)  # 빨강색
                font_thickness = 2
                (text_width, text_height), baseline = cv2.getTextSize(
                    text, font, font_scale, font_thickness
                )
                x = (width - text_width) // 2
                y = (height + text_height) // 2
                cv2.putText(frame, text, (x, y), font, font_scale, font_color, font_thickness)

            if writer is not None:
                writer.write(frame)
            if args.show:
                cv2.imshow("frame", frame)
                if cv2.waitKey(3) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(thief)


if __name__ == "__main__":
    main()
