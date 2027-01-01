"""AI Hub 이상행동 데이터(mp4 + labels_id XML)를 YOLO 형식 데이터셋으로 변환합니다.

원본 학습 노트북이 사용한 XML의 `theft_start`/`theft_end` 박스는 절도 이벤트
구간(사람 박스)을 나타냅니다. 이 스크립트는 이벤트 구간 프레임에서 박스를
추출해 `datasets/images/{train,val}` + `datasets/labels/{train,val}` (YOLO txt)를
만듭니다. detect.py의 '손 2개 근접' 판정은 이 박스로 학습한 모델로는 대체할 수
없으며, 손(hand) 라벨 데이터가 필요하면 --class-name을 조정해 손 데이터셋으로
대체하세요.

입력 구조 (기존 노트북과 동일):
    <data_root>/image_id/*.mp4
    <data_root>/labels_id/*.xml   (track label=theft_start/theft_end, box frame/xmin/ymin/xmax/ymax)

사용 예:
    python prepare_dataset.py --data-root ./data --out datasets --val-ratio 0.2
"""

import argparse
import math
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="mp4 + XML -> YOLO 데이터셋 변환")
    parser.add_argument("--data-root", required=True, help="image_id/ 와 labels_id/ 를 담은 디렉터리")
    parser.add_argument("--out", default="datasets", help="출력 디렉터리")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-name", default="person", help="data.yaml의 클래스 이름")
    parser.add_argument("--max-frames-per-video", type=int, default=0,
                        help="영상당 최대 추출 프레임 수 (0이면 무제한)")
    return parser.parse_args()


def read_event_boxes(xml_path):
    """XML에서 theft 구간 프레임별 박스를 반환합니다. 없으면 빈 dict."""
    boxes = {}
    try:
        root = ET.parse(xml_path).getroot()
    except Exception:
        return boxes
    for track in root.iter("track"):
        if track.attrib.get("label") not in ("theft_start", "theft_end"):
            continue
        for box in track.iter("box"):
            try:
                boxes[int(box.attrib["frame"])] = (
                    int(box.attrib["xmin"]), int(box.attrib["ymin"]),
                    int(box.attrib["xmax"]), int(box.attrib["ymax"]),
                )
            except (KeyError, ValueError):
                continue
    return boxes


def to_yolo(box, width, height):
    xmin, ymin, xmax, ymax = box
    return (
        (xmin + xmax) / 2 / width,
        (ymin + ymax) / 2 / height,
        (xmax - xmin) / width,
        (ymax - ymin) / height,
    )


def convert_video(video_path, xml_path, out_images, out_labels, max_frames):
    import cv2

    boxes = read_event_boxes(xml_path)
    if not boxes:
        return 0
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0
    saved = 0
    try:
        idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            idx += 1
            if idx not in boxes:
                continue
            height, width = frame.shape[:2]
            cx, cy, w, h = to_yolo(boxes[idx], width, height)
            stem = f"{video_path.stem}_f{idx:06d}"
            cv2.imwrite(str(out_images / f"{stem}.jpg"), frame)
            (out_labels / f"{stem}.txt").write_text(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
            saved += 1
            if max_frames and saved >= max_frames:
                break
    finally:
        cap.release()
    return saved


def main():
    args = parse_args()
    import cv2  # noqa: F401  (import 위치로 변환 전 의존성 확인)

    data_root = Path(args.data_root)
    videos = sorted((data_root / "image_id").glob("*.mp4"))
    if not videos:
        raise SystemExit(f"영상 파일이 없습니다: {data_root / 'image_id'}")

    rng = random.Random(args.seed)
    rng.shuffle(videos)
    n_val = max(1, round(len(videos) * args.val_ratio)) if len(videos) > 1 else 0
    splits = {"val": videos[:n_val], "train": videos[n_val:]}

    for split, vids in splits.items():
        img_dir = Path(args.out) / "images" / split
        lbl_dir = Path(args.out) / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        total = 0
        for video in vids:
            xml_path = data_root / "labels_id" / (video.stem + ".xml")
            n = convert_video(video, xml_path, img_dir, lbl_dir, args.max_frames_per_video)
            total += n
            print(f"[{split}] {video.name}: {n} frames")
        print(f"[{split}] 총 {total} frames")

    yaml_path = Path(args.out) / "data.yaml"
    yaml_path.write_text(
        f"path: {Path(args.out).resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        f"  0: {args.class_name}\n"
    )
    print(f"데이터셋 준비 완료: {args.out} (설정: {yaml_path})")


if __name__ == "__main__":
    main()
