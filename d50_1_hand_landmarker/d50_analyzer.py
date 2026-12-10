# d50_analyzer.py
import csv
from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision
from PIL import Image, ImageOps

CSV_PATH = Path(__file__).with_name("events.csv")
MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MAX_PIXELS = 12_000_000
FINGER_PAIRS = [(8, 6), (12, 10), (16, 14), (20, 18)]
SHAPES = {0: "바위", 2: "가위", 4: "보"}


class InvalidPhoto(ValueError):
    """열거나 읽을 수 없는 사진에 대한 입력 오류."""


def load_photo(image_path):
    """JPG/PNG 사진 파일을 MediaPipe용 RGB 이미지로 읽는다.
    입력: 사진 경로 → 반환: mp.Image / 깨졌거나 1200만 픽셀 초과면 InvalidPhoto"""
    try:
        with Image.open(image_path, formats=("JPEG", "PNG")) as photo:
            if photo.width * photo.height > MAX_PIXELS:
                raise InvalidPhoto("사진의 픽셀 수가 1,200만 이하여야 합니다.")
            rgb = ImageOps.exif_transpose(photo).convert("RGB")
    except Image.DecompressionBombError as error:
        raise InvalidPhoto("사진의 픽셀 수가 1,200만 이하여야 합니다.") from error
    except OSError as error:
        raise InvalidPhoto("사진을 읽을 수 없습니다. JPG 또는 PNG 사진을 골라 주세요.") from error
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb))


def count_fingers(hand):
    """펴진 손가락(검지~새끼, 엄지 제외) 개수를 센다.
    입력: 손 마디 21개 → 반환: 0~4 숫자"""
    count = 0
    for tip, joint in FINGER_PAIRS:
        if hand[tip].y < hand[joint].y:
            count += 1
    return count


def analyze(image_path):
    """사진 한 장에서 손을 찾아 가위바위보를 판독한다.
    입력: 사진 경로 → 반환: {'result': 모양, 'detail': 설명} (손 없으면 '판독 불가')"""
    image = load_photo(image_path)
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    with vision.HandLandmarker.create_from_options(options) as detector:
        result = detector.detect(image)

    if not result.hand_landmarks:
        return {"result": "판독 불가", "detail": "사진에서 손을 찾지 못했습니다."}

    count = count_fingers(result.hand_landmarks[0])
    shape = SHAPES.get(count, "모름")
    return {"result": shape, "detail": f"펴진 손가락 {count}개 (엄지 제외)"}


def read_records():
    """events.csv를 읽어 기록 목록으로 바꾼다.
    반환: [{'time', 'camera', 'value'}, ...] (파일 없으면 오류)"""
    rows = []
    with CSV_PATH.open(encoding="utf-8-sig", newline="") as csv_file:
        for fields in csv.reader(csv_file):
            row = {
                "time": fields[0],
                "camera": fields[1],
                "value": fields[2],
            }
            rows.append(row)
    return rows
