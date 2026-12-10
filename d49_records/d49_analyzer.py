# d49_analyzer.py (D50에서 analyze 함수 안을 내 모델로 바꿉니다)
import csv
from pathlib import Path

CSV_PATH = Path(__file__).with_name("events.csv")

def analyze():
    """판독 결과를 돌려준다. 지금은 연습용 고정값이다.
    반환: {'result': '가위', 'detail': ...} → 나중에 모델 결과로 교체"""
    return{"result": "가위", "detail": "펴진 손가락 2개 (연습용 정해 둔 값)"}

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

# events.csv 가 없으면 빈 파일로 만들어 둔다 ( 있으면 그대로 둔다 )
if not CSV_PATH.exists():
    CSV_PATH.write_text("", encoding="utf-8")