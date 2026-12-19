"""새 데이터 도착 흉내 : 원본 전체에서 until 날짜까지만 잘라 data/raw/hour.csv로 저장
python -m src.snapshot --src ../hour_full.csv --until 2011-12-31
"""
import argparse  # 명령줄 옵션(--src 같은 것)을 읽는 표준 라이브러리
from pathlib import Path  # 경로를 다루는 객체 (폴더 만들기 등)

import pandas as pd


def main():
    # 명령줄 옵션 정의 : required=True는 꼭 줘야 하는 값, default는 안 주면 쓰는 값
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)              # 원본 전체 파일 (드라이브의 hour_full.csv)
    p.add_argument("--until", required=True)            # 이 날짜까지만 남긴다 (예 : 2011-12-31)
    p.add_argument("--dst", default="data/raw/hour.csv")  # 저장할 위치
    a = p.parse_args()                                  # 실제 입력된 값 → a.src, a.until, a.dst
    df = pd.read_csv(a.src)
    # 날짜를 "2011-12-31" 형식 글자 그대로 비교해도 순서가 맞다 (연-월-일 순서라서)
    part = df[df["dteday"] <= a.until]
    # 저장할 폴더(data/raw)가 없으면 만든다 (parents=True : 중간 폴더까지)
    Path(a.dst).parent.mkdir(parents=True, exist_ok=True)
    part.to_csv(a.dst, index=False)                     # index=False : 행 번호 열은 저장하지 않음
    # 확인 출력 : 기간과 행 수 ({:,} : 천 단위 쉼표)
    print(f"{a.dst} : {part['dteday'].min()} ~ {part['dteday'].max()}, {len(part):,}행")


# 이 파일을 직접 실행했을 때만 main()을 부른다 (다른 파일에서 import할 때는 실행되지 않음)
if __name__ == "__main__":
    main()
