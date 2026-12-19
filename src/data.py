"""데이터 적재 · 시간 기준 분할 · 입력/정답 분리"""
import pandas as pd

# casual + registered = cnt 이므로 입력에 넣으면 정답이 새어 들어간다(누수)
LEAK_COLS = ["casual", "registered"]
# instant는 단순한 행 번호 → 예측에 의미가 없으므로 뺀다
ID_COLS = ["instant"]


def load_raw(path):
    """CSV를 읽고 누수·ID 컬럼을 뺀 표를 돌려준다"""
    # parse_dates : dteday를 날짜형으로 읽어야 날짜 계산(빼기, 비교)이 된다
    df = pd.read_csv(path, parse_dates=["dteday"])
    # 리스트 컴프리헨션 : 지울 후보 중 "실제로 있는 컬럼"만 고른다 (없는 컬럼을 지우면 오류가 나므로)
    drop = [c for c in LEAK_COLS + ID_COLS if c in df.columns]
    return df.drop(columns=drop)


def split_by_time(df, valid_days):
    """마지막 valid_days일을 검증 구간으로, 그 이전을 학습 구간으로 나눈다 (무작위 분할 금지)"""
    # 기준 날짜 = 데이터의 마지막 날 - valid_days일 (Timedelta : 날짜 간격)
    # → 데이터가 늘어나도(v1 → v2 → v3) 항상 "가장 최근 61일"이 검증 구간이 된다
    cut = df["dteday"].max() - pd.Timedelta(days=valid_days)
    # reset_index(drop=True) : 잘라 낸 표의 행 번호를 0부터 다시 매긴다
    train = df[df["dteday"] <= cut].reset_index(drop=True)
    valid = df[df["dteday"] > cut].reset_index(drop=True)
    return train, valid


def xy(df, cfg):
    """표를 입력 X(설정에 적힌 컬럼만, 그 순서대로)와 정답 y로 나눈다"""
    # 두 목록을 + 로 이어 붙인다 → 학습·예측·API 어디서나 같은 컬럼·같은 순서가 보장된다
    cols = cfg["features"]["categorical"] + cfg["features"]["numeric"]
    return df[cols], df[cfg["target"]]
