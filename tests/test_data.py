# 데이터 처리 테스트 : pytest가 test_ 로 시작하는 함수를 찾아 실행하고, assert가 거짓이면 실패로 표시
from src.data import load_raw, split_by_time, xy


def test_leak_columns_removed(cfg):
    """누수 컬럼(casual, registered)이 읽는 단계에서 빠지는가"""
    df = load_raw(cfg["data"]["raw_path"])
    assert "casual" not in df.columns and "registered" not in df.columns


def test_split_is_time_ordered(cfg):
    """학습 구간이 검증 구간보다 항상 앞이고, 나누면서 빠지거나 겹친 행이 없는가"""
    df = load_raw(cfg["data"]["raw_path"])                       # 준비
    train, valid = split_by_time(df, cfg["data"]["valid_days"])  # 실행
    assert train["dteday"].max() < valid["dteday"].min()         # 확인 1 : 학습의 마지막 날 < 검증의 첫날
    assert len(train) + len(valid) == len(df)                    # 확인 2 : 행 수 합이 원래와 같다


def test_xy_columns(cfg):
    """입력 X가 설정에 적힌 컬럼을 그 순서 그대로 갖고, 정답 y가 cnt인가"""
    df = load_raw(cfg["data"]["raw_path"])
    X, y = xy(df, cfg)
    assert list(X.columns) == cfg["features"]["categorical"] + cfg["features"]["numeric"]
    assert y.name == "cnt"
