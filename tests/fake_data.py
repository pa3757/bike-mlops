"""테스트용 가짜 데이터 : hour.csv와 같은 컬럼 구조 (실제 데이터 없이 테스트·CI를 돌리기 위함)"""
import numpy as np
import pandas as pd


def make_fake_hour(start="2011-01-01", days=120, seed=0):
    """start부터 days일 동안 1시간 간격의 가짜 대여 기록을 만든다 (seed가 같으면 항상 같은 데이터)"""
    rng = np.random.default_rng(seed)                       # 시드를 고정한 난수 생성기
    ts = pd.date_range(start, periods=days * 24, freq="h")  # 1시간 간격 시각 목록 (days × 24개)
    hr = ts.hour.to_numpy()                                 # 각 시각의 "시" (0~23)
    weekday = ((ts.day_of_week + 1) % 7).to_numpy()          # 0=일요일
    workingday = ((weekday >= 1) & (weekday <= 5)).astype(int)
    # 기온 : 계절에 따라 오르내리는 사인 곡선 + 작은 잡음, np.clip으로 0~1 범위 안에 가둔다
    temp = np.clip(0.5 + 0.3 * np.sin((ts.day_of_year.to_numpy() - 100) / 58) + rng.normal(0, 0.05, len(ts)), 0, 1)
    # 진짜 데이터처럼 출퇴근 시간(8, 17, 18시)에 대여가 많고, 기온이 높을수록 많게 만든다
    # → 모델이 배울 "패턴"이 있어야 test_better_than_baseline(평균 예측보다 나은가)이 의미가 있다
    peak = np.where(np.isin(hr, [8, 17, 18]), 300, 60)
    cnt = np.maximum(0, peak * (0.5 + temp) + rng.normal(0, 20, len(ts))).astype(int)
    casual = (cnt * 0.2).astype(int)                        # 누수 컬럼도 진짜처럼 casual + registered = cnt
    # hour.csv와 똑같은 컬럼 이름·순서로 표를 만든다
    return pd.DataFrame({
        "instant": np.arange(1, len(ts) + 1),
        "dteday": ts.strftime("%Y-%m-%d"),
        "season": ((ts.month.to_numpy() % 12) // 3) + 1,
        "yr": ts.year.to_numpy() - 2011,
        "mnth": ts.month.to_numpy(),
        "hr": hr,
        "holiday": 0,
        "weekday": weekday,
        "workingday": workingday,
        "weathersit": rng.integers(1, 4, len(ts)),
        "temp": temp.round(2),
        "atemp": np.clip(temp * 0.9, 0, 1).round(4),
        "hum": rng.uniform(0.3, 0.9, len(ts)).round(2),
        "windspeed": rng.uniform(0, 0.5, len(ts)).round(4),
        "casual": casual,
        "registered": cnt - casual,
        "cnt": cnt,
    })
