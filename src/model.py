"""설정값(model.type)으로 모델 파이프라인을 만든다"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_model(cfg, model_type=None, params=None):
    """전처리 + 회귀 모델을 묶은 Pipeline을 만든다

    model_type, params를 따로 주면 설정 파일 값 대신 그 값을 쓴다
    (예 : 기준점용 dummy 모델, Optuna가 시험하는 하이퍼파라미터)
    """
    # A or B : A가 None(비어 있음)이면 B를 쓴다
    kind = model_type or cfg["model"]["type"]
    # params를 직접 줬으면 그것을, 아니면 설정의 model.params (없거나 비었으면 빈 딕셔너리)
    params = params if params is not None else (cfg["model"].get("params") or {})
    seed = cfg["seed"]

    # 설정 글자(kind)에 따라 모델을 고른다 → 코드를 고치지 않고 params.yaml만 바꿔 모델 교체
    # **params : 딕셔너리를 "이름=값" 인자로 풀어서 넘긴다 (예 : {"max_depth": 5} → max_depth=5)
    if kind == "dummy":
        reg = DummyRegressor(strategy="mean")  # 학습 구간 평균만 예측하는 기준 모델
    elif kind == "linear":
        reg = LinearRegression(**params)
    elif kind == "rf":
        # random_state=seed : 무작위성 고정, n_jobs=-1 : CPU 코어를 모두 사용해 빠르게
        reg = RandomForestRegressor(random_state=seed, n_jobs=-1, **params)
    elif kind == "hgb":
        reg = HistGradientBoostingRegressor(random_state=seed, **params)
    else:
        # 오타 등 모르는 값이면 조용히 넘어가지 말고 바로 오류를 낸다 (잘못된 실험을 막기 위해)
        raise ValueError(f"알 수 없는 model.type: {kind}")

    # 컬럼 종류별 전처리 : 범주형 → 원-핫(학습 때 못 본 값은 무시), 수치형 → 표준화
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         cfg["features"]["categorical"]),
        ("num", StandardScaler(), cfg["features"]["numeric"]),
    ])
    # 전처리와 모델을 한 덩어리로 → 저장·불러오기·예측을 한 번에 (전처리 기준도 모델 파일에 함께 저장됨)
    return Pipeline([("pre", pre), ("reg", reg)])
