"""회귀 평가 지표"""
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_metrics(y_true, y_pred):
    """정답과 예측을 받아 지표 3개를 딕셔너리로 돌려준다

    - rmse : 오차 제곱 평균의 제곱근, 크게 틀린 시간에 큰 벌점 (작을수록 좋음, 단위 = 대)
    - mae  : 오차 절댓값의 평균, "평균 몇 대 틀리나" (작을수록 좋음)
    - r2   : 평균만 예측할 때보다 얼마나 잘 설명하나 (1에 가까울수록 좋음, 0 = 평균 예측 수준)
    """
    # float(...) : numpy 숫자를 일반 파이썬 숫자로 → json 파일·MLflow에 그대로 저장할 수 있다
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }
