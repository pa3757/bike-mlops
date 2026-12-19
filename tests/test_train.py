# 학습 테스트 : 가짜 데이터(conftest.py의 cfg)로 실제 학습 함수 run을 돌려 본다
from src.train import run


def test_same_seed_same_score(cfg, tmp_path):
    """같은 설정·같은 시드로 두 번 학습하면 점수가 완전히 같은가 (재현성)"""
    # 결과 파일은 임시 폴더에 저장 → 실제 models/, metrics.json을 덮어쓰지 않는다
    _, r1 = run(cfg, use_mlflow=False, model_out=tmp_path / "m1.joblib", metrics_out=tmp_path / "a.json")
    _, r2 = run(cfg, use_mlflow=False, model_out=tmp_path / "m2.joblib", metrics_out=tmp_path / "b.json")
    assert r1["rmse"] == r2["rmse"]


def test_better_than_baseline(cfg, tmp_path):
    """모델이 평균만 예측하는 기준 모델(Dummy)보다 RMSE가 작은가 (최소 성능)"""
    # 정확한 점수(== 52.3)가 아니라 "더 작다"는 관계로 확인 → 데이터·버전이 조금 달라도 깨지지 않는다
    _, r = run(cfg, use_mlflow=False, model_out=tmp_path / "m.joblib", metrics_out=tmp_path / "m.json")
    assert r["rmse"] < r["baseline_rmse"]
