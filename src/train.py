"""학습 스크립트 : python -m src.train [--no-mlflow]"""
import argparse
import json
import os
from pathlib import Path

import joblib  # 학습한 모델(파이썬 객체)을 파일로 저장·불러오기

# 앞에서 만든 부품 모듈들을 불러온다 (python -m 으로 실행하므로 src. 로 시작하는 경로가 동작)
from src.config import load_config
from src.data import load_raw, split_by_time, xy
from src.evaluate import regression_metrics
from src.model import build_model


def flatten(d, prefix=""):
    """중첩 딕셔너리를 한 단계로 펼친다 : {"model": {"type": "hgb"}} → {"model.type": "hgb"}
    (MLflow 파라미터는 "이름 = 값" 한 줄씩이라 묶음을 그대로 넣을 수 없다)"""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))  # 안쪽 딕셔너리는 같은 함수로 다시 펼친다 (재귀)
        else:
            # 목록은 "a,b,c" 글자로 바꿔 저장
            out[key] = v if not isinstance(v, list) else ",".join(map(str, v))
    return out


def run(cfg, use_mlflow=True, model_out="models/model.joblib", metrics_out="metrics.json"):
    """설정(cfg) 하나로 데이터 읽기 → 분할 → 학습 → 평가 → 저장까지 실행하고 (모델, 결과)를 돌려준다"""
    # 1. 데이터 읽기와 시간 분할
    df = load_raw(cfg["data"]["raw_path"])
    train, valid = split_by_time(df, cfg["data"]["valid_days"])
    X_tr, y_tr = xy(train, cfg)
    X_va, y_va = xy(valid, cfg)

    # 2. 학습(fit)하고 검증 구간으로 평가
    model = build_model(cfg).fit(X_tr, y_tr)
    metrics = regression_metrics(y_va, model.predict(X_va))

    # 기준점 : 평균값만 예측하는 모델의 RMSE (품질 게이트에서 사용)
    baseline = build_model(cfg, model_type="dummy", params={}).fit(X_tr, y_tr)
    metrics["baseline_rmse"] = regression_metrics(y_va, baseline.predict(X_va))["rmse"]

    # 3. 어떤 데이터로 학습했는지 함께 남긴다 (나중에 "이 모델은 언제까지의 데이터로?"에 답하기 위해)
    info = {
        "data_start": str(df["dteday"].min().date()),
        "data_end": str(df["dteday"].max().date()),
        "train_rows": len(train),
        "valid_rows": len(valid),
    }

    # 4. 모델 파일 저장 (models/ 폴더가 없으면 만든다)
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_out)

    # 5. (3일차) MLflow 기록 : 기록 위치(MLFLOW_TRACKING_URI)가 있을 때만 켜진다
    run_id = None
    if use_mlflow:
        import mlflow  # 필요할 때만 불러온다 → mlflow 없이도 2일차 학습이 돌아간다

        mlflow.set_experiment(cfg["mlflow"]["experiment"])  # 실험 이름(폴더 같은 묶음)
        with mlflow.start_run(run_name=cfg["model"]["type"]) as r:  # 실행(run) 하나 = 학습 1회 기록
            mlflow.log_params(flatten({"model": cfg["model"], "data": cfg["data"], "seed": cfg["seed"]}))  # 설정
            mlflow.log_metrics(metrics)  # 점수
            mlflow.set_tags(info)        # 데이터 기간 등 메모
            # MLflow 3 기본 저장 형식(skops)은 HistGradientBoosting 내부 타입을 '신뢰 목록'에 따로
            # 넣어야 읽을 수 있어, 수업에서는 cloudpickle로 저장한다 (자기 레지스트리 모델만 로드할 것)
            mlflow.sklearn.log_model(model, name="model", input_example=X_va.head(3),
                                     serialization_format="cloudpickle")
            run_id = r.info.run_id  # 이 기록의 고유 번호 (4일차 레지스트리 등록에 사용)

    # 6. 결과를 metrics.json으로 저장 (** : 두 딕셔너리를 하나로 합치기)
    result = {**metrics, **info, "run_id": run_id}
    with open(metrics_out, "w", encoding="utf-8") as f:
        # ensure_ascii=False : 한글을 그대로, indent=2 : 사람이 읽기 좋게 줄바꿈
        json.dump(result, f, ensure_ascii=False, indent=2)
    return model, result


def main():
    # 명령줄 옵션 : --config 설정 파일 경로, --no-mlflow 를 붙이면 MLflow 기록을 끈다
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="params.yaml")
    p.add_argument("--no-mlflow", action="store_true")  # store_true : 옵션을 쓰면 True
    a = p.parse_args()
    # MLflow는 "--no-mlflow가 없고" 그리고 "기록 위치 환경 변수가 있을 때"만 켠다
    use_mlflow = not a.no_mlflow and bool(os.getenv("MLFLOW_TRACKING_URI"))
    _, result = run(load_config(a.config), use_mlflow=use_mlflow)  # _ : 돌려받지만 쓰지 않는 값(모델)
    print(json.dumps(result, ensure_ascii=False, indent=2))


# python -m src.train 으로 실행할 때만 main() 실행 (테스트에서 import할 때는 실행되지 않음)
if __name__ == "__main__":
    main()
