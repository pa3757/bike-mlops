# bike-mlops
자전거 대여 수요(시간당 대여량) 예측 모델을 MLOps 방식으로 운영하는 실습 레포

## 데이터
- UCI Bike Sharing Dataset (hour.csv), 2011-01-01 ~ 2012-12-31
- 입력 : 계절·월·시간·요일·근무일·날씨·기온·습도·풍속 / 정답 : cnt
- casual, registered는 cnt의 구성요소라 입력에서 제외 (정답 누수)

## 분할
- 2011-01-01 ~ 2011-10-31 학습, 2011-11-01 ~ 2011-12-31 검증 (시간 기준)

## 베이스라인 (검증 구간)
|             |   RMSE |   MAE |
|:------------|-------:|------:|
| dummy(mean) |  117.3 |  96.9 |
| linear      |   73.6 |  51.7 |
| hgb         |   49.4 |  32   |

## 실행 환경
- Google Colab, Python 3.13.18
- pandas 2.2.3, scikit-learn 1.6.1

## 모델 비교 (python -m src.train, params.yaml의 model.type만 변경)
| model   |   rmse |   mae |     r2 |
|:--------|-------:|------:|-------:|
| dummy   | 117.3  | 96.92 | -0.021 |
| linear  |  73.57 | 51.73 |  0.598 |
| hgb     |  49.35 | 32.03 |  0.819 |
