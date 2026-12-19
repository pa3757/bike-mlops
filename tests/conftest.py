# conftest.py : 이 폴더의 모든 테스트 파일이 import 없이 같이 쓰는 준비물(fixture)을 두는 파일
import pytest

from src.config import load_config
from tests.fake_data import make_fake_hour


# @pytest.fixture : 테스트 함수가 인자 이름으로 cfg 를 적으면 pytest가 이 함수를 실행해 결과를 넣어 준다
@pytest.fixture
def cfg(tmp_path):
    """params.yaml을 읽되 데이터 경로만 임시 폴더의 가짜 데이터로 바꾼다"""
    c = load_config("params.yaml")               # 실제 설정을 그대로 쓴다 (컬럼·모델·시드 등)
    path = tmp_path / "hour.csv"                 # tmp_path : pytest가 테스트마다 새로 만들어 주는 임시 폴더
    make_fake_hour().to_csv(path, index=False)   # 가짜 데이터를 임시 폴더에 저장
    c["data"]["raw_path"] = str(path)            # 데이터 경로만 가짜 파일로 바꿔치기 → 실제 data/를 건드리지 않음
    return c
