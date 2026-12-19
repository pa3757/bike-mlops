"""설정 파일(params.yaml) 읽기"""
import yaml  # PyYAML : YAML 형식 파일을 파이썬 딕셔너리로 바꿔 주는 라이브러리


def load_config(path="params.yaml"):
    """params.yaml을 읽어 딕셔너리로 돌려준다 → cfg["model"]["type"] 처럼 꺼내 쓴다"""
    with open(path, encoding="utf-8") as f:  # 한글 주석이 있어도 깨지지 않게 utf-8로 연다
        # safe_load : 숫자·문자·목록·딕셔너리만 만든다 (파일 속 임의 파이썬 객체를 만들지 않는 안전한 읽기)
        return yaml.safe_load(f)
