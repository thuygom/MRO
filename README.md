# MRO · 멀티모달 감정 분석 실험

![텍스트 띠, 음성 파형, 영상 프레임이 어텐션 격자를 지나 하나의 직물처럼 짜인 표현으로 합쳐지는 개념도](docs/figures/multimodal-fusion.webp)

한 발화에서 말의 내용, 목소리, 영상의 움직임을 함께 읽으면 무엇을 분류할 수 있을까요? MRO는 CMU-MOSEI와 MELD의 텍스트·음성·영상 특징을 결합해 감정을 분류하는 연구 코드와 소셜 미디어 분석 모듈을 모은 저장소입니다.

## 모델 따라 읽기

CMU-MOSEI 모델의 `forward`에서 텍스트가 음성과 영상에 각각 어텐션을 적용하는 부분부터 읽어 보세요. 음성과 영상도 나머지 두 입력을 각각 참조합니다. 모델은 여섯 방향의 출력을 시간축으로 평균 낸 뒤 이어 붙여 일곱 클래스의 점수를 냅니다. [교차 어텐션 모델](cmu_xmt/xmt_cmu/cmu_cmt.py)

- **CMU-MOSEI 실험**은 샘플의 `text`, `audio`, `visual` 특징을 읽고, 학습 후 테스트에서 7개 클래스 정확도와 이진 정확도를 계산합니다. [데이터 로더](cmu_xmt/xmt_cmu/cmu_dataset.py) · [학습·평가 코드](cmu_xmt/xmt_cmu/cmu_cmt_main.py)
- **MELD 실험**은 발화별 텍스트와 음성·영상 특징을 읽습니다. 기본 모델과 여러 블록을 쌓은 변형의 구현을 살펴볼 수 있습니다. [MELD 모델](cmu_xmt/xmt_meld/) · [스택형 모델](cmu_xmt/StackCMT/)
- **미디어 처리 모듈**에는 화자 분리, 댓글 감정 분석, 영상의 얼굴 특징 추출 예제가 있습니다. [화자 분리](process/diarization/) · [댓글 분석](process/comment_sentiment/) · [영상·음성·텍스트 분석](process/multimodal/)

## CMU-MOSEI 실험 실행

PyTorch, NumPy, tqdm이 설치된 Python 환경과 전처리된 데이터가 필요합니다. 위 데이터 로더의 형식에 맞춰 `cmu_mosei_train_fixed.pkl`, `cmu_mosei_dev_fixed.pkl`, `cmu_mosei_test_fixed.pkl`을 한 디렉터리에 준비하세요. 아래 경로를 그 디렉터리로 바꿔 저장소 루트에서 실행합니다.

```sh
cd cmu_xmt/xmt_cmu
python cmu_cmt_main.py --data_dir /path/to/cmu_mosei_features
```

학습 중에는 현재 디렉터리의 `log/train/`과 `log/dev/`에 에포크별 어텐션 로그를 기록합니다. 검증 정확도가 개선될 때 `best_model_cmu.pth`를 저장하고, 마지막에 이 가중치로 테스트 셋을 평가합니다.
