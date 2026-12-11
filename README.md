# 신호 및 시스템 2차 챌린지: 음성 잡음 제거

다섯 개 모델 출력 파형의 가중 평균(앙상블)입니다. 가중치 합은 13칸이며 칸 수로 표시합니다.

| 모델 | 칸 | 비율 | 비고 |
|---|---:|---:|---|
| TF-Locoformer (DNS 사전학습) | 8 | 61.5% | 공식 체크포인트 그대로 |
| MP-SENet 추가학습 B2_final | 2 | 15.4% | DNS 체크포인트를 직접 만든 데이터로 추가학습 |
| MP-SENet 추가학습 B2_best | 1 | 7.7% | 위 학습의 검증 최고 시점 |
| MP-SENet DNS 원본 | 1 | 7.7% | 공식 체크포인트 그대로 |
| MossFormerGAN SE 16K | 1 | 7.7% | 공식 체크포인트 그대로 |

## 실행 방법

1. 제출 레포의 `main`에서 **Code → Download ZIP**을 선택하고 압축을 풉니다.
2. Python **3.11 또는 3.12** 가상환경에 의존성을 설치합니다.
3. 채점용 WAV를 `input/`에 넣고 실행합니다.

```sh
python -m pip install -r requirements.txt
python inference.py
```

다른 폴더를 쓰거나 GPU를 명시하려면:

```sh
python inference.py --input_dir ./input --output_dir ./output --device cuda
```

입력은 16 kHz, 모노, 48,000샘플(3초) WAV입니다. 출력은 같은 파일명, 샘플레이트, 채널 수, 길이, WAV subtype을 유지합니다. 출력 폴더는 비어 있어야 합니다. 기본 장치는 자동 선택되며 CUDA가 없으면 CPU를 사용합니다. 동봉된 MP-SENet/MossFormerGAN 가중치 3개 조각, TF-Locoformer 가중치 4개 조각, 추가학습 가중치(`finetuned/`)를 자동 복원하고 SHA-256을 검증합니다. 패키지 설치 후 모델 다운로드나 별도 로그인은 필요하지 않습니다.

## 모델 구조 및 선택 이유

모든 모델은 3초 전체를 한 번에 추론하고, 각 출력 파형을 위 비율로 평균합니다(정답 음성은 사용하지 않습니다). 세 가지 판단을 근거로 했습니다.

- 단일 모델 중 TF-Locoformer가 가장 높았고, 서로 다른 구조의 모델을 섞으면 단일 모델보다 올랐습니다.
- MP-SENet 추가학습은 DNS 잡음·에어로 잡음·수업 데이터 등을 섞어 학습하되, 과적합을 줄이려 원본 가중치 쪽으로 되돌리는 보간(WiSE-FT, α=0.5)을 썼습니다.
- 비율은 자체 평가셋 564쌍(미공개 잡음 합성 400쌍 + 수업 Valid 164쌍)에서 그리디 전진 선택으로 정했습니다.

| 평가 (평균 PESQ-WB) | 미공개 잡음 합성 400쌍 | 수업 Valid 164쌍 | 두 그룹 평균 |
|---|---:|---:|---:|
| MP-SENet DNS 원본 | 2.936 | 3.177 | 3.057 |
| MossFormerGAN 원본 | 2.849 | 3.137 | 2.993 |
| TF-Locoformer 원본 | 3.038 | 3.299 | 3.168 |
| MP-SENet 추가학습 (B2_best) | 2.971 | 3.286 | 3.128 |
| **최종 앙상블** | **3.091** | **3.420** | **3.255** |

주의: 앙상블 비율을 고른 평가셋과 위 점수를 낸 평가셋이 같아 점수가 낙관적일 수 있으며, 조교님 비공개 테스트 점수가 아닙니다. 사전학습 모델과 평가 음성의 중복 여부는 확인하지 않았습니다.

## Train과 Valid 구분

- 추가학습(MP-SENet)에는 수업 Train 데이터, 수업 화자 음성에 외부·합성 잡음을 섞은 데이터, DNS·에어로 등 공개 잡음 데이터를 썼습니다. 수업 Valid 164쌍은 학습에 쓰지 않고 평가에만 썼습니다.
- "미공개 잡음 합성 400쌍"은 학습에 쓰지 않은 잡음 종류로 만든 합성 평가 데이터입니다.
- TF-Locoformer, MossFormerGAN, MP-SENet DNS 원본은 추가학습하지 않았습니다.

## 저장소 및 모델 출처

- `inference.py`: 가중치 복원 및 폴더 추론 진입점
- `denoise.py`: 세 모델의 추론, 정렬, 앙상블, WAV 형식 검증
- `weights.py`: MP-SENet 및 MossFormerGAN 소스와 체크포인트 경로 및 해시
- `finetuned/`: MP-SENet 추가학습 가중치(생성기만, 각 9 MB, 3조각씩 분할)
- `vendor_mpsenet.zip`: MP-SENet 추론 소스 및 MIT 고지
- `vendor_tfloco/`: TF-Locoformer 추론 소스, 설정, Apache-2.0 고지
- [MP-SENet 공식 소스](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792)
- [MossFormerGAN SE 16K 공식 가중치](https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K/tree/dcb1b20e1e44d435090072ab9b223c792ea1f624)
- [TF-Locoformer 공식 소스·DNS 체크포인트](https://github.com/merlresearch/tf-locoformer/tree/7a615460d347ff7334a13dbb831d16280da72cdc)

수업 음성, 외부 평가 음성, 출력 WAV 또는 계정 정보는 포함하지 않았습니다.
