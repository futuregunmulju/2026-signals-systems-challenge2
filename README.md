# 신호 및 시스템 2차 챌린지: 음성 잡음 제거

MP-SENet DNS **45%**, MossFormerGAN SE 16K **15%**, TF-Locoformer **40%**의 출력 파형을 결합합니다. 세 모델은 공식 사전학습 체크포인트를 그대로 사용하며, 이 조합에 들어간 가중치를 추가 학습하지 않았습니다.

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

입력은 16 kHz, 모노, 48,000샘플(3초) WAV입니다. 출력은 같은 파일명, 샘플레이트, 채널 수, 길이, WAV subtype을 유지합니다. 출력 폴더는 비어 있어야 합니다. 기본 장치는 자동 선택되며 CUDA가 없으면 CPU를 사용합니다. 동봉된 MP-SENet/MossFormerGAN 가중치 3개 조각과 TF-Locoformer 가중치 4개 조각을 자동 복원하고 SHA-256을 검증합니다. 패키지 설치 후 모델 다운로드나 별도 로그인은 필요하지 않습니다.

## 모델 구조 및 선택 이유

세 모델 모두 음성을 3초 전체로 추론합니다. MossFormerGAN 출력을 MP-SENet에 정렬해 75:25로 섞은 뒤, 이 결과에 TF-Locoformer 출력을 정렬하고 60:40으로 결합합니다. 정렬은 모델 출력 사이의 최대 ±160샘플 시간차와 이득만 사용하며 정답 음성은 참조하지 않습니다.

| DNS : MossFormerGAN : TF-Locoformer | 수업 Valid 164쌍 | 외부 Valid 114쌍 | 별도 잡음 검증 31쌍 |
|---|---:|---:|---:|
| 75 : 25 : 0 (기존) | 3.256 | 3.097 | 3.524 |
| 60 : 20 : 20 | 3.348 | 3.172 | 3.578 |
| 52.5 : 17.5 : 30 | 3.373 | 3.192 | 3.593 |
| **45 : 15 : 40** | **3.388** | **3.204** | **3.598** |
| 37.5 : 12.5 : 50 | 3.395 | 3.207 | 3.594 |
| 50 : 30 : 20 | 3.351 | 3.176 | 3.573 |
| 60 : 10 : 30 | 3.369 | 3.187 | 3.593 |

표는 동일한 Tesla T4 실행의 평균 PESQ-WB입니다. 50% 조합은 수업 및 외부 검증 평균이 조금 높았지만, 40% 조합의 별도 잡음 검증 점수가 더 높았습니다. 기존 조합 대비 PESQ-WB가 0.1점 넘게 하락한 음성도 40% 조합은 309쌍 중 5쌍, 50% 조합은 14쌍으로 일반화 관점에서 40%를 선택했습니다. 위 수치는 조교님 비공개 테스트 점수가 아닙니다.

## 수업 Valid 전체 제출 코드 재현

동봉 ZIP을 새로 풀어 외부 연결을 차단한 상태로 Tesla T4에서 수업 Valid 164쌍을 모두 실행했습니다. 파일명과 WAV 규격은 164쌍 모두 일치했습니다.

| 수업 Valid 164쌍 평균 | 잡음 입력 | 45 : 15 : 40 출력 |
|---|---:|---:|
| PESQ-WB | 1.395 | 3.388 |
| SNR (dB) | 9.63 | 19.59 |

![수업 Valid 164쌍의 익명 집계 스펙트로그램](docs/course_validation_aggregate.png)

전후 그림은 동일 척도에서 164개 스펙트로그램의 클립별 정규화 에너지를 평균한 것입니다. 개별 음성을 보여주지 않습니다.

## Train과 Valid 구분

- 수업 제공 데이터는 Train 1,296쌍과 Valid 164쌍입니다. 추가학습을 비교한 초기 실험에서는 수업 Train 1,296쌍과 수업 클린 음성에 외부 잡음을 합성한 5,184쌍을 학습에 사용했습니다. 해당 학습 가중치는 이 조합에 포함하지 않았습니다.
- 외부 Valid 114쌍은 수업 Valid 클린 음성에 별도 잡음을 합성한 90쌍과 별도의 외부 클린/노이즈드 24쌍입니다. 따라서 90쌍과 수업 Valid는 화자가 일부 겹치며 잡음은 다릅니다. 표의 외부 평균은 114개 클립에 동일 가중치를 적용했습니다.
- 별도 평가 31쌍은 외부 24쌍 등 이전 평가에 사용한 화자와 잡음 ID를 제외해 뽑았습니다. 각 모델의 사전학습 데이터와의 중복 여부는 확인되지 않았습니다.

## 저장소 및 모델 출처

- `inference.py`: 가중치 복원 및 폴더 추론 진입점
- `denoise.py`: 세 모델의 추론, 정렬, 앙상블, WAV 형식 검증
- `weights.py`: MP-SENet 및 MossFormerGAN 소스와 체크포인트 경로 및 해시
- `vendor_mpsenet.zip`: MP-SENet 추론 소스 및 MIT 고지
- `vendor_tfloco/`: TF-Locoformer 추론 소스, 설정, Apache-2.0 고지
- [MP-SENet 공식 소스](https://github.com/yxlu-0102/MP-SENet/tree/89932cfe90d1dacb8e170e4a331d762462c21792)
- [MossFormerGAN SE 16K 공식 가중치](https://huggingface.co/alibabasglab/MossFormerGAN_SE_16K/tree/dcb1b20e1e44d435090072ab9b223c792ea1f624)
- [TF-Locoformer 공식 소스·DNS 체크포인트](https://github.com/merlresearch/tf-locoformer/tree/7a615460d347ff7334a13dbb831d16280da72cdc)

수업 음성, 외부 평가 음성, 출력 WAV 또는 계정 정보는 포함하지 않았습니다.
