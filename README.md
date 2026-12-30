# 3D Gaussian Splatting 실험 파이프라인

> 여러 각도에서 찍은 사진으로 장면을 복원하고, 학습에 쓰지 않은 시점의 이미지를 만듭니다.

공식 [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting)(3DGS) 코드에 학습 옵션 4개를 추가하고, 데이터 검증부터 학습, 렌더링, 평가까지 이어지는 실험 과정을 만든 팀 프로젝트입니다. 공개 데이터셋의 `truck` 장면을 3분가량 학습해 PSNR 23.10 dB를 얻었습니다.

| 실제 사진 | 렌더링 결과 |
|:---:|:---:|
| <img src="outputs/final_result/gt/00005.png" alt="왼쪽 옆에서 찍은 하늘색 트럭 사진"> | <img src="outputs/final_result/renders/00005.png" alt="같은 시점을 3D Gaussian Splatting으로 렌더링한 트럭"> |

<p align="center">학습에서 제외한 테스트 시점, PSNR 26.04 dB</p>

## 한눈에 보기

| 항목 | 내용 |
|---|---|
| 인원 | 2명 (미디어프로젝트 8조 미니마니모), 팀장 |
| 맡은 일 | CUDA 환경 문제 해결, 학습부터 평가까지의 실험 과정 구축, 결과 분석 |
| 데이터 | Tanks and Temples `truck` 251장(학습 219장, 테스트 32장), `train` 301장(테스트 38장) |
| 기술 | Python, PyTorch, CUDA, Google Colab(NVIDIA A100 / G4) |
| 가져다 쓴 부분 | 공식 3DGS의 학습 코드와 CUDA rasterizer, `.ply` viewer인 Brush |

## 핵심 문제와 해결

### 1. 공식 코드에 학습 옵션 추가하기

- **문제:** 공식 코드는 Gaussian을 늘리는 기준값이 학습 내내 고정이고, opacity와 크기를 억제하는 정규화 옵션이 없습니다.
- **해결:** 기준값을 학습 중에 바꾸는 옵션 2개와 정규화 옵션 2개를 추가했습니다. 공식 코드를 복사해 두지 않고, 정해 둔 commit을 내려받아 필요한 위치만 고칩니다. 고칠 위치를 찾지 못하면 오류를 내고 멈추므로 일부만 적용된 채 학습하지 않습니다.
- **결과:** 파일 2개에 77줄을 추가하고 2줄을 지웠습니다. 학습 로그에서 기준값이 0.0005에서 0.0002로 내려가는 것을 확인했습니다. 원리는 [학습 옵션](#학습-옵션)에 적었습니다.
- **코드:** [`3dgs_minimanimo.py`의 patch 부분](3dgs_minimanimo.py#L121-L217)

### 2. Colab에서 CUDA extension 빌드하기

- **문제:** 3DGS의 rasterizer는 CUDA 코드라 실행 환경에서 직접 빌드해야 합니다. Colab은 연결할 때마다 GPU가 달라질 수 있습니다.
- **해결:** 연결된 GPU의 compute capability를 읽어 빌드 대상을 정하고, 소스 파일 3개에 필요한 header를 추가합니다. 빌드가 끝나면 extension을 import해 확인합니다.
- **결과:** PyTorch 2.10(CUDA 12.8)과 A100 환경에서 extension 3개를 모두 불러왔습니다.
- **코드:** [`3dgs_minimanimo.py`](3dgs_minimanimo.py#L99), [`scripts/prepare_official_repo.py`](scripts/prepare_official_repo.py)

### 3. 반복 횟수 정하기

- **문제:** 반복 횟수를 늘리면 품질이 오르지만 학습 비용도 커집니다.
- **해결:** `truck` 장면에서 15,000회와 30,000회의 PSNR, SSIM, LPIPS를 비교했습니다.
- **결과:** 횟수를 두 배로 늘렸을 때 PSNR은 0.31 dB만 올랐습니다. 품질과 비용의 균형을 고려해 15,000회를 최종 결과로 골랐습니다. 이때 학습 시간은 3분 2초입니다.
- **기록:** [`metrics.log`](outputs/final_result/metrics.log), [`train.log`](outputs/final_result/train.log)

### 4. 잘못된 데이터로 학습을 시작하지 않기

- **문제:** 3DGS는 사진과 함께 COLMAP으로 계산한 카메라 정보와 3D 점이 있어야 학습할 수 있습니다.
- **해결:** 폴더, 카메라, 이미지, 3D 점, 사진 수까지 7가지를 검사하고 하나라도 빠지면 학습 전에 멈춥니다. 실행 조건은 JSON 파일로 관리하고, 설정, 명령, 공식 코드의 commit, 지표를 문서 하나로 남깁니다.
- **코드:** [`dataset.py`](hybrid3dgs/dataset.py), [`runner.py`](hybrid3dgs/runner.py), [`report.py`](hybrid3dgs/report.py), [테스트](tests/)

## 결과

| 장면 | 반복 횟수 | PSNR ↑ | SSIM ↑ | LPIPS ↓ | 기록 |
|---|---:|---:|---:|---:|---|
| **truck (제출 결과)** | **15,000** | **23.10** | **0.8398** | **0.2008** | [`results.json`](outputs/final_result/results.json) |
| truck | 30,000 | 23.41 | 0.8471 | 0.1859 | [`metrics.log`](outputs/final_result/metrics.log) |
| train | 7,000 | 19.31 | 0.7035 | 0.3408 | [노트북 출력](3dgs_minimanimo.ipynb) |

PSNR과 SSIM은 높을수록, LPIPS는 낮을수록 실제 사진에 가깝습니다. 모두 테스트 시점의 평균입니다.

### 복원이 잘 안 된 시점

| 실제 사진 | 렌더링 결과 |
|:---:|:---:|
| <img src="outputs/final_result/gt/00014.png" alt="트럭 뒤쪽과 배경의 나무, 건물을 찍은 사진"> | <img src="outputs/final_result/renders/00014.png" alt="트럭은 선명하지만 왼쪽 배경의 나무와 건물이 뭉개진 렌더링"> |

<p align="center">PSNR이 가장 낮은 테스트 시점, 17.00 dB</p>

PSNR이 가장 낮은 네 장은 연속한 시점인 12\~15번(17.00\~19.21 dB)입니다. 트럭은 형태가 유지되지만 뒤쪽의 나무와 건물이 뭉개집니다. 30,000회에서도 같은 네 장이 가장 낮아(17.48\~19.65 dB), 반복 횟수를 늘리는 것만으로는 해결되지 않았습니다. 시점별 수치는 [`per_view.json`](outputs/final_result/per_view.json)에 있습니다.

## 구조

```mermaid
flowchart LR
    A["사진과 COLMAP 결과"] --> B["데이터 검증"]
    B --> C["학습<br/>공식 3DGS + 추가 옵션"]
    C --> D["테스트 시점 렌더링"]
    D --> E["평가<br/>PSNR, SSIM, LPIPS"]
    E --> F["설정과 지표 요약"]
    C -.->|"point_cloud.ply"| G["Brush viewer"]
```

```text
3dgs_minimanimo.ipynb    공식 코드 설치, 옵션 적용, 학습, 평가까지 담은 Colab 노트북
3dgs_minimanimo.py       노트북을 코드로 내보낸 파일 (읽기용)
hybrid3dgs/              실행 파이프라인
scripts/                 파이프라인 실행, CUDA 빌드 수정
configs/                 실험 설정 예시
tests/                   설정과 데이터 검증 테스트
outputs/final_result/    truck 15,000회 결과 (지표, 로그, 렌더링 32장, 실제 사진 32장)
ply_viewer/              Brush 0.2.0 실행 파일 (Apple Silicon Mac용)
```

## 학습 옵션

3DGS는 장면을 수많은 3D Gaussian으로 표현합니다. 학습 중 화면에서의 위치 gradient가 기준값(threshold)보다 큰 Gaussian을 복제하거나 나누어 세부를 채우는데, 이 과정을 densification이라고 합니다. 공식 코드는 이 기준값이 고정되어 있어, 학습이 진행되면서 바뀌도록 옵션을 추가했습니다.

| 옵션 | 하는 일 | 공식 코드 | `truck` 15,000회 |
|---|---|---|---|
| `densify_grad_threshold` | densification을 시작할 때의 기준값 | 0.0002로 고정 | 0.0005 |
| `densify_grad_threshold_final` | densification이 끝날 때의 기준값 | 없음 | 0.0002 |
| `densify_schedule` | 기준값을 바꾸는 방식(`constant`, `linear`, `cosine`) | 없음 | `linear` |
| `opacity_reg` | 평균 opacity에 곱해 loss에 더하는 가중치 | 없음 | 0.0001 |
| `scale_reg` | 평균 scale에 곱해 loss에 더하는 가중치 | 없음 | 0.0001 |

표의 첫 줄은 공식 코드에 있던 옵션이고, 나머지 4개가 추가한 옵션입니다. 기준값이 높으면 gradient가 큰 Gaussian만 늘어나고, 낮추면 더 많은 Gaussian이 대상이 됩니다. 정규화 옵션까지 더한 전체 loss는 다음과 같습니다.

```math
L = (1-\lambda) L_1 + \lambda (1-\mathrm{SSIM}) + \lambda_o \overline{\alpha} + \lambda_s \overline{s}
```

| 기호 | 뜻 |
|:---:|---|
| $\lambda$ | 공식 코드의 loss에서 SSIM 항이 차지하는 비중, 0.2 |
| $\overline{\alpha}$ | 전체 Gaussian의 평균 opacity |
| $\overline{s}$ | 전체 Gaussian의 평균 scale |
| $\lambda_o$ | `opacity_reg` |
| $\lambda_s$ | `scale_reg` |

## 알려진 한계

- **추가한 옵션의 효과를 확인하지 못했습니다.** 같은 환경에서 공식 기본 설정으로 학습한 결과가 없습니다. 옵션이 품질을 높였는지 판단하려면 이 비교가 먼저 필요합니다.
- **정규화 항의 비중이 작습니다.** `truck` 15,000회의 마지막 로그에서 전체 loss는 0.0534, opacity 항은 0.0000221, scale 항은 0.0000022입니다.
- **Python 파이프라인만으로는 처음부터 실행할 수 없습니다.** 학습 옵션을 적용하는 코드가 노트북에만 있습니다. 위 결과도 노트북으로 실행했습니다.
- **일부 기록이 없습니다.** `truck` 30,000회는 지표만 있고 학습 로그가 없어 학습 시간을 비교할 수 없습니다.
- **테스트가 적습니다.** 설정 읽기와 데이터 검증의 정상 입력만 확인합니다.

<details>
<summary><b>실행 방법</b></summary>

학습에는 NVIDIA GPU가 필요합니다. 데이터는 공식 저장소가 제공하는 [T&T+DB COLMAP](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip)(650MB)을 받아 Google Drive의 `MyDrive/tandt_db/`에 풉니다.

### 노트북으로 실행

1. [Colab에서 노트북을 열고](https://colab.research.google.com/github/yukinokawa/3dgs_minimanimo/blob/main/3dgs_minimanimo.ipynb) 런타임을 GPU로 바꿉니다.
2. 두 번째 코드 셀에서 장면과 반복 횟수를 정합니다. 저장된 값은 `train` 장면 7,000회입니다. `truck` 15,000회를 실행하려면 다음 값을 바꿉니다.

   ```python
   DATASET_PATH = '/content/drive/MyDrive/tandt_db/tandt/truck'
   MODEL_PATH = '/content/drive/MyDrive/3dgs_outputs/truck15000'
   ITERATIONS = 15000
   DENSIFY_UNTIL_ITER = 10000
   ```

3. 셀을 위에서부터 차례로 실행합니다.

`DENSIFY_UNTIL_ITER`는 `train.log`에서 기준값이 0.0002에 도달한 시점으로 계산한 값입니다.

### 설정 파일로 실행

추가 옵션이 적용된 공식 코드가 있어야 합니다. 노트북을 6번 항목까지 실행한 Colab에서 이어서 진행합니다.

```bash
cd /content
git clone https://github.com/yukinokawa/3dgs_minimanimo.git
cd 3dgs_minimanimo
```

[`configs/truck_colab.json`](configs/truck_colab.json)의 `repo_dir`을 `/content/3dgs_project/gaussian-splatting`으로 바꾼 뒤 실행합니다.

```bash
# 데이터 확인
python3 scripts/run_hybrid_pipeline.py --config configs/truck_colab.json --stage validate

# 실행할 명령만 출력
python3 scripts/run_hybrid_pipeline.py --config configs/truck_colab.json --stage all --dry-run

# 학습, 렌더링, 평가
python3 scripts/run_hybrid_pipeline.py --config configs/truck_colab.json --stage all
```

`--stage`에는 `validate`, `train`, `render`, `metrics`, `all`을 쓸 수 있습니다. 이 설정은 7,000회 학습용이며, 설정 파일의 경로는 절대 경로로 적어야 합니다.

### 테스트

GPU나 추가 패키지 없이 Python 3.10 이상에서 실행됩니다.

```bash
python3 -m unittest discover -s tests
```

### 결과를 3D로 보기

Apple Silicon Mac에서 `./ply_viewer/brush_app`을 실행하고 **Load file**로 학습 결과를 엽니다. 파일은 `MODEL_PATH` 아래의 `point_cloud/iteration_15000/point_cloud.ply`에 있습니다. 용량이 커서 저장소에는 넣지 않았습니다.

</details>

## 출처와 라이선스

- **3D Gaussian Splatting:** Kerbl et al., [3D Gaussian Splatting for Real-Time Radiance Field Rendering](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/), ACM Transactions on Graphics, 2023. 노트북이 [공식 저장소](https://github.com/graphdeco-inria/gaussian-splatting)의 commit `54c035f`를 내려받아 사용하며, 비상업적 연구와 평가 목적으로만 쓸 수 있습니다.
- **데이터셋:** [Tanks and Temples](https://www.tanksandtemples.org/)
- **Viewer:** [Brush](https://github.com/ArthurBrussee/brush), Apache License 2.0 ([사본](ply_viewer/LICENSE))
