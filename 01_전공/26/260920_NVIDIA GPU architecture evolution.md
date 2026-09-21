---
tags:
  - gpu
  - gpu_architecture
  - deep_learning
  - training
  - monitoring
  - nvidia
links:
  - "[[260920_GPU architecture]]"
---

# NVIDIA GPU architecture evolution — AI 학습 관점의 전환 지도

> 대상: GPU/AI 학습 인프라를 설계·운영·모니터링하는 사람
>
> 범위: Tesla → Fermi → Kepler → Maxwell → Pascal → Volta → Turing → Ampere → Ada Lovelace → Hopper → Blackwell
>
> 기준 시점: 2026-09-20. NVIDIA가 공개한 아키텍처·제품 자료를 우선했으며, 제품별 SKU와 드라이버/CUDA 버전에 따라 실제 기능·성능은 달라질 수 있다.

## 0. 먼저 분리할 것: architecture, GPU, product, system

NVIDIA 자료에서 `architecture`, `GPU`, `accelerator/product`, `platform/system`이 한 문장에 섞이기 쉽다. 학습 장애를 분석할 때는 다음 계층을 분리해야 한다.

| 계층 | 예 | 무엇을 의미하는가 | 학습 운영에서 확인할 값 |
|---|---|---|---|
| Architecture | Volta, Ampere, Hopper, Blackwell | 여러 칩에 공유되는 설계 세대 | CUDA compute capability, Tensor Core 세대, 지원 데이터 타입 |
| GPU die / chip | GV100, GA100, GH100, GB100 | 특정 실리콘 구현. 같은 아키텍처라도 변형이 있음 | SM 수, L2, 메모리 컨트롤러, NVLink 세대 |
| Product / accelerator | Tesla V100, A100, H100, B200 | 보드/SXM/PCIe·메모리·전력·펌웨어까지 포함한 판매 단위 | HBM 용량/대역폭, TDP, 폼팩터, ECC, MIG 지원 |
| System / platform | DGX, HGX, GB200 NVL72 | 여러 GPU, NVSwitch, CPU, NIC, 냉각, 소프트웨어의 구성 | GPU 간 통신, 집단통신, 전력·열, 장애 도메인 |
| Software stack | CUDA, cuBLAS, cuDNN, NCCL, Transformer Engine | 하드웨어 기능을 실제 프레임워크 연산으로 노출하는 층 | 커널 선택, 지원 연산, 버전 호환, 프로파일러 지표 |

예를 들어 “Hopper가 900 GB/s다”는 문장은 불완전하다. Hopper 아키텍처의 기능과 H100/H200 제품의 메모리·NVLink 사양, 그리고 Grace Hopper 시스템의 NVLink-C2C를 구분해야 한다. “A100이 FP32보다 10배 빠르다” 역시 TF32 Tensor Core, 특정 입력·라이브러리·비교 기준을 생략한 마케팅식 표현일 수 있다.

또한 `Tesla`는 두 의미가 있다. 2006년경의 **Tesla architecture**는 CUDA 가능한 통합 그래픽/컴퓨팅 아키텍처 계열이고, `Tesla C870/K20/P100/V100`의 **Tesla product brand**는 여러 세대 제품명이다. V100은 Tesla 제품이지만 Volta 아키텍처이고, P100은 Tesla 제품이지만 Pascal 아키텍처다.

> **출처**
> - [CUDA GPU Compute Capability — 아키텍처와 compute capability 표](https://developer.nvidia.com/cuda/gpus)
> - [NVIDIA Tesla: A Unified Graphics and Computing Architecture](https://research.nvidia.com/publication/2008-04_nvidia-tesla-unified-graphics-and-computing-architecture)

## 1. 한눈에 보는 연대표

| 세대(대략적 최초 공개) | 대표 compute capability | 대표 데이터센터 제품 | 핵심 전환 | AI 학습에서의 의미 |
|---|---:|---|---|---|
| Tesla (2006–08) | 1.x | Tesla C870 계열 | CUDA/SIMT와 통합 그래픽·컴퓨팅 | GPU를 범용 병렬 프로세서로 쓰는 출발점. 현대 대규모 학습의 직접적인 기준으로 쓰기에는 너무 오래됨 |
| Fermi (2010) | 2.x | Tesla M2050/M2090 | 완전한 GPU 컴퓨팅 설계, ECC, L2, 동시 커널 | 신뢰성·메모리 일관성·동시성이 HPC/초기 딥러닝에 중요해짐 |
| Kepler (2012) | 3.x | Tesla K20/K40/K80 | SMX, Hyper-Q, Dynamic Parallelism | GPU 활용률을 막던 CPU 제출·제어 병목을 줄임. 다중 GPU 통신과 커널 동시성이 운영 이슈로 부상 |
| Maxwell (2014) | 5.x | Tesla M4/M40/M60, GeForce GTX 750/900 일부 | 전력 효율, 제어 로직·스케줄러 개선 | 같은 CUDA 코드를 더 낮은 전력으로 실행. 다만 데이터센터 학습용 핵심 도약은 다음 Pascal/Volta |
| Pascal (2016) | 6.x | Tesla P100 | HBM2, NVLink, FP16, page fault/Unified Memory 개선 | 메모리 대역폭·GPU 간 통신·혼합정밀 학습의 기반 확대 |
| Volta (2017) | 7.0 | Tesla V100 | **Tensor Core**, 독립 thread scheduling, FP16 입력/FP32 누산 | 행렬 연산 중심 학습이 전용 하드웨어 경로로 이동. AMP와 Tensor Core 사용률이 핵심 관측값 |
| Turing (2018) | 7.5 | T4, RTX 20 | Tensor Core 다중 정밀도, RT Core | AI 학습보다는 추론/그래픽의 저정밀 경로를 넓힘. T4는 저전력 추론에 강점 |
| Ampere (2020) | 8.0 (GA100) | A100 | TF32, BF16, FP64 Tensor Core, 2:4 sparsity, MIG, 큰 L2 | FP32 코드를 비교적 쉽게 Tensor Core로 전환; 멀티테넌시와 구조적 희소성까지 운영 범위에 포함 |
| Ada Lovelace (2022) | 8.9 (AD10x) | L4, L40, RTX 40 | 4세대 Tensor Core, FP8, 전력 효율·그래픽/추론 특화 | **데이터센터 대규모 학습의 주력 세대라고 단정하면 안 됨.** L4/L40은 추론·시각화·일부 파인튜닝에 적합한 SKU 중심 |
| Hopper (2022) | 9.0 | H100/H200 | FP8 Transformer Engine, TMA, WGMMA, DPX, NVLink 4 | Transformer 학습의 정밀도·메모리 이동·집단통신을 함께 최적화. 스케일링과 수치 안정성 관측이 필수 |
| Blackwell (2024) | 10.0 (GB100 기반) | B100/B200; GB200 Grace Blackwell superchip | 2-die GPU, 2세대 Transformer Engine, FP4/NVFP4, NVLink 5 | 초대형 모델·MoE에서 통신과 메모리, 4비트 수치법까지 공동 설계. 실제 학습 성능은 recipe·라이브러리·시스템 구성에 좌우 |

```mermaid
timeline
    title NVIDIA GPU architecture evolution (AI training lens)
    2006 : Tesla — CUDA/SIMT 출발
    2010 : Fermi — 완전한 GPU compute, ECC/L2
    2012 : Kepler — SMX, Hyper-Q, Dynamic Parallelism
    2014 : Maxwell — 전력 효율·제어 경량화
    2016 : Pascal — HBM2·NVLink·FP16
    2017 : Volta — Tensor Core, mixed precision training
    2018 : Turing — multi-precision Tensor Core·추론
    2020 : Ampere — TF32/BF16·2:4 sparsity·MIG
    2022 : Ada — FP8·전력 효율, 데이터센터 학습은 SKU 주의
    2022 : Hopper — FP8 Transformer Engine·TMA·WGMMA
    2024 : Blackwell — FP4/NVFP4·2-die·NVLink 5
```

연도는 아키텍처 또는 대표 제품의 최초 발표 시점을 간략화한 것이다. 세대가 겹치는 기간이 있고, 같은 아키텍처 이름 아래 데이터센터용 `GA100`과 그래픽용 `GA10x`처럼 기능·정밀도·MIG 지원이 다른 칩이 있다.

> **출처**
> - [CUDA GPU Compute Capability](https://developer.nvidia.com/cuda/gpus)
> - [NVIDIA Ampere Architecture In-Depth](https://developer.nvidia.com/blog/?p=17431)
> - [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/?p=45555)
> - [NVIDIA Blackwell architecture](https://www.nvidia.com/en-in/data-center/technologies/blackwell-architecture/)

연대표의 세부 근거는 각 세대 절의 출처를 함께 참조한다.

## 2. Tesla — GPU를 프로그래밍 가능한 병렬 컴퓨터로 만든 출발점

### 문제 → 추가된 설계 → 학습/모니터링 함의

- **문제**: CPU는 순차 제어에는 강하지만, 동일 연산을 대규모 데이터에 반복하는 그래픽·과학 계산에서는 병렬성이 부족했다. GPU 셰이더는 빠르지만 범용 계산 모델이 불편했다.
- **추가**: Tesla architecture는 통합 그래픽·컴퓨팅 배열과 대규모 멀티스레딩, C 또는 그래픽 API로 프로그래밍 가능한 병렬 프로세서를 제시했다. CUDA는 스레드–블록–그리드, warp 기반 SIMT 실행 모델을 노출했다.
- **함의**: 딥러닝 학습이 “GPU에서 실행된다”는 말의 기본 단위가 생겼다. 그러나 Tesla 세대에는 현대 Tensor Core가 없으므로, 오늘날의 GEMM/attention 성능을 `CUDA core 수` 하나로 추정해서는 안 된다.

AI 학습 전문가는 Tesla를 현재 장비 선택표가 아니라 **추상화의 기원**으로 읽는 편이 좋다. 병목은 계산 유닛만이 아니라 메모리 접근, warp divergence, launch overhead에 의해 결정된다는 원칙이 이때부터 이어진다.

모니터링에서는 `SM busy`가 높아도 유용한 학습 처리량이 높다고 단정하면 안 된다. 비정합 메모리 접근·분기 발산·낮은 점유율이 섞이면 “바쁜데 느린” 커널이 된다. 현대 프로파일러의 `eligible warps`, 메모리 효율, achieved occupancy를 함께 보는 습관의 출발점이다.

> **출처**
> - [NVIDIA Tesla: A Unified Graphics and Computing Architecture](https://research.nvidia.com/publication/2008-04_nvidia-tesla-unified-graphics-and-computing-architecture)
> - [CUDA C Programming Guide — Thread Hierarchy and SIMT](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)

## 3. Fermi — “그래픽 프로세서”에서 완전한 GPU 컴퓨팅 장치로

### 문제 → 추가된 설계 → 학습/모니터링 함의

- **문제**: 범용 HPC는 큰 주소 공간, 정확한 메모리 보호, 동시 커널, 캐시, 오류 검출을 필요로 했다. Tesla의 제한된 컴퓨팅 모델만으로는 대규모·장시간 작업을 안정적으로 운영하기 어려웠다.
- **추가**: Fermi는 통합 주소공간/64비트 지원, L2 cache, ECC, concurrent kernel execution, 다중 copy engine 등 GPU compute를 중심으로 한 구조를 도입했다. CUDA Toolkit 3.0은 Fermi용 ECC reporting과 하드웨어 디버깅/프로파일링을 함께 노출했다.
- **함의**: 학습은 “빠르게 한 번 실행”에서 “장시간 반복·복구 가능한 작업”으로 이동했다. ECC 오류, Xid, 온도·전력 throttle은 정확도 문제와 별개인 신뢰성 신호다. 체크포인트·재시도·오류 도메인 분리를 설계에 넣어야 한다.

Fermi의 핵심은 Tensor Core가 아니라 **기억장치와 실행 상태를 관리할 수 있는 계산 플랫폼**이었다. 따라서 Fermi 이후에도 GPU 아키텍처 전환을 평가할 때는 FLOPS만이 아니라 ECC/RAS, DMA, 커널 동시성, 프로파일링 가능성을 같이 봐야 한다.

> **출처**
> - [NVIDIA Fermi Compute Architecture Whitepaper](https://www.nvidia.com/content/PDF/fermi_white_papers/NVIDIAFermiComputeArchitectureWhitepaper.pdf)
> - [CUDA Toolkit 3.0 — Fermi support](https://developer.nvidia.com/content/cuda-toolkit-30-march-2010)
> - [NVML — event types and P-state/ECC/Xid monitoring](https://docs.nvidia.com/deploy/nvml-api/)

## 4. Kepler — CPU 제출 병목을 줄이고 병렬 실행을 키운 전환점

Kepler는 단순히 CUDA core를 늘린 세대가 아니다. HPC와 초기 딥러닝에서 GPU가 충분히 바쁘지 않은 이유를 **제어·제출·동시성**에서 찾고, 이를 하드웨어와 프로그래밍 모델로 완화한 세대다.

### 4.1 문제 → architectural addition → 운영 결과

1. **문제: SM 제어 로직과 전력 비용이 컸다.**
   - **추가**: GK110의 `SMX`는 제어 로직 비중을 줄이고 많은 CUDA core/SFU/LD-ST 유닛을 묶어 더 높은 처리량과 효율을 노렸다.
   - **학습 함의**: 같은 커널이라도 레지스터 사용량·block 크기·점유율이 SMX 자원 분할을 결정한다. `CUDA core 개수 × 클럭`은 실제 처리량이 아니다. achieved occupancy, issue stall, register spilling을 함께 확인한다.

2. **문제: CPU가 GPU에 커널을 순차 제출해 GPU가 idle해졌다.**
   - **추가**: `Hyper-Q`가 여러 CPU work queue를 GPU에 동시에 연결했고, `Dynamic Parallelism`은 GPU kernel이 새 kernel을 장치에서 실행할 수 있게 했다.
   - **학습 함의**: 데이터 로딩·전처리·통신·계산을 겹치는 파이프라인으로 설계할 수 있게 됐다. 모니터링에서 GPU utilization이 낮을 때 CPU launch latency, stream 동기화, host-to-device copy를 분해해야 한다. 단순히 batch를 키우는 것이 해결책이 아닐 수 있다.

3. **문제: 멀티 GPU/멀티 프로세스 확장이 CPU와 PCIe에 묶였다.**
   - **추가**: Kepler 세대의 Hyper-Q와 고속 interconnect 방향성은 다중 작업과 통신 중첩을 쉽게 했다. 제품·시스템에 따라 지원되는 링크와 대역폭은 달랐다.
   - **학습 함의**: 한 GPU의 kernel throughput보다 all-reduce가 전체 step 시간을 지배할 수 있다. `step time = input + compute + communication + synchronization`으로 분해해 NCCL 시간을 별도 기록한다.

### 4.2 AI 학습 전문가는 무엇을 측정하는가

| 현상 | Kepler식 원인 가설 | 우선 확인할 지표 |
|---|---|---|
| GPU utilization이 주기적으로 0에 가까움 | CPU launch/데이터 공급 또는 동기화 | CPU–GPU trace, stream idle, H2D/D2H 시간 |
| SM busy는 높지만 step이 느림 | 메모리 병목, 분기 발산, register spill | DRAM throughput, L2 hit, eligible warps, local memory |
| GPU 수를 늘려도 scaling이 멈춤 | Hyper-Q가 아니라 inter-GPU collective가 병목 | NCCL all-reduce 시간, 링크 대역폭, overlap 여부 |
| kernel을 합치면 빨라짐 | launch overhead/중간 메모리 왕복 | kernel 수, launch latency, global memory traffic |

Kepler의 의미는 “더 많은 코어”가 아니라 **GPU를 계속 공급하고 여러 작업을 겹치는 구조**다. 이후 Volta/Hopper에서도 이 관점은 그대로이며, Tensor Core가 빨라질수록 오히려 데이터 공급과 통신이 더 중요한 병목이 된다.

> **출처**
> - [Kepler GK110/210 GPU Computing Architecture Whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/documents/NVIDIA-Kepler-GK110-GK210-Architecture-Whitepaper.pdf)
> - [NVIDIA Kepler Architecture — SMX, Dynamic Parallelism, Hyper-Q](https://www.nvidia.com/pt-br/data-center/nvidia-kepler/)
> - [Kepler GK110 Compute Architecture Datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/documents/NV-DS-Tesla-KCompute-Arch-May-2012-LR.pdf)

## 5. Maxwell — 성능/와트와 제어 효율을 다시 설계

### 문제 → 추가된 설계 → 학습/모니터링 함의

- **문제**: Kepler는 높은 처리량을 위해 제어·스케줄링 전력을 많이 썼다. 모든 워크로드가 최대 연산 유닛을 활용하지 못하므로 성능/와트가 제한됐다.
- **추가**: Maxwell의 SMM은 제어 로직 partitioning, workload balancing, fine-grained clock gating, compiler-based scheduling, issue 개선 등으로 SM 효율을 높였다.
- **함의**: 기존 CUDA 프로그래밍 모델을 유지하면서도 같은 코드가 더 효율적으로 실행될 수 있었다. 학습 운영에서는 GPU utilization보다 `performance per watt`, clocks, power cap, thermal throttling을 함께 보게 된다.

Maxwell은 딥러닝 전용 Tensor Core를 추가한 세대가 아니다. 따라서 Maxwell 기반 제품의 높은 FP32/그래픽 성능을 Volta 이후 Tensor Core 학습 처리량과 직접 비교하면 안 된다. 특히 `CUDA core`, `FP32 TFLOPS`, `Tensor TFLOPS`는 서로 다른 경로다.

> **출처**
> - [Maxwell Architecture — NVIDIA Developer](https://developer.nvidia.com/maxwell-compute-architecture)

## 6. Pascal — 데이터와 GPU 간 이동이 학습의 1급 병목이 되다

### 문제 → 추가된 설계 → 학습/모니터링 함의

- **문제**: 모델·배치가 커지면서 연산기보다 DRAM bandwidth와 GPU 간 통신이 먼저 포화됐다. GPU를 더 붙여도 CPU/PCIe 복사가 scaling을 막았다.
- **추가**: 데이터센터용 GP100은 HBM2와 넓은 메모리 인터페이스, NVLink, page migration engine·hardware page faulting을 제공했다. GP100 SM은 native FP16과 높은 FP64를 지원했다.
- **함의**: 학습은 “GPU가 계산할 수 있는가”에서 “Tensor/배치가 GPU에 제때 도착하는가”로 관점이 이동했다. HBM bandwidth, host-to-device transfer, peer-to-peer/NVLink, all-reduce를 step trace에서 따로 측정해야 한다.

FP16은 Volta Tensor Core 이전에도 존재했지만, Pascal에서의 FP16 지원이 곧 현대 AMP와 같다는 뜻은 아니다. FP16 저장·연산 지원, FP32 누산, loss scaling, framework kernel 선택은 서로 다른 층이다.

**모니터링 체크**

- `dram__throughput` 계열과 실제 HBM 사용량을 비교한다. 대역폭 포화가 항상 좋은 것은 아니다. 작은 비정합 전송이 많아 유효 대역폭이 낮을 수 있다.
- NVLink가 있는 제품이라도 PCIe 보드·링크 토폴로지·스위치 구성에 따라 GPU 간 경로가 달라진다.
- Unified Memory page fault가 학습 루프에 섞이면 “메모리는 충분한데 step이 튄다”는 현상이 발생할 수 있다. page migration과 CPU access를 trace로 확인한다.

> **출처**
> - [GP100 Pascal Whitepaper](https://images.nvidia.com/content/pdf/tesla/whitepaper/pascal-architecture-whitepaper.pdf)
> - [Inside Pascal — NVIDIA Developer Blog](https://developer.nvidia.com/blog/?p=6535)
> - [Tesla P100 Data Center Accelerator](https://www.nvidia.com/en-au/data-center/tesla-p100/)

## 7. Volta — Tensor Core가 학습의 산술 경로를 바꾼 핵심 전환

Volta는 AI 학습 전문 관점에서 가장 중요한 세대 전환 중 하나다. Pascal까지의 “CUDA core로 FP32/FP16을 빠르게 실행”에서 **행렬 곱을 전용 matrix-multiply-accumulate 장치로 실행**하는 방향으로 바뀌었다.

### 7.1 문제 → architectural addition → 학습 결과

1. **문제: 신경망의 대부분은 큰 행렬 곱인데, scalar/vector ALU로 처리하면 데이터 재사용·에너지 효율이 낮다.**
   - **추가**: Volta GV100의 1세대 `Tensor Core`. 작은 행렬 타일의 MMA를 수행하고 FP16 입력과 FP32 accumulation 경로를 제공했다.
   - **학습 함의**: GEMM/conv가 Tensor Core eligible shape·alignment·dtype를 만족하는지에 따라 처리량이 급변한다. 모델이 FP16/BF16이라고 해서 자동으로 Tensor Core를 쓰는 것은 아니다. 실제 커널명, Tensor Core instruction, achieved FLOPs를 확인해야 한다.

2. **문제: 혼합정밀도는 빠르지만 underflow/overflow와 gradient loss가 생긴다.**
   - **추가**: FP16 입력–FP32 누산이라는 하드웨어 경로와 AMP/loss scaling이 결합됐다.
   - **학습 함의**: loss만 기록하지 말고 `grad scale`, overflow/underflow 횟수, NaN/Inf, FP32 master weight 여부를 기록한다. Tensor Core utilization이 높아도 수치 불안정으로 재시작하면 end-to-end 성능은 낮다.

3. **문제: warp 내부 thread가 하나의 lock-step 흐름이라는 가정은 복잡한 동기화에 취약했다.**
   - **추가**: Volta의 `independent thread scheduling`은 thread별 상태·program counter를 더 독립적으로 관리했다.
   - **학습 함의**: custom CUDA kernel의 동기화·warp-synchronous 가정을 재검토해야 한다. 오래된 kernel이 우연히 동작하던 것이 새 세대에서 race로 드러날 수 있다. correctness 테스트와 sanitizer를 성능 측정과 분리한다.

4. **문제: 연산량이 커질수록 SM 내부 데이터 이동과 shared memory가 병목이 됐다.**
   - **추가**: combined L1/shared memory 구조와 더 높은 SM 처리량, 새로운 scheduler가 Tensor Core를 공급하도록 했다.
   - **학습 함의**: Tensor Core가 빠른데도 `sm__pipe_tensor_cycles_active`가 낮다면 GEMM가 아니라 layout·shared memory·load/store·launch가 병목일 가능성이 크다.

### 7.2 Volta 이후의 공통 진단 질문

| 질문 | “예”일 때의 의미 | 확인 항목 |
|---|---|---|
| GEMM/conv가 Tensor Core kernel인가? | 전용 행렬 경로 사용 가능 | dtype, tile alignment, Nsight Compute instruction metrics |
| Tensor Core active인데 step이 느린가? | 데이터 공급·통신·동기화가 병목 | HBM/L2, kernel gap, NCCL overlap |
| AMP overflow가 반복되는가? | 정밀도 recipe/학습률/스케일 문제 | loss scale, grad norm, Inf/NaN, skipped step |
| GPU별 step 시간이 다른가? | imbalance, thermal/power, collective skew | rank별 trace, clocks, power, NCCL wait |

Tensor Core 도입은 “무조건 학습이 빨라졌다”가 아니라, **모델·라이브러리·정밀도·타일 형태가 하드웨어 경로와 맞을 때** 큰 이득이 난다는 계약을 만들었다.

> **출처**
> - [Introduction to the NVIDIA Tesla V100 GPU Architecture](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)
> - [CUDA 9 Features — Volta Tensor Cores and independent thread scheduling](https://developer.nvidia.com/blog/?p=7874)
> - [NVIDIA Tensor Core Programmability, Performance & Precision](https://arxiv.org/abs/1803.04014) — NVIDIA 연구진의 기술 분석(공식 제품 문서와 구분)

## 8. Turing — 저정밀 Tensor Core와 추론 경로의 확대

### 문제 → 추가된 설계 → 학습/모니터링 함의

- **문제**: Volta의 Tensor Core는 FP16 중심이었다. 추론에서는 INT8/INT4가 메모리와 지연시간을 줄일 수 있지만, 기존 경로가 충분히 노출되지 않았다.
- **추가**: Turing Tensor Core는 FP16과 함께 INT8/INT4 precision mode를 추가했고, RT Core와 그래픽·신경 렌더링 경로를 결합했다.
- **함의**: T4 같은 Turing 데이터센터 제품은 대규모 pretraining보다 inference/serving, 작은 batch, 전력 제한 환경에 자주 적합하다. INT8/INT4 처리량을 training 처리량으로 읽어서는 안 된다.

학습 전문가는 Turing을 “Volta Tensor Core의 범용화”와 “추론 중심 저정밀”의 경계로 보면 된다. INT8/INT4가 표시된 제품 표는 대개 추론 또는 특정 sparsity 조건이다. pretraining의 FP16/BF16/FP32 경로와 동일한 비교표에 놓지 않는다.

> **출처**
> - [Turing GPU Architecture In-Depth](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf)
> - [NVIDIA Turing Architecture Deep Dive](https://developer.nvidia.com/blog/?p=11872)

## 9. Ampere — 범용 학습 진입장벽과 멀티테넌시를 낮춘 전환

Ampere 데이터센터용 `GA100/A100`은 Volta의 Tensor Core를 이어받되, **FP32 학습을 Tensor Core로 가져오는 정밀도·메모리·격리 모델**을 동시에 추가했다.

### 9.1 문제 → architectural addition → 학습/운영 결과

1. **문제: 기존 FP32 코드가 Tensor Core의 FP16 입력 요구 때문에 수정 비용이 컸다.**
   - **추가**: `TF32` Tensor Core. FP32 입력/출력의 사용성을 유지하면서 내부 정밀도와 Tensor Core 처리량을 활용하는 경로를 제공했다.
   - **함의**: A100에서 FP32 모델이 자동으로 빨라질 수 있지만, TF32 허용 여부와 framework 설정, 정확도 변화는 반드시 확인한다. “코드 변경 없음”은 NVIDIA가 제시하는 사용성 목표이지 모든 모델·커널의 보장된 speedup이 아니다.

2. **문제: FP16만으로는 일부 모델·HPC에서 정밀도/범위가 부족했다.**
   - **추가**: BF16 Tensor Core, FP64 Tensor Core, INT8/INT4 등 정밀도 확장.
   - **함의**: BF16은 FP16보다 exponent 범위가 넓지만, 수치 안정성이 자동 보장되지는 않는다. dtype별 loss/grad norm, overflow, validation metric을 분리 기록한다.

3. **문제: Tensor Core가 빨라질수록 메모리와 cache가 공급을 못 따라갔다.**
   - **추가**: A100의 192 KB/SM combined L1/shared memory, 40 MB L2, L2 residency control, compute data compression, 비동기 global→shared copy.
   - **함의**: FLOPS보다 memory traffic과 tile 재사용이 실제 성능을 좌우한다. `dram__bytes`, L2 hit, shared-memory bank conflict, async copy wait를 본다.

4. **문제: 추론·개발·학습을 한 GPU에서 나누면 성능이 예측 불가능했다.**
   - **추가**: `MIG (Multi-Instance GPU)`가 GPU를 최대 7개 격리 인스턴스로 나누고 compute/cache/memory 경로를 분리했다.
   - **함의**: MIG는 단순 time-slicing과 다르다. 인스턴스 프로파일, HBM 용량, SM 수, interconnect 접근 제한을 스케줄러가 알아야 한다. MIG 환경에서 “GPU 100%”는 전체 GPU가 아니라 할당된 instance 기준일 수 있다.

5. **문제: 모델 pruning을 해도 비정형 sparsity는 하드웨어가 효율적으로 건너뛰기 어려웠다.**
   - **추가**: `2:4 structured sparsity`와 Sparse Tensor Core instruction.
   - **함의**: NVIDIA가 설명한 2:4는 4개 중 2개 non-zero라는 제약이다. dense training 후 pruning+fine-tuning으로 추론을 가속하는 경로와, 학습 중 sparse를 유지하는 경로는 다르다. “2배 peak”를 곧바로 end-to-end 학습 2배로 보고하지 않는다.

### 9.2 Ampere에서 반드시 기록할 메타데이터

- GPU SKU가 `GA100`인지 `GA10x`인지와 해당 compute capability(각각 8.0 또는 8.6)를 기록한다. 8.9는 Ada(`AD10x`)이므로 별도 세대로 분리한다.
- 실제 dtype이 FP32/TF32/BF16/FP16 중 무엇인지와 Tensor Core kernel 사용 여부.
- MIG profile, GPU memory limit, rank-to-instance mapping.
- L2/DRAM traffic, HBM 온도·전력·클럭, NVLink/NCCL 대역폭.
- sparsity가 모델 weight에 실제 적용됐는지, 해당 kernel이 sparse instruction을 사용하는지.

> **출처**
> - [NVIDIA Ampere Architecture In-Depth](https://developer.nvidia.com/blog/?p=17431)
> - [NVIDIA A100 Tensor Core GPU Architecture Whitepaper](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/nvidia-ampere-architecture-whitepaper.pdf)
> - [NVIDIA Ampere Architecture](https://www.nvidia.com/en-gb/data-center/ampere-architecture/)
> - [A100 Datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet.pdf)

## 10. Ada Lovelace — 학습 계보에서의 caveat

### 문제 → 추가된 설계 → 학습/모니터링 함의

- **문제**: 그래픽·neural rendering·저지연 AI 추론에서 더 높은 FP32/Tensor throughput과 전력 효율, FP8을 요구했다.
- **추가**: 4세대 Tensor Core, FP8 지원, 3세대 RT Core, 향상된 전력 관리와 AV1/영상 경로.
- **함의**: Ada 기반 `L4/L40/RTX 6000 Ada`는 추론·시각화·영상·일부 fine-tuning에서 가치가 크다. 그러나 A100/H100과 같은 데이터센터 대규모 pretraining SKU 계보로 단순 나열하면 안 된다. Ada의 FP8 Tensor Core가 있다고 해서 Hopper의 Transformer Engine과 동일한 학습 recipe·성능·메모리 경로를 의미하지 않는다.

Ada를 비교할 때는 “아키텍처가 무엇인가”보다 “어떤 제품/폼팩터인가”를 먼저 묻는다. L4는 전력·미디어·추론에, L40은 시각화와 AI에, RTX 40은 데스크톱/워크스테이션에 초점이 있다. 학습에 사용한다면 batch size, HBM/GDDR capacity, PCIe topology, framework kernel 지원을 실제 측정한다.

> **출처**
> - [NVIDIA Ada Lovelace Architecture](https://www.nvidia.com/en-zz/technologies/ada-architecture/)
> - [NVIDIA Ada GPU Architecture Whitepaper](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf)
> - [NVIDIA Ada Lovelace Professional GPU Architecture](https://images.nvidia.com/aem-dam/en-zz/Solutions/technologies/NVIDIA-ADA-GPU-PROVIZ-Architecture-Whitepaper_1.1.pdf)

## 11. Hopper — Transformer 학습을 계산·정밀도·메모리 이동·통신의 공동 문제로

Hopper는 Volta에서 시작된 Tensor Core 흐름을 Transformer 시대에 맞게 재조립했다. 핵심은 FP8 하나가 아니라 **정밀도 선택, tile 이동, warp-group 실행, GPU 간 scale-up을 하나의 파이프라인으로 묶은 것**이다.

### 11.1 문제 → architectural addition → 학습/모니터링 함의

1. **문제: Transformer GEMM은 FP16/BF16으로도 비용이 크고, 모델 크기가 커질수록 메모리·전력·통신이 급증한다.**
   - **추가**: 4세대 Tensor Core는 FP8, FP16, BF16, TF32, FP64, INT8 등 연산을 지원했고, `Transformer Engine`은 레이어별로 FP8과 16-bit 계산을 선택하며 scaling·recasting을 관리하도록 했다.
   - **함의**: FP8은 dtype 한 줄을 바꾸는 일이 아니다. amax/history, scaling factor, layer별 fallback, accumulation dtype, overflow를 기록한다. FP8 Tensor Core utilization과 validation loss를 함께 봐야 한다.

2. **문제: Tensor Core가 빨라져도 global memory에서 shared memory로 tile을 옮기는 주소 계산과 동기화가 병목이다.**
   - **추가**: `Tensor Memory Accelerator (TMA)`가 1D–5D tensor descriptor로 대규모 비동기 전송을 수행하고, asynchronous transaction barrier가 copy/compute overlap을 돕는다.
   - **함의**: Nsight trace에서 TMA load와 MMA가 실제로 겹치는지, barrier wait가 긴지 확인한다. `sm busy`만 보면 compute가 아니라 memory wait를 놓친다.

3. **문제: 큰 Transformer의 작업 단위가 한 warp를 넘어가며 synchronization·register pressure가 커졌다.**
   - **추가**: warp-group 수준 MMA(WGMMA)와 새로운 asynchronous execution 모델.
   - **함의**: kernel tile shape와 thread-block/warp-group 배치가 성능을 결정한다. custom kernel이나 새로운 compiler path를 사용할 때 occupancy보다 register/shared-memory 사용량과 tensor pipe utilization을 같이 측정한다.

4. **문제: 수백~수천 GPU의 all-reduce/parameter exchange가 계산보다 길어졌다.**
   - **추가**: NVLink 4, NVSwitch/SHARP 계열 scale-up 경로, H100 시스템의 고속 GPU 간 통신.
   - **함의**: H100 한 장의 peak FLOPS가 아니라 전체 cluster의 communication/computation overlap, topology, NCCL algorithm, link error/retry를 기록한다. GPU별 clock·온도보다 rank별 collective skew가 더 직접적인 원인일 수 있다.

5. **문제: AI 외에도 동적 프로그래밍·보안·멀티테넌시 요구가 커졌다.**
   - **추가**: DPX instructions, confidential computing, MIG 개선 등.
   - **함의**: AI training job의 데이터센터 신뢰성은 throughput만이 아니다. ECC/Xid, page retirement, confidential-compute 설정, MIG/partition 정책이 재현성과 장애 복구에 영향을 준다.

### 11.2 Hopper 학습 모니터링 최소 세트

| 축 | 관측할 것 | 이상 신호 |
|---|---|---|
| 수치 | FP8 scale/amax, loss/grad norm, overflow, validation | loss spike, 반복적인 FP8 fallback, skipped step |
| Tensor Core | MMA/WGMMA instruction, tensor pipe active, achieved TFLOPS | peak 대비 낮은 tensor active, shape 미정렬 |
| 메모리 | TMA bytes, barrier wait, HBM/L2, shared memory | TMA–MMA overlap 부재, barrier stall |
| 통신 | NCCL collective time, NVLink throughput, rank skew | step 중 collective가 지배, 특정 rank만 지연 |
| 신뢰성 | ECC, Xid, temperature, power, throttle reason | 재시도·clock drop·GPU별 성능 편차 |

Hopper의 “최대 FP8 성능”은 Transformer Engine과 지원 library, 올바른 scaling recipe, 적절한 GEMM shape, HBM/NVLink가 모두 맞을 때의 상한이다. 논문·벤치마크의 peak 수치를 사용자의 모델 wall-clock으로 옮길 때는 각 조건을 명시한다.

> **출처**
> - [NVIDIA Hopper Architecture In-Depth](https://developer.nvidia.com/blog/?p=45555)
> - [NVIDIA Hopper Architecture](https://www.nvidia.com/en-us/data-center/technologies/hopper-architecture/)
> - [NVIDIA H100 Tensor Core GPU Product Brief](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcs22/data-center/h100/PB-11133-001_v01.pdf)
> - [NVIDIA Grace Hopper Superchip Architecture In-Depth](https://developer.nvidia.com/blog/?p=57192)

## 12. Blackwell — 저정밀·대형 메모리·scale-up을 하나의 시스템 문제로

Blackwell은 “더 큰 GPU”라기보다 초대형 AI의 비용 구조를 겨냥한 공동 설계다. 아키텍처 수준의 기능과 GB200/B200/NVL72 시스템 수준의 기능을 특히 주의해 구분한다.

### 12.1 문제 → architectural addition → 학습/모니터링 함의

1. **문제: frontier model의 계산·메모리·통신이 단일 reticle/die와 기존 정밀도만으로 비싸다.**
   - **추가**: GB100 기반 데이터센터 Blackwell GPU는 두 개의 reticle-limited die를 10 TB/s NV-HBI로 연결해 unified GPU처럼 동작시키는 패키징/구조를 사용한다.
   - **함의**: die 경계를 숨기는 CUDA 모델과 실제 성능의 경계를 분리해 검증한다. cross-die traffic, L2/HBM locality, kernel placement가 공개 도구에서 어느 정도 보이는지 확인한다. “GPU 1개”가 물리적으로 단일 die라는 뜻은 아니다.

2. **문제: FP8/BF16만으로는 대규모 추론·학습 비용과 메모리 footprint를 더 줄이기 어렵다.**
   - **추가**: 5세대 Tensor Core와 2세대 Transformer Engine, FP4 계열 및 microscaling (`NVFP4` 등) 지원.
   - **함의**: 4비트는 저장/계산 bit 수만 바꾸는 양자화가 아니다. block grouping, scale dtype, per-tensor/per-block scale, accumulation, calibration/recipe를 함께 관리한다. 학습에서는 gradient volatility·dynamic range·수렴을 검증하고, 추론에서는 정확도·per-token throughput을 검증한다.

3. **문제: MoE와 trillion-parameter 모델은 GPU 간 parameter/activation 교환이 계산과 균형을 이루지 못한다.**
   - **추가**: 5세대 NVLink/NVSwitch scale-up과 GB200 NVL72 같은 rack-scale domain. NVIDIA 공개 자료는 NVLink 5가 GPU당 최대 1.8 TB/s급 bidirectional throughput과 대규모 GPU domain을 목표로 한다고 설명한다.
   - **함의**: 노드 수를 늘리는 것보다 NVLink domain/네트워크 계층을 먼저 확인한다. NCCL collective, expert routing, all-to-all, congestion, switch telemetry를 모델 trace와 함께 본다.

4. **문제: 데이터 로딩·압축 해제·CPU–GPU 이동이 AI 계산기를 굶긴다.**
   - **추가**: dedicated Decompression Engine, Grace CPU와 900 GB/s급 NVLink-C2C(GB200 시스템 설명), 높은 HBM 용량/대역폭.
   - **함의**: 이 기능은 Blackwell **GPU 아키텍처**만의 단일 SM 기능이 아니라 제품·superchip·system co-design의 일부다. 학습 파이프라인에서 storage→CPU→GPU의 압축·복사·전처리 시간을 분해하고, “GPU 사용률 낮음”을 곧바로 GPU 부족으로 결론내리지 않는다.

### 12.2 Blackwell의 공개 사실과 주의점

- 공개된 아키텍처 자료에서 FP4/NVFP4와 2세대 Transformer Engine은 분명히 언급되지만, 모든 프레임워크·모델이 자동으로 FP4 training을 지원한다는 뜻은 아니다.
- NVIDIA가 발표한 MLPerf/블로그 수치는 특정 software stack, batch, sequence length, cluster, sparsity/precision recipe를 포함한다. 사용자의 모델에 그대로 이전하지 않는다.
- `B200`, `GB200`, `GB300`, `NVL72`는 각각 GPU 제품·superchip·후속 제품·rack-scale system의 이름이다. Blackwell architecture의 단일 사양처럼 표에 넣지 않는다.
- Blackwell의 실제 관측에는 CUDA 12.8+와 지원 드라이버·컴파일러·라이브러리가 필요할 수 있다. 지원 버전과 kernel availability를 실험 기록에 남긴다.

### 12.3 Blackwell 학습 모니터링 최소 세트

| 축 | 추가 관측 | 해석상의 함정 |
|---|---|---|
| FP4/NVFP4 | block scale, scale saturation, quantization error, loss/grad norm | FP4 peak FLOPS를 모델의 delivered throughput으로 오인 |
| Tensor Core | FP4/FP8/BF16 kernel mix, achieved vs theoretical | 지원되지 않는 op가 FP32/BF16 fallback |
| 메모리 | HBM capacity/bandwidth, L2/TMEM(지원되는 제품·도구 범위), activation checkpoint traffic | 용량이 늘어도 expert/all-to-all가 병목일 수 있음 |
| scale-up | NVLink/NVSwitch bandwidth, all-reduce/all-to-all, switch congestion | GPU utilization 평균이 높아도 rank tail이 step을 결정 |
| 시스템 | CPU–GPU C2C, decompression, storage/data-loader latency, power/thermal | GPU 아키텍처 수치와 rack/system 처리량 혼동 |

> **출처**
> - [NVIDIA Blackwell: GPU Architecture for Generative AI & HPC](https://www.nvidia.com/en-in/data-center/technologies/blackwell-architecture/)
> - [CUDA Toolkit 12.8 delivers NVIDIA Blackwell support](https://developer.nvidia.com/blog/cuda-toolkit-12-8-delivers-nvidia-blackwell-support)
> - [NVIDIA Blackwell Platform Arrives to Power a New Era of Computing](https://nvidianews.nvidia.com/news/nvidia-blackwell-platform-arrives-to-power-a-new-era-of-computing)
> - [NVIDIA Blackwell Architecture Technical Brief / RTX Blackwell architecture PDF](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf)
> - [NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/?p=102000)

## 13. 전환의 인과 지도

아키텍처 변화는 독립적인 feature 목록이 아니라, 이전 병목에 대한 응답의 연쇄다.

```mermaid
flowchart LR
  P0[CPU 중심 계산·그래픽 셰이더 제약] --> T[Tesla: CUDA/SIMT]
  T --> P1[범용성·주소공간·신뢰성 부족]
  P1 --> F[Fermi: ECC·L2·동시 커널·64-bit]
  F --> P2[CPU 제출·제어·다중 작업 병목]
  P2 --> K[Kepler: SMX·Hyper-Q·Dynamic Parallelism]
  K --> P3[전력·제어 로직 비용]
  P3 --> M[Maxwell: clock gating·스케줄링·효율]
  M --> P4[데이터 이동·GPU 간 대역폭 부족]
  P4 --> Pa[Pascal: HBM2·NVLink·FP16·page fault]
  Pa --> P5[행렬 곱 중심 학습의 ALU 비효율]
  P5 --> V[Volta: Tensor Core·FP16/FP32 mixed precision]
  V --> P6[저정밀·FP32 진입·멀티테넌시·메모리 병목]
  P6 --> A[Ampere: TF32·BF16·2:4·MIG·큰 L2]
  A --> P7[Transformer 규모·정밀도·tile 이동·통신]
  P7 --> H[Hopper: FP8 TE·TMA·WGMMA·NVLink4]
  H --> P8[초대형 MoE·비용·4비트·rack-scale 통신]
  P8 --> B[Blackwell: FP4/NVFP4·2-die·NVLink5·C2C/압축]
```

이 다이어그램에서 화살표는 “이전 세대가 실패했다”가 아니라 “새로운 병목이 상대적으로 중요해졌다”는 뜻이다. Volta Tensor Core로 GEMM이 빨라지면 HBM·통신·입출력의 상대적 병목이 커지고, Hopper/Blackwell에서는 다시 low-precision scaling과 interconnect가 학습 시간의 큰 비율을 차지한다.

## 14. 세대 비교: 무엇을 비교해야 하는가

| 세대 | 주된 추가 | 연산 경로 | 메모리/통신 | 학습 전문가의 1차 질문 | 대표 모니터링 |
|---|---|---|---|---|---|
| Tesla | CUDA/SIMT | CUDA core | 기본 global/shared memory | 커널이 병렬 구조에 맞는가? | occupancy, divergence, memory coalescing |
| Fermi | GPU compute 완성도 | CUDA core, DP | L2, ECC, 64-bit, copy engine | 장시간 계산이 신뢰성 있게 지속되는가? | ECC/Xid, L2, copy/compute overlap |
| Kepler | SMX/Hyper-Q | 많은 CUDA core | 동시 queue, 제품별 링크 | GPU가 CPU/launch를 기다리는가? | CPU trace, stream idle, launch latency |
| Maxwell | 전력 효율 | CUDA core | cache/스케줄러 효율 | 같은 처리량의 전력·열은? | clocks, power, thermal, achieved occupancy |
| Pascal | HBM2/NVLink/FP16 | CUDA core + FP16 | HBM, P2P/NVLink | 데이터가 계산기를 제때 공급하는가? | HBM/PCIe/NVLink, page fault |
| Volta | Tensor Core | FP16→FP32 MMA | L1/shared 통합, NVLink | GEMM이 Tensor Core를 타는가? | tensor pipe, dtype, grad scale |
| Turing | INT8/INT4 Tensor Core | Tensor Core 다중 정밀도 | 제품별 GDDR/HBM | 추론/학습 경로를 혼동하지 않았는가? | precision mix, latency, power |
| Ampere | TF32/BF16/sparsity/MIG | 3세대 Tensor Core | 40 MB L2, HBM2, NVLink3 | FP32가 TF32로, sparse가 실제로 쓰이는가? | TF32/BF16, L2, MIG, NCCL |
| Ada | FP8/효율/미디어 | 4세대 Tensor Core | 제품별 GDDR, PCIe | 데이터센터 학습 SKU인가, 추론 SKU인가? | FP8 kernel, memory, power/thermal |
| Hopper | FP8 TE/TMA/WGMMA | 4세대 Tensor Core | HBM3, NVLink4, TMA | 정밀도·이동·통신이 겹치는가? | amax/scale, TMA/barrier, NCCL |
| Blackwell | FP4/NVFP4/2-die/NVLink5 | 5세대 Tensor Core | HBM3e, NV-HBI, NVLink 5; GB200 system에서는 NVLink-C2C | 4비트 recipe와 rack-scale 통신이 안정적인가? | scales, quant error, all-to-all, system telemetry |

### 수치 비교를 읽는 규칙

1. **Peak FLOPS ≠ training throughput**: peak는 특정 dtype·sparsity·클럭·shape 조건이다.
2. **TFLOPS의 종류를 쓰기**: FP32 CUDA, TF32 Tensor Core, FP16/BF16 Tensor Core, FP8, FP4는 서로 다른 숫자다.
3. **메모리 용량 ≠ 메모리 대역폭**: OOM은 용량 문제이고, 낮은 arithmetic intensity는 대역폭 문제다.
4. **NVLink bandwidth ≠ end-to-end scaling**: topology, NCCL protocol, all-reduce/all-to-all, overlap에 따라 달라진다.
5. **아키텍처 세대 ≠ 제품 SKU**: 같은 이름 아래 die·메모리·전력·MIG·링크가 다르다.

## 15. AI 학습·운영자를 위한 공통 모니터링 프레임

```mermaid
flowchart TD
  S[학습 step time] --> I[Input/data loader]
  S --> C[Compute kernels]
  S --> N[Network/collective]
  S --> Y[Sync/idle/tail]
  C --> D[Dtype·Tensor Core·GEMM shape]
  C --> M[HBM/L2/shared/TMA memory]
  C --> R[Power·clock·thermal·RAS]
  D --> Q[Loss·grad norm·overflow·validation]
  N --> T[NCCL all-reduce/all-to-all·topology]
  Y --> W[rank skew·barrier·CPU launch]
  Q --> G{수렴·정확도·재현성}
  T --> G
  W --> G
  R --> G
```

세대가 바뀌어도 다음 네 층을 모두 기록하면 원인 추정이 쉬워진다.

| 층 | 최소 기록 | 왜 필요한가 |
|---|---|---|
| 모델/수치 | model config, batch/sequence, dtype, AMP/TE 설정, seed | 하드웨어 비교의 조건을 고정 |
| 커널/계산 | kernel 이름, GEMM shape, Tensor Core instruction, achieved FLOPS | peak와 실제 경로를 구분 |
| 메모리/통신 | HBM/L2/DRAM, PCIe/NVLink, NCCL collective, input pipeline | 데이터 공급·scale-up 병목을 분해 |
| 시스템/RAS | temperature, power, clock, throttle, ECC/Xid, driver/CUDA/container | 재현성·장애·성능 저하의 외부 원인을 추적 |

NVIDIA CUPTI/Nsight가 제공하는 counter는 하드웨어 이벤트의 관측 수단이지, 자동 원인 판정기가 아니다. counter 이름과 의미는 compute capability·도구 버전에 따라 달라질 수 있으므로 프로파일러 버전과 GPU SKU를 실험 기록에 함께 남긴다.

> **출처**
> - [CUPTI Documentation](https://docs.nvidia.com/cupti/)
> - [Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/)
> - [Nsight Compute Documentation](https://docs.nvidia.com/nsight-compute/)
> - [NVML API Reference](https://docs.nvidia.com/deploy/nvml-api/)

## 16. canonical English terms

| English term | 한국어로 설명할 때의 기준 |
|---|---|
| Streaming Multiprocessor (SM) | GPU 내부의 스레드 실행·스케줄링·연산 자원 묶음. “코어 1개”와 동일하지 않음 |
| CUDA Core | NVIDIA가 명명한 scalar ALU 계열 실행 유닛. Tensor Core와 구분 |
| Tensor Core | matrix multiply-accumulate 전용 유닛. 세대별 지원 dtype/연산 형태가 다름 |
| SIMT (Single Instruction, Multiple Threads) | warp 단위로 같은 명령을 여러 thread에 적용하는 실행 모델 |
| warp / warp-group | 기본 32-thread 실행 단위 / Hopper 이후 128-thread 수준 협력 단위 등. ISA·API 문맥을 명시 |
| Streaming Multiprocessor (SM) occupancy | 활성 warp가 SM의 최대치에 차지하는 비율. 높은 occupancy가 항상 높은 처리량은 아님 |
| Tensor Core utilization | Tensor Core pipeline이 실제로 바쁜 정도. GPU utilization과 다름 |
| mixed precision | 입력·중간·누산·저장에 서로 다른 precision을 쓰는 방식 |
| TensorFloat-32 (TF32) | Ampere 데이터센터 Tensor Core의 FP32 입력 친화 경로. FP32와 동일한 정밀도라는 뜻이 아님 |
| BF16 / FP16 | 16-bit floating formats. exponent/mantissa 차이와 framework recipe를 함께 기록 |
| FP8 / FP4 / NVFP4 | 저정밀 format. scaling metadata·누산·recipe 없이는 정확도 의미를 해석할 수 없음 |
| Transformer Engine | Hopper에서 부각된 layer별 low-precision 선택·scaling을 포함한 hardware/software co-design |
| structured sparsity (2:4) | 네 값 중 두 값만 non-zero가 되도록 제약하는 구조. 비정형 pruning과 다름 |
| HBM / HBM2 / HBM3 / HBM3e | GPU 패키지와 가까운 고대역폭 메모리. capacity와 bandwidth를 별도 기록 |
| L2 cache / L1 / shared memory | 서로 다른 수준의 on-chip memory. Ampere 이후 L1/shared 결합 구조 등 세대 차이를 주의 |
| TMA (Tensor Memory Accelerator) | Hopper의 descriptor 기반 비동기 tensor memory transfer |
| NVLink / NVSwitch | GPU 간 scale-up interconnect / switch fabric. 제품·세대별 링크 수·대역폭이 다름 |
| NVLink-C2C | CPU–GPU chip-to-chip 연결. Grace Hopper/Grace Blackwell 시스템 문맥에서 사용 |
| MIG (Multi-Instance GPU) | 물리 GPU를 격리된 GPU instance로 분할하는 기능. time-slicing과 구분 |
| NCCL collective | all-reduce, all-gather, all-to-all 등 분산 학습 집단통신 |
| achieved throughput | 실제 실행에서 얻은 처리량. theoretical peak와 구분 |
| RAS (Reliability, Availability, Serviceability) | ECC, Xid, page retirement, 장애 격리·복구 등 운영 신뢰성 |

## 17. 공개 사실, 추론, 마케팅을 구분하는 법

1. **공개 사실**: whitepaper/datasheet가 특정 SKU의 SM 수, memory type, supported dtype, compute capability를 명시한 것.
2. **합리적 추론**: Tensor Core가 추가되면 GEMM 비중이 큰 학습에서 유리할 가능성이 있다는 해석. 실제 속도는 kernel/library/shape 측정이 필요하다.
3. **마케팅 주장**: “up to”, “world’s fastest”, “10x” 같은 표현. 비교 GPU, precision, sparsity, batch, software, system 조건을 원문에서 확인한다.
4. **벤치마크 사실**: MLPerf나 NVIDIA 블로그의 특정 제출 결과. 사용자의 모델 성능을 보장하지 않는다.
5. **제품-아키텍처 혼동**: H100의 기능을 Hopper 전체에, B200의 HBM/전력을 Blackwell 전체에 일반화하지 않는다.
6. **미공개 영역**: NVIDIA가 공개하지 않은 스케줄러 세부, 내부 firmware 정책, 일부 counter 의미는 관측 결과로만 추정하고 사실처럼 쓰지 않는다.

## 18. 실전 질문: 세대 교체를 어떻게 판단할까

| 질문 | 판단 기준 |
|---|---|
| “더 최신 아키텍처면 무조건 학습이 빠른가?” | 모델의 dominant kernel이 새 Tensor Core/dtype 경로를 타는지, memory/communication이 지배하지 않는지 먼저 확인 |
| “GPU utilization이 95%인데 왜 느린가?” | GPU-wide utilization은 Tensor Core·HBM·통신·대기 구분이 없다. kernel/trace/counter로 분해 |
| “FP8/FP4를 켜면 곧바로 학습 비용이 절반인가?” | scaling recipe, fallback, convergence, validation accuracy, communication·I/O를 포함한 wall-clock과 cost를 비교 |
| “MIG로 학습을 나누면 GPU를 효율적으로 공유할 수 있나?” | instance profile의 SM/HBM/캐시·통신 제약과 job의 batch/메모리 요구를 맞춰야 한다 |
| “NVLink가 있는데 all-reduce가 느린 이유는?” | 링크 토폴로지, NCCL algorithm, rank placement, message size, overlap, switch congestion을 확인 |
| “A100/H100/B200 중 무엇을 사야 하나?” | 모델 크기·dtype·메모리 용량·scale-up·전력·소프트웨어 지원·가용성으로 TCO를 비교. architecture 이름만으로 결정하지 않음 |

## 19. review questions & answers

### Q1. Tesla product와 Tesla architecture의 차이는?

**A.** Tesla architecture는 CUDA/SIMT 기반의 GPU 컴퓨팅 설계 계열명이고, Tesla C870/K20/P100/V100은 제품 브랜드다. K20은 Kepler, P100은 Pascal, V100은 Volta 기반이므로 제품명과 아키텍처명을 교환해 쓰면 안 된다.

### Q2. Kepler의 Hyper-Q가 학습을 빠르게 한 직접적인 이유는?

**A.** 여러 CPU work queue가 GPU에 동시에 작업을 제출할 수 있어 CPU 제출 병목과 kernel idle을 줄였기 때문이다. 모델의 GEMM 자체를 Tensor Core처럼 바꾼 기능은 아니다. 실제 효과는 launch pattern, stream, 데이터 공급, 동시성에 달려 있다.

### Q3. Volta Tensor Core가 학습에 만든 가장 큰 변화는?

**A.** 행렬 곱을 전용 MMA 유닛에서 수행하고 FP16 입력·FP32 누산 경로를 제공해 mixed-precision training의 처리량/전력 효율을 크게 높인 것이다. 단, shape·alignment·library kernel이 조건을 만족해야 하며 AMP 설정과 수치 안정성 검증이 필요하다.

### Q4. TF32와 FP32는 같은가?

**A.** 아니다. TF32는 Ampere Tensor Core가 FP32 입력 친화적으로 처리하는 별도 경로다. 사용성은 FP32에 가깝지만 유효 mantissa/연산 경로와 정확도가 동일하다고 가정하면 안 된다. framework의 TF32 허용 설정과 validation 결과를 기록한다.

### Q5. Ampere 2:4 sparsity의 “2배”를 어떻게 해석해야 하나?

**A.** 4개 단위에 2개 non-zero라는 구조를 하드웨어가 이용할 때 특정 Tensor Core peak throughput이 증가한다는 뜻이다. 비정형 sparse 모델·dense training·전체 step wall-clock에 자동 적용되는 2배 보장이 아니다.

### Q6. Ada를 H100과 같은 데이터센터 학습 세대로 취급하면 안 되는 이유는?

**A.** Ada는 L4/L40/RTX 등 다양한 제품으로 전개됐고 추론·시각화·미디어·전력 효율에 초점이 큰 SKU가 있다. H100은 Hopper 기반 데이터센터 학습/추론 제품으로 Transformer Engine, HBM3, NVLink4 등 다른 시스템 목표를 가진다. 같은 FP8 표기만으로 training behavior를 동일시할 수 없다.

### Q7. Hopper에서 FP8 학습 모니터링에 추가해야 하는 것은?

**A.** layer별 scaling factor/amax history, FP8 fallback, overflow/skipped step, grad norm, validation metric을 추가한다. FP8 Tensor Core utilization만 높고 loss가 불안정하면 성공한 최적화가 아니다.

### Q8. Hopper TMA는 단순히 메모리 대역폭을 늘리는 기능인가?

**A.** 아니다. TMA는 descriptor 기반 다차원 tensor 이동과 비동기 copy/barrier로 주소 계산·동기화 비용을 줄이고 copy–compute overlap을 돕는다. 실제 이득은 kernel이 TMA를 사용하고 MMA와 겹치는지에 달려 있다.

### Q9. Blackwell의 NVFP4를 이해할 때 architecture와 system을 어떻게 나누나?

**A.** NVFP4/5세대 Tensor Core/2세대 Transformer Engine은 아키텍처·GPU 경로의 주제다. NVLink 5, NVSwitch, NVLink-C2C, GB200/GB300 NVL72, 냉각·네트워크는 product/system의 주제다. end-to-end 학습 성능은 둘의 결합과 software recipe로 결정된다.

### Q10. 세대 비교에서 첫 번째로 고정해야 할 실험 조건은?

**A.** GPU SKU와 compute capability, CUDA/driver/framework/library 버전, 모델·batch·sequence length, dtype/AMP/TE 설정, seed, 데이터 파이프라인, GPU 수와 topology다. 이 조건이 고정되지 않으면 architecture 효과와 software/system 효과를 분리할 수 없다.

### Q11. GPU utilization 100%가 좋은 학습의 증거인가?

**A.** 아니다. GPU-wide utilization은 Tensor Core가 실제로 유용한 GEMM을 수행하는지, HBM wait인지, 통신을 기다리는지 알려주지 않는다. step trace, kernel metrics, HBM/L2, NCCL, power/thermal을 함께 봐야 한다.

### Q12. “최신 아키텍처가 항상 더 싸다”를 검증하려면?

**A.** 구매가가 아니라 목표 정확도까지의 `wall-clock × GPU hourly cost + energy + 운영 실패/재시작 비용`을 비교한다. low precision이 수렴을 늦추거나 fallback을 만들면 peak FLOPS가 높아도 총비용은 증가할 수 있다.

## 20. 한 문장 요약

NVIDIA GPU의 진화는 CUDA/SIMT로 병렬성을 열고(Tesla), GPU compute의 신뢰성과 동시성을 만들고(Fermi/Kepler), 전력·메모리·통신을 개선한 뒤(Maxwell/Pascal), Tensor Core와 mixed precision으로 학습 산술을 바꾸고(Volta), TF32/BF16/MIG로 확장성을 높이며(Ampere), Transformer의 정밀도·메모리 이동·scale-up을 함께 최적화하고(Hopper), FP4/NVFP4·2-die·NVLink 5로 초대형 AI 시스템의 비용 구조를 다시 설계하는 과정이다(Blackwell). 실제 학습 성능은 세대 이름이 아니라 **모델 커널·정밀도 recipe·메모리·통신·소프트웨어·시스템 관측값의 결합**으로 판정한다.
