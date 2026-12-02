---
tags:
  - gpu
  - gpu_architecture
  - monitoring
links:
  -
---

# GPU Architecture: CUDA 실행 모델부터 NVIDIA B200/Blackwell까지

![[260920_GPU 내부 구조.svg]]

> 대상: AI 학습을 설계·튜닝·장애 분석하는 엔지니어. CUDA의 `grid`·`block`은 **논리 작업 단위**이고, SM·GPC·HBM은 이를 실행하는 **물리 자원**이다.

## 0. 먼저 보는 전체 계층

```text
학습 프로세스 / PyTorch
  └─ CUDA stream → kernel launch → grid
       └─ (선택) thread-block cluster → thread block → warp(32 threads) → thread

GPU device: GPC → TPC → SM, GPU-wide L2, memory controller, HBM3E
server:     8 × B200 SXM ↔ NVLink 5 / NVSwitch
cluster:    여러 server ↔ InfiniBand 또는 Ethernet ↔ NCCL collective
```

AI 학습의 병목은 보통 다음 셋이다: Tensor Core가 계산을 기다리는지, HBM에서 데이터를 기다리는지, NVLink/NIC collective를 기다리는지. 가까운 memory일수록 재사용 비용은 낮지만 공유 범위는 좁다.

> **Sources**
>
> - [CUDA C++ Programming Guide — Thread hierarchy](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
> - [CUDA C++ Programming Guide — Hardware multithreading](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)

## 1. CUDA execution hierarchy

### 1.1 Host, device, kernel, stream

CPU의 **host code**가 GPU device에 allocation, copy, kernel launch를 요청한다. GPU의 `__global__` 함수가 **kernel**, 한 launch 전체가 **grid**다. `stream`은 GPU에 제출하는 작업 순서를 표현한다. 같은 stream의 순서는 보존되고, 다른 stream은 의존성과 자원이 허용하면 copy·kernel·communication을 겹쳐 실행할 수 있다.

`<<<grid, block, sharedMem, stream>>>`의 grid와 block은 하드웨어 주소가 아니다. scheduler가 block을 실행 가능한 SM에 배치하므로 “block 7은 SM 7”이라는 대응은 없다.

### 1.2 Grid → cluster → block → warp → thread

| 계층                   | CUDA의 의미           | 실제 실행/협력 범위        | 실무 포인트                                      |
| -------------------- | ------------------ | ------------------ | ------------------------------------------- |
| Grid                 | 한 kernel의 모든 block | GPU 전체             | 하나의 GEMM·attention·optimizer kernel         |
| Thread-block cluster | 여러 block의 선택적 묶음   | 한 GPC에 co-schedule | cluster-wide 협력·DSMEM 필요 시                  |
| Thread block (CTA)   | 협력하는 thread 묶음     | 한 SM에 resident     | shared-memory tile, `__syncthreads()` 범위    |
| Warp                 | 32 threads         | SM의 issue 단위       | Tensor Core tile, coalescing, divergence 단위 |
| Thread               | 독립 index/state     | warp의 lane         | element 또는 작은 tensor tile 담당                |

`threadIdx`, `blockIdx`, `blockDim`, `gridDim`으로 전역 index를 계산한다. 2D/3D 표기는 data layout을 표현하기 편한 방식일 뿐 성능 자체를 바꾸지 않는다. 연속 `threadIdx.x`가 먼저 같은 warp에 묶이므로, 이를 연속 memory 주소와 맞추는 것이 coalescing의 출발점이다.

Compute Capability 9.0부터는 **Thread Block Cluster**가 추가되었다. cluster의 block은 한 **GPC**에 같이 배치되고 서로의 shared memory에 read/write/atomic을 할 수 있다(Distributed Shared Memory, DSMEM). portable cluster 크기는 최대 8 blocks이지만, 실제 상한은 GPU와 MIG 구성을 runtime API로 확인해야 한다.

### 1.3 SIMT와 occupancy

**SIMT (Single Instruction, Multiple Threads)** 에서 warp scheduler가 ready warp의 명령을 발행한다. warp 내부의 branch 경로가 갈리면 경로를 마스크하며 나누어 실행하는 **warp divergence**가 생긴다. memory load를 기다리는 warp가 있으면 SM은 다른 ready warp를 실행해 latency를 숨긴다.

동시 resident block/warp 수는 thread·warp 상한, register 사용량, shared-memory 사용량, GPU별 resource limit의 최솟값으로 정해진다. 이것이 **occupancy**와 관련되지만 높은 occupancy 자체가 목적은 아니다. register를 무리하게 줄여 spill을 만들거나 shared-memory tile 재사용을 잃으면 오히려 느리다.

> **Sources**
>
> - [CUDA C++ Programming Guide — Thread hierarchy and clusters](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#thread-hierarchy)
> - [CUDA C++ Programming Guide — Hardware multithreading](https://docs.nvidia.com/cuda/cuda-programming-guide/03-advanced/advanced-kernel-programming.html)
> - [NVIDIA CUDA FAQ — occupancy factors](https://developer.nvidia.com/cuda/faq)

## 2. GPU physical hierarchy와 SM

### 2.1 GPC → TPC → SM

NVIDIA GPU의 반복 구조는 보통 **GPC (GPU Processing Cluster) → TPC (Texture Processing Cluster) → SM (Streaming Multiprocessor)** 로 설명된다. SM 밖에는 모든 SM이 공유하는 L2 cache, memory controller, HBM이 있다.

- **GPC**: 여러 TPC/SM을 묶는 상위 처리 cluster이며 CUDA thread-block cluster의 co-scheduling 범위다.
- **TPC**: 전통적인 NVIDIA block diagram의 SM 중간 묶음이다.
- **SM**: CUDA block을 수용하고 warp를 schedule하는 기본 compute engine이다.
- **L2 / memory controller / HBM**: 특정 SM/GPC가 아닌 GPU-wide data path다.

CUDA가 GPC/TPC/SM을 1:1 API로 노출하지는 않는다. B200의 활성 GPC/TPC/SM 수, cache partition, clock/power bin은 제품 SKU 및 설정에 따라 달라지거나 세부 공개 범위 밖일 수 있다. 따라서 이 노트와 SVG는 개념도이며 die floorplan이 아니다.

### 2.2 SM 내부의 개념적 구성

| 구성                        | 역할                               | 학습 커널에서의 해석                                              |
| ------------------------- | -------------------------------- | -------------------------------------------------------- |
| Warp scheduler / dispatch | ready warp 선택·명령 issue           | dependency·memory latency·divergence가 있으면 issue slot이 빈다 |
| Register file             | thread별 private working set      | accumulator를 보관; 부족하면 local-memory spill 가능              |
| CUDA cores                | 일반 FP/INT·주소 계산                  | indexing, elementwise, reduction 일부                      |
| Tensor Cores              | matrix multiply-accumulate (MMA) | GEMM·attention 핵심; data type/tile 공급이 관건                 |
| Load/Store units          | memory load/store                | coalescing·cache hit가 성능 좌우                              |
| Shared memory / L1        | scratchpad와 on-chip cache        | block tile 재사용, bank conflict와 barrier 주의                |
| SFU / read-only cache     | 특수 함수·instruction/read cache     | activation, read pattern의 보조 경로                          |

Tensor Core peak는 전체 성능이 아니다. 빠른 MMA라도 operand가 HBM에서 늦게 오거나 register spill, collective 대기가 있으면 step time이 줄지 않는다. 고성능 GEMM은 보통 `HBM → L2 → shared memory → registers → Tensor Core`로 tile을 옮겨 여러 번 재사용한다.

> **Sources**
>
> - [NVIDIA Hopper Architecture In-Depth — GPC/TPC/SM/L2/HBM 공개 예시](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/)
> - [CUDA C++ Programming Guide — block clusters / DSMEM](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#thread-block-clusters)
> - [NVIDIA Blackwell Architecture](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)

## 3. Memory hierarchy: 공간과 물리 위치를 구별하기

CUDA **memory space**는 가시성·수명을, register/L1/L2/HBM은 물리 계층을 말한다. 특히 `local memory`는 *thread-private 주소 공간*일 뿐 빠른 on-chip memory라는 뜻이 아니다. register spill 등의 local memory는 보통 device-memory(HBM) 경로를 사용한다.

| 공간/계층              | 가시성·수명                  | 일반적 물리 위치                                         | 핵심 주의점                                          |
| ------------------ | ----------------------- | ------------------------------------------------- | ----------------------------------------------- |
| Register           | thread 전용               | SM on-chip                                        | 과다 사용은 occupancy 감소, 부족하면 spill                 |
| Local memory       | thread 전용               | 보통 device DRAM 경로                                 | dynamic array/index, spill에서 나타날 수 있음           |
| Shared memory      | 같은 block, block 수명      | SM on-chip                                        | 명시적 scratchpad; barrier/bank layout 필요          |
| DSMEM              | 같은 block cluster        | cluster 내 다른 SM shared memory까지                   | 원격 access와 cluster sync 비용 고려                   |
| L1 cache           | 해당 SM 중심                | SM on-chip                                        | 세대에 따라 shared memory와 물리 자원 구성                  |
| L2 cache           | 모든 SM                   | GPU-wide on-chip                                  | 여러 SM의 재사용으로 HBM traffic 감소                     |
| Global memory      | grid의 모든 thread         | B200에서는 HBM3E (다른 GPU는 device memory 종류가 다를 수 있음) | parameter, activation, optimizer state의 대용량 저장소 |
| Constant / texture | 모든 thread의 read-only 경로 | device memory + cache                             | broadcast·locality 등 읽기 패턴에 맞춤                  |
| Host memory        | CPU/host 소유             | DDR/LPDDR                                         | PCIe 또는 NVLink-C2C를 통과                          |

### 3.1 HBM에서 Tensor Core까지

```text
HBM global memory
  └─ A/B tile load (warp requests are coalesced)
       └─ L2 cache
            └─ shared memory staging / async copy
                 └─ warp가 register fragment를 읽음
                      └─ Tensor Core MMA; accumulator는 register에 유지
                           └─ C를 global memory에 store
```

thread 안에서 반복되는 값은 register, block의 여러 warp가 쓰는 tile은 shared memory, 여러 SM이 공유해 읽을 수 있는 값은 L2 locality를 노린다. HBM에서 같은 tile을 반복해 읽지 않게 만드는 것이 arithmetic intensity의 핵심이다.

### 3.2 점검 규칙

1. **Coalescing**: 같은 warp의 thread가 가능한 한 인접 global-memory 주소를 접근하게 한다.
2. **Reuse**: HBM tile을 shared memory와 register에서 충분히 재사용한다.
3. **Spill**: compiler report와 profiler의 local load/store 증가를 확인한다.
4. **Synchronization**: shared memory producer/consumer에는 정확한 barrier가 필요하며, 불필요하게 범위를 키우지 않는다.

> **Sources**
>
> - [CUDA C++ Programming Guide — Memory hierarchy](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#memory-hierarchy)
> - [CUDA C++ Programming Guide — Memory-space specifiers](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html#memory-space-specifiers)
> - [NVIDIA technical blog — CUDA memory hierarchy](https://developer.nvidia.com/blog/cuda-refresher-cuda-programming-model/)
> - [NVIDIA technical blog — CUTLASS tiling hierarchy](https://developer.nvidia.com/blog/cutlass-linear-algebra-cuda/)

## 4. GPU → server → multi-node

### 4.1 Device와 8-GPU node

한 GPU에서는 모든 SM이 같은 L2/HBM을 공유하지만, 여러 GPU의 HBM이 자동으로 하나의 memory pool이 되지는 않는다. 각 GPU의 tensor shard와 GPU 간 이동을 framework/NCCL이 관리한다.

**HGX B200**은 8개의 Blackwell SXM GPU를 NVLink 5 및 NVSwitch로 묶는 scale-up platform이다. NVIDIA의 2025 Blackwell datasheet 기준 수치는 다음과 같다.

| 항목 | HGX B200 / B200 표기 |
|---|---|
| GPU 수 | 8 × NVIDIA Blackwell GPU |
| GPU memory | GPU당 180 GB HBM3E, node 합계 1.4 TB |
| HBM bandwidth | GPU당 7.7 TB/s, node 합계 62 TB/s |
| GPU-to-GPU scale-up | NVLink 5, GPU당 1.8 TB/s |
| node NVLink bandwidth | 14.4 TB/s (8 GPU aggregate) |
| Host attachment | PCIe Gen5, datasheet 표기 128 GB/s |
| 격리 | 최대 7-way MIG 표기 |

NVLink/NVSwitch는 GPU-to-GPU **scale-up fabric**이다. PCIe는 CPU/I/O 연결에 중요하지만, HGX 내부 collective의 주 경로를 PCIe라고 가정하지 않는다. NCCL은 `all_reduce`, `all_gather`, `reduce_scatter`를 토폴로지에 맞게 실행한다.

### 4.2 Multi-node scale-out

node를 넘으면 NIC와 InfiniBand/Ethernet fabric을 지난다. distributed training에서는 (1) gradient reduction의 backward overlap, (2) tensor/pipeline/expert parallel의 layer별 critical path, (3) rank를 우선 NVLink domain에 배치했는지, (4) NIC-GPU affinity와 network congestion을 본다.

```text
같은 SM: register/shared-memory 협력
같은 GPU: L2/HBM
같은 node: NVLink/NVSwitch + NCCL scale-up collective
다른 node: NIC + InfiniBand/Ethernet + NCCL scale-out collective
```

통신량이 크고 자주 발생하는 parallel group은 일반적으로 node 안에 우선 배치한다. 단 model shape, sequence length, MoE routing, NIC 수, batch size가 최적점을 바꾼다.

> **Sources**
>
> - [NVIDIA Blackwell datasheet — HGX B200 specifications](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf)
> - [NVIDIA HGX Platform — B200 specifications](https://www.nvidia.com/en-us/data-center/hgx/)
> - [NVIDIA DGX B200 User Guide — hardware overview](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)
> - [NVIDIA NVLink and NVLink Switch](https://www.nvidia.com/en-us/data-center/nvlink/)

## 5. B200 / Blackwell specifics

### 5.1 Two dies, one logical GPU

NVIDIA는 Blackwell GPU를 custom TSMC 4NP process의 **208 billion transistors**, 두 reticle-limited die를 **10 TB/s chip-to-chip interconnect**로 연결한 unified single GPU로 설명한다. framework에는 하나의 device로 보이지만 die 간 연결도 데이터 경로의 일부다. 위 SVG는 이를 위한 원본 개념도이며 실제 floorplan/routing을 복제한 것이 아니다.

### 5.2 Second-Generation Transformer Engine

Blackwell의 **Second-Generation Transformer Engine**은 custom Tensor Core와 새 precision, **micro-tensor scaling**으로 LLM/MoE 학습·inference를 겨냥한다. FP4를 포함한 낮은 precision의 성능·정확도 균형을 다룬다.

- Tensor Core peak FLOPS는 format, sparse/dense 표기, clock, kernel이 그 format을 실제 쓰는지에 따라 달라진다.
- “FP8 training”은 모든 state가 FP8이라는 뜻이 아니다. loss/amax scaling, optimizer state, master weight의 dtype은 framework와 Transformer Engine 정책에 따르므로 설정을 확인한다.
- memory-bound kernel, 작은 GEMM, padding, NVLink/NIC communication이 지배하면 peak FLOPS 향상이 step-time 향상으로 그대로 이어지지 않는다.

### 5.3 Platform 기능과 명칭

| 기능/명칭 | 의미 |
|---|---|
| NVLink 5 + NVSwitch | 8-GPU HGX의 high-bandwidth scale-up 기반 |
| MIG | GPU를 격리 instance로 분할; full-GPU training과 자원/토폴로지가 달라짐 |
| RAS Engine | 하드웨어/소프트웨어 health monitoring과 장애 예측 지원 |
| Confidential Computing / TEE-I/O | model/data 보호 경로; 성능과 운영 제약은 별도 검증 필요 |
| Decompression Engine | 압축 analytics/data path 가속; 일반 DL Tensor Core의 대체물이 아님 |
| B200 | Blackwell Tensor Core GPU |
| HGX B200 | B200 8개를 NVLink/NVSwitch로 묶은 x86 scale-up platform |
| GB200 Superchip | Grace CPU 1개 + Blackwell GPU 2개를 NVLink-C2C로 결합 |
| GB200 NVL72 | Grace CPU 36개 + Blackwell GPU 72개의 rack-scale NVLink domain |

### 5.4 사양 수치의 주의점

초기 발표의 **192 GB HBM3E / 8 TB/s**가 널리 인용되지만, NVIDIA 2025 Blackwell datasheet의 **HGX B200 항목은 180 GB / 7.7 TB/s**다. 이 노트의 표는 후자(최신 공식 datasheet)를 따른다. 구매·capacity planning·benchmark 비교에는 대상 SKU와 문서 발행일을 함께 기록하고 current datasheet를 다시 확인한다.

> **Sources**
>
> - [NVIDIA Blackwell Architecture — two dies and Transformer Engine](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)
> - [NVIDIA Blackwell datasheet — B200/HGX/GB200 specs and notes](https://dam-cdn.nvd.orangelogic.com/AssetLink/y441155802qub41q118b2852i557jem5.pdf)
> - [NVIDIA DGX B200 User Guide — 8-GPU system and NVSwitch](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html)

## 6. Profiling checklist for training

1. **Nsight Systems**로 CPU launch gap, copy, kernel, NCCL collective와 overlap을 먼저 본다.
2. 느린 kernel은 **Nsight Compute**로 Tensor Core utilization, achieved occupancy, memory throughput, L1/L2 hit, warp stall, register/local memory를 본다.
3. single-GPU 병목을 정리한 뒤 multi-GPU/network로 넓힌다.

| 증상 | 먼저 볼 계층 | 확인할 것 |
|---|---|---|
| Tensor Core utilization 낮음, HBM throughput 높음 | HBM/L2/shared memory | coalescing, tile reuse, arithmetic intensity, L2 hit |
| local load/store 많음 | register → local memory | register pressure, spill, unroll/tile size |
| branch efficiency 낮음 | warp/SIMT | divergence, ragged shape, mask 처리 |
| collective 때 GPU가 톱니 모양 idle | NVLink/NIC/NCCL | bucket size, overlap, rank mapping, topology |
| node 추가 시 scaling 급락 | NIC/fabric | network rail, NIC affinity, congestion, algorithm |

재현 가능한 benchmark에는 GPU SKU/board, driver, CUDA, framework, NCCL, precision, sequence length, batch size, parallelism degrees, network, checkpointing, measured window를 적는다. “B200 8장”만으로는 board·HBM·NVLink topology를 알 수 없다.

> **Sources**
>
> - [NVIDIA Nsight Systems documentation](https://docs.nvidia.com/nsight-systems/)
> - [NVIDIA Nsight Compute documentation](https://docs.nvidia.com/nsight-compute/)
> - [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/contents.html)

## 7. Glossary

| 용어 | 설명 |
|---|---|
| CUDA | NVIDIA accelerated computing platform 및 programming model |
| Kernel | GPU에서 실행하는 함수; 한 launch가 grid를 만든다 |
| Grid | 한 kernel launch의 모든 thread block |
| Thread block / CTA | shared memory와 block barrier로 협력하는 thread 묶음 |
| Warp | 32 threads의 hardware scheduling 단위 |
| SIMT | 한 명령을 여러 thread lane에 발행하는 CUDA 모델 |
| SM | block을 수용하고 warp를 실행하는 Streaming Multiprocessor |
| GPC / TPC | SM 위의 NVIDIA GPU 물리 조직 단위 |
| Register spill | register 부족으로 thread 값이 local memory로 밀리는 현상 |
| Shared memory | 같은 block이 공유하는 on-chip scratchpad |
| DSMEM | 같은 block cluster가 접근할 수 있는 distributed shared memory |
| L2 cache | 모든 SM이 공유하는 GPU-wide on-chip cache |
| HBM3E | GPU package 가까이에 연결된 high-bandwidth DRAM |
| Tensor Core | MMA 등 matrix 연산에 특화된 compute unit |
| NVLink / NVSwitch | GPU scale-up interconnect / switch fabric |
| NCCL | multi-GPU·multi-node collective communication library |
| MIG | Multi-Instance GPU; GPU를 격리 instance로 분할 |
| Occupancy | active warp/block 수준의 지표; 목표 자체는 아님 |

## 8. Review questions with answers

### Q1. CUDA block과 SM은 왜 고정 1:1이 아닌가?

**A.** Block은 논리 작업 단위, SM은 scheduler가 선택하는 물리 자원이다. 한 SM은 자원이 허용하면 여러 block을 resident로 두며, block index와 SM ID는 고정 대응하지 않는다.

### Q2. Shared memory가 빠르니 모든 데이터를 넣으면 좋은가?

**A.** 아니다. block당 shared memory가 커지면 resident block/warp가 줄 수 있고 bank conflict, staging copy, barrier 비용도 있다. 여러 warp가 tile을 충분히 재사용할 때 효과적이다.

### Q3. `local memory`는 빠른 on-chip memory인가?

**A.** 아니다. local은 thread-private 주소 공간 의미다. register spill 등의 local memory는 보통 device-memory 경로를 쓰므로 profiler의 local load/store 증가를 경계한다.

### Q4. 8 B200의 1.4 TB HBM은 하나의 자동 memory pool인가?

**A.** 아니다. GPU마다 HBM이 분리되어 있다. NVLink/NVSwitch와 NCCL/framework가 shard와 collective를 관리한다.

### Q5. NVLink가 있으면 multi-node network는 중요하지 않은가?

**A.** 아니다. NVLink는 scale-up에 중요하고, node 간 collective는 NIC와 InfiniBand/Ethernet fabric을 지나므로 network topology·overlap이 large-scale training을 좌우한다.

### Q6. B200의 192 GB/8 TB/s와 180 GB/7.7 TB/s 중 어느 것이 맞는가?

**A.** SKU·발행일을 확인해야 한다. 이 노트는 NVIDIA 2025 datasheet의 HGX B200 표기인 180 GB/7.7 TB/s를 기준으로 하고, 초기 발표 수치와의 차이를 명시했다.

### Q7. Tensor Core peak가 두 배면 step time도 두 배 빨라지는가?

**A.** 아니다. 적절한 format·shape·kernel에 더해 HBM/NVLink/NIC/CPU 병목이 숨겨질 때만 peak에 가까워진다. end-to-end timeline과 kernel counter를 같이 확인한다.
