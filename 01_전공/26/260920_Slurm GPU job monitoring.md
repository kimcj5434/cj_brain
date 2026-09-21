---
tags:
  - slurm
  - gpu
  - monitoring
  - dcgm
  - prometheus
links:
  - "[[260920_GPU architecture]]"
---

# Slurm 배치 잡 GPU 효율 모니터링 설계

> 범위: Slurm 배치 잡이 **실제로 실행된 구간**의 GPU 원격측정치를 DCGM/DCGM Exporter → Prometheus → 맞춤 대시보드로 연결한다. 프로파일러, 애플리케이션 코드, 특정 클라우드 구현은 범위 밖이다.

## 1. 목표와 판정 기준

목표는 노드 전체 GPU 그래프가 아니라, `어느 Slurm 실행(job run)이 어느 GPU UUID를 언제 점유했는가`를 기준으로 GPU 효율을 보여 주는 것이다. 첫 화면에서 운영자와 사용자가 다음을 즉시 판정할 수 있어야 한다.

| 질문 | 첫 화면에서 주는 답 |
|---|---|
| 이 잡의 분석 구간은? | 종료 잡은 `Start → End`, 실행 중 잡은 `Start → now` |
| 할당한 GPU가 실제로 관측됐나? | 할당 수 / 유효 원격측정 UUID 수 / 커버리지 |
| 전반적으로 GPU를 썼나? | 시간 가중 GPU util, SM 활동, 전력, 에너지 |
| GPU 사이에 한쪽만 놀았나? | GPU별 util의 시간별 불균형 플래그와 최악 UUID |
| 메모리·연산·통신 중 무엇이 병목 후보인가? | FB 메모리 mean/max, Tensor/DRAM/PCIe/NVLink 보조 지표 |

**성공 기준**

1. 종료 잡은 Slurm의 실제 `Start`와 `End`를 고정 구간으로 사용한다. 실행 중 잡은 실제 `Start`부터 대시보드 평가 시각 `now`까지 사용한다. 대기 시간, 제출 시간, 예정 시작 시간은 포함하지 않는다.
2. 모든 분석 시계열은 최소 `cluster`, 잡 실행 식별자, `node`, `gpu_uuid`로 되짚을 수 있다.
3. 값이 없으면 0으로 보정하지 않는다. `미관측/지원 안 됨/커버리지 부족`을 숫자 0과 분리한다.
4. GPU 불균형, 원격측정 누락, 할당 대비 관측 GPU 수 불일치를 눈에 띄게 표시한다.

> [!source] 출처 — Slurm 잡 시각과 자원
> - SchedMD [`sacct`의 Start/End 예시](https://slurm.schedmd.com/sacct.html) — 실행 중 잡의 End는 `Unknown`으로 보이며, 구간 절단 옵션도 설명한다.
> - SchedMD [`squeue` StartTime / tres-alloc](https://slurm.schedmd.com/squeue.html) — 실행 중 잡의 실제·예정 시작 시각 및 실행 중 할당 TRES의 의미.

## 2. 전체 아키텍처

```text
 Slurm controller/accounting                   GPU 노드마다
 ┌────────────────────────┐                  ┌─────────────────────────┐
 │ squeue: 실행 중 잡      │                  │ DCGM host engine         │
 │ sacct: 완료 잡·Start/End│                  │ └─ dcgm-exporter :9400   │
 │ GRES/step 할당 정보     │                  │    GPU UUID별 raw metric │
 └──────────┬─────────────┘                  └──────────┬──────────────┘
            │ allocation 이벤트/주기 동기화              │ scrape
            v                                             v
 ┌────────────────────────┐                  ┌─────────────────────────┐
 │ job-GPU attribution     │                  │ Prometheus               │
 │ - node device ↔ UUID    │                  │ - raw DCGM 시계열        │
 │ - job_run interval      │                  │ - assignment 활성 시계열 │
 │ - assignment_active=1   │                  │ - recording/alert rules  │
 └──────────┬─────────────┘                  └──────────┬──────────────┘
            └─────────────── scrape ────────────────────┘
                                                        │
                                                        v
                                    ┌─────────────────────────────────┐
                                    │ 맞춤 잡 대시보드                  │
                                    │ interval로 raw × assignment 조인 │
                                    └─────────────────────────────────┘
```

### 구성요소와 책임

| 구성요소 | 책임 | 저장하지 말아야 할 것 |
|---|---|---|
| DCGM + DCGM Exporter | GPU UUID 엔터티별 raw gauge/counter를 노드에서 노출 | Slurm 잡 의미를 추정한 라벨 |
| Prometheus | 일정 scrape, raw 보존, recording rule·경보 계산 | 잡 ID마다 무한히 늘어나는 사용자/명령 문자열 라벨 |
| attribution/enrichment 서비스 | Slurm의 할당과 노드 GPU inventory를 UUID로 변환하고 활성 구간을 발행 | DCGM 값을 재수집하거나 0으로 대체하는 로직 |
| 대시보드 | 선택한 `job_run_id`의 분석 시각 범위를 설정하고 조인·집계를 표현 | 단일 시점 값으로 완료 잡의 평균을 추정하는 계산 |

### 배포 순서

1. 모든 GPU 노드에서 DCGM Exporter의 `/metrics`를 먼저 정상 scrape한다. Exporter는 선택한 DCGM 필드를 Prometheus 형식으로 노출하며, 설치 전 GPU·드라이버·DCGM 조합의 지원 매트릭스를 확인해야 한다.
2. Prometheus scrape 설정에서 안정적인 `cluster` 외부 라벨과 `node` 라벨을 붙인다. Exporter 자체 GPU 라벨은 기본적으로 `UUID`일 수 있고 구 이름 호환 모드에서는 `uuid`일 수 있으므로, **scrape relabel 또는 recording rule에서 한 이름 `gpu_uuid`로 정규화**한다.
3. attribution 서비스는 Slurm의 실행 중 잡을 빠르게 동기화하고, 종료 뒤에는 `sacct`로 Start/End/최종 상태를 확정한다. 재시작·requeue·resize는 같은 JobID만으로 합치지 않는다.
4. 서비스는 GPU마다 `jobgpu_gpu_assignment_active=1`을 그 잡의 `[start,end)` 동안만 내보낸다. Prometheus는 이 활성 시계열과 raw DCGM 시계열을 같은 평가 시각에 조인한다.

> [!source] 출처 — Exporter의 경계와 라벨
> - NVIDIA [DCGM Exporter Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html) — GPU 엔터티 라벨, `UUID`/`uuid` 호환 선택, `hpc_job` 라벨, 지원되지 않는 필드의 비방출 조건.
> - NVIDIA [Install DCGM Exporter](https://docs.nvidia.com/datacenter/dcgm/latest/installation/install-dcgm-exporter.html) — 노드당 exporter, `/metrics` 검증, exporter–DCGM의 짝지어진 버전 요구사항.

## 3. 잡 → GPU UUID 귀속(enrichment) 설계

### 3.1 정규 키와 최소 라벨 계약

잡 하나의 안정 키는 아래처럼 만든다.

```text
job_run_id = cluster + "/" + SLUID
fallback   = cluster + "/" + JobIDRaw + "/" + submit_epoch
```

- `SLUID`가 있으면 우선한다. SchedMD는 재queue/restart/resize 때 JobID와 달리 실행을 구분하는 식별자라고 설명한다.
- 지원 Slurm 버전·API에서 SLUID를 읽지 못하면 `JobIDRaw + 제출 시각`으로 fallback하고, 레코드에 `identity_quality="fallback"`을 남긴다. array task와 job step은 `JobIDRaw`, `array_task_id`, `step_id`를 별도 필드로 보존한다.
- 메트릭 조인에 반드시 쓰는 라벨은 `cluster`, `job_run_id`, `node`, `gpu_uuid`다. 사람이 읽는 `job_name`, 사용자명, 전체 command line은 고카디널리티·개인정보 위험 때문에 **Prometheus 라벨이 아닌 대시보드 조회 메타데이터**로 둔다.

권장 enrichment 메트릭 계약(이 이름들은 DCGM Exporter 이름이 아니라 이 설계의 custom collector 계약이다):

```text
jobgpu_gpu_assignment_active{
  cluster, job_run_id, job_id_raw, node, gpu_uuid,
  allocation_source, identity_quality
} 1|0

jobgpu_job_window_start_seconds{cluster,job_run_id} <unix seconds>
jobgpu_job_window_end_seconds{cluster,job_run_id} <unix seconds>  # 실행 중이면 미발행
jobgpu_job_allocated_gpu_count{cluster,job_run_id} <count>
jobgpu_assignment_resolution_status{cluster,job_run_id,node,status} 1
```

`active`는 잡의 실제 실행 시간에만 1이어야 한다. 종료 후 즉시 삭제하지 말고 Prometheus 보존 기간 동안 시간축에서 재평가할 수 있도록 0/상태 전환을 남긴다. 단, 한 GPU가 다음 잡에 재할당되면 각 잡의 `job_run_id`가 다른 별도 시계열이므로, 대시보드는 반드시 선택한 잡과 분석 구간으로 제한한다.

### 3.2 귀속 알고리즘

1. **잡 생명주기 획득:** 실행 중에는 `squeue` 또는 Slurm API에서 state, 실제 start, node list, allocated TRES를 수집한다. 종료·실패·취소 후에는 `sacct`에서 `Start`, `End`, `State`, `AllocTRES`, `NodeList`, `SLUID`를 확정한다.
2. **노드 단위 할당 해석:** job allocation만 보지 말고 job step의 GPU binding도 수집한다. Slurm이 노드에서 설정한 `CUDA_VISIBLE_DEVICES`는 job step별 장치 접근 범위를 나타내며, cgroup 안의 번호는 Prolog/Epilog의 host 번호와 달라질 수 있다. 따라서 컨테이너 안의 `0,1`을 물리 GPU 0,1로 곧바로 해석하지 않는다.
3. **물리 장치 → UUID 변환:** 각 노드의 Slurm GRES `File=/dev/nvidiaN`/NVML inventory와 같은 노드의 DCGM exporter GPU UUID를 대응시킨다. 변환 결과는 `(cluster,node,physical device,uuid,observed_at)`로 기록하고, node 재부팅·MIG 재구성·UUID 불일치 때 갱신한다.
4. **원자적 mapping 갱신:** allocation 시작 전 또는 시작과 동시에 `(job_run_id,node,gpu_uuid,start)`를 발행하고, 종료 이벤트가 늦어져도 last-known end를 `sacct`로 보정한다. mapping 생성 실패 시 `status="unresolved"`을 발행하며, raw GPU 값을 다른 잡에 귀속하지 않는다.
5. **시간축 조인:** 대시보드/recording rule은 raw metric과 `jobgpu_gpu_assignment_active == 1`을 `on(cluster,node,gpu_uuid)`로 조인한다. `gpu` 인덱스는 재부팅·MIG·장치 순서 변경에 취약하므로 조인 키로 쓰지 않는다.

### 3.3 Exporter의 HPC mapping을 사용할 때

DCGM Exporter에는 scheduler가 만든 GPU→job mapping 파일을 읽는 `--hpc-job-mapping-dir` 옵션과, 성공 시 추가되는 `hpc_job` 라벨이 있다. 이를 이용할 수 있으면 raw DCGM 표본에 잡 라벨이 함께 저장되는 장점이 있다. 다만 다음을 반드시 별도 검증한다.

- `hpc_job`은 exporter가 문서화한 라벨 이름일 뿐, 이 설계의 `job_run_id`, cluster, node, start/end를 자동 생성하지 않는다.
- mapping 파일 형식·수명·다중 job/MIG 동작은 **도입할 exporter 릴리스의 명령 참조 및 실제 `/metrics`**로 승인 시험한다. 알 수 없는 exporter 내부 파일명을 가정하지 않는다.
- 이 기능을 쓰더라도 Slurm accounting으로 분석 구간과 할당 수를 확정하고, UUID 기반 `assignment_active`를 유지한다. 이것이 종료 잡 재조회와 coverage 계산의 기준이다.

> [!source] 출처 — Slurm GRES와 HPC mapping
> - SchedMD [GRES Scheduling](https://slurm.schedmd.com/gres.html) — `CUDA_VISIBLE_DEVICES`의 job/Prolog/Epilog 차이, `AutoDetect=nvml`, GPU accounting 및 MIG 제약.
> - NVIDIA [`dcgm-exporter` command reference](https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgm-exporter.html) — `--hpc-job-mapping-dir`는 scheduler-created mapping file을 읽으며, 확정된 exporter contract를 명시한다.
> - SchedMD [`sacct` field reference](https://slurm.schedmd.com/sacct.html) — `AllocTRES`, `NodeList`, `Start/End`, `SLUID`의 조회 가능성과 SLUID의 실행 구분 의미.

## 4. 수집 메트릭과 타입

DCGM field 이름은 선택한 collector CSV/YAML과 DCGM/driver/GPU가 모두 지원할 때만 `/metrics`에 나타난다. 아래 이름은 현재 NVIDIA 문서의 configured/canonical field 기준이다. 이전 exporter의 legacy 이름, 새 base-unit 이름, MIG 엔터티의 지원 범위가 다를 수 있으므로 **대시보드 작성 전에 각 대상 노드의 effective `/metrics`와 HELP/TYPE를 inventory로 저장**한다.

| 목적 | DCGM field 예 | Prometheus 타입 | 단위·해석 | 잡 요약 |
|---|---|---|---|---|
| GPU utilization | `DCGM_FI_DEV_GPU_UTIL` | gauge | %; 제품별 sample period가 다를 수 있음 | 시간가중 mean, GPU별 p95/최저 |
| FB 메모리 | `DCGM_FI_DEV_FB_USED` | gauge | MiB/문서 field 참조의 MB 표기를 runtime HELP로 검증 | 시간가중 mean, interval max |
| 전력 | `DCGM_FI_DEV_POWER_USAGE` | gauge | W | 시간가중 mean, max |
| 에너지 | `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION` 또는 `DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL` | counter | 전자는 누적 mJ, 후자는 누적 J; runtime HELP로 확인 | 구간 `increase`를 J/Wh로 변환 |
| SM 활동 | `DCGM_FI_PROF_SM_ACTIVE` | gauge | 활성 warp가 있는 SM cycle의 ratio | 시간가중 mean |
| Tensor Core 활동 | `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` 또는 canonical `DCGM_FI_PROF_TENSOR_UTIL_RATIO` | gauge | 선택한 field가 정의하는 tensor-pipe active ratio; runtime HELP로 확정 | 시간가중 mean |
| DRAM 활동 | `DCGM_FI_PROF_DRAM_ACTIVE` | gauge | 메모리 interface 송수신 cycle ratio | 시간가중 mean |
| PCIe | `DCGM_FI_PROF_PCIE_TX_BYTES`, `...RX_BYTES` | gauge | 문서상 B/s rate | 시간가중 mean B/s, TX/RX 분리 |
| PCIe 누적형(선택) | `...PCIE_TX_BYTES_TOTAL`, `...RX_BYTES_TOTAL` | counter | bytes | `increase`/구간 rate |
| NVLink | 예: `DCGM_FI_DEV_NVLINK_BANDWIDTH_TOTAL` | gauge 예시는 aggregate MB/s; 다른 field는 타입 확인 | canonical throughput·per-link·방향별 field와 집계 범위가 모델/버전에 따라 다름 | field 단위에 맞는 평균 또는 increase, 없으면 N/A |

### gauge, counter, rate를 섞지 않는 규칙

- **gauge:** 순간 상태다. util, FB used, power, SM/Tensor/DRAM ratio, B/s 형태의 PCIe rate는 `avg_over_time` 또는 시간 가중 적분으로 평균한다. `rate(gauge[..])`를 throughput이라고 해석하지 않는다.
- **counter:** 단조 증가 누적값이다. total energy, byte total, error/violation time은 `increase(counter[window])` 또는 `rate(counter[window])`로 계산하며, reset을 고려한다. raw counter의 마지막 값이나 `avg_over_time(counter)`는 잡 에너지가 아니다.
- **rate:** counter에서 파생한 단위 시간당 변화량이다. 이미 B/s로 노출된 profiling gauge는 다시 `rate()`하지 않는다. counter 바이트라면 `rate()`가 B/s다.
- **ratio vs percent:** profiling 활동 field는 ratio로 제공되는 경우가 있으므로 화면에서 `%`로 표시할 때만 `×100`한다. `GPU_UTIL`의 legacy configured field는 %일 수 있으므로 같은 변환을 자동 적용하지 않는다.

> [!source] 출처 — 필드 뜻, 타입, 단위
> - NVIDIA [DCGM Field Identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html) — board power W, total energy mJ, FB used, field별 canonical 의미.
> - NVIDIA [DCGM Exporter Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html) — collector의 `counter/gauge/untyped/label` 계약, default/optional profiling fields와 raw endpoint 검증 원칙.
> - NVIDIA [DCP collector preset](https://github.com/NVIDIA/dcgm-exporter/blob/main/etc/dcp-metrics-included.csv) — GPU util %, FB 메모리, profiling ratio, PCIe B/s 및 누적 field의 현재 예시.

## 5. 시간 구간, 계산식, 데이터 품질

### 5.1 분석 구간

잡 (j)의 구간은 다음으로 고정한다.

\[
T_j=[s_j,e_j),\quad
e_j=\begin{cases}
\text{Slurm End} & \text{terminal state}\\
\text{dashboard evaluation time (now)} & \text{running}
\end{cases}
\]

- `s_j`는 Slurm 실제 Start다. allocation event가 start보다 조금 일찍 생겨도 대시보드 계산은 `s_j` 이전 표본을 포함하지 않는다.
- `e_j ≤ s_j`, start가 null, node/UUID mapping이 unresolved이면 요약을 생성하지 않고 상태 오류를 보여 준다.
- 대시보드는 time picker를 (T_j)에 맞추며, 사용자가 더 넓은 창을 선택해도 query에 (T_j) 필터를 보존한다.

### 5.2 시간 가중 평균과 max

불규칙 scrape 또는 중간 누락에서 단순 표본 평균은 왜곡된다. GPU (g)의 유효 gauge 표본을 구간별 상수값 (x_k), 다음 표본까지 지속 시간 \(\Delta t_k\)로 간주하면:

\[
\bar{x}_{g,j}=\frac{\sum_k x_k\Delta t_k}{\sum_k\Delta t_k},\qquad
x^{max}_{g,j}=\max_k x_k
\]

잡 전체 평균은 GPU별 평균의 산술 평균이 아니라 유효 시간으로 다시 가중한다. 정규 15초 scrape이고 coverage가 충분할 때 `avg_over_time`은 실용적 근사다. 간격이 달라지거나 결측이 크면 query backend/recording pipeline이 timestamp 차이로 적분해야 하며, `avg_over_time`만으로 “시간 가중”이라고 부르지 않는다.

에너지 counter (E)는 GPU별로 계산한다. 아래 식은 **mJ 단위인** `DCGM_FI_DEV_TOTAL_ENERGY_CONSUMPTION`에만 적용한다:

\[
E_{g,j}^{J}=\frac{\operatorname{increase}(E_g[T_j])}{1000},\qquad
E_{j}^{Wh}=\frac{\sum_gE_{g,j}^{J}}{3600}
\]

counter reset, driver reload, exporter 재시작, 구간 경계의 첫 표본 부재는 `increase` 외삽 오차를 만들 수 있다. raw counter가 감소하거나 간격이 너무 짧으면 해당 GPU의 에너지 상태를 `partial`로 표시한다.

`DCGM_FI_DEV_GPU_ENERGY_JOULES_TOTAL`처럼 이미 J 단위인 counter는 `/1000` 없이 `increase` 결과를 그대로 사용한다. 어떤 field를 선택하든 배포된 exporter의 `HELP`와 `TYPE`을 저장해 단위 변화를 검증한다.

### 5.3 커버리지와 관측 GPU 수

각 GPU·필드의 coverage는 다음처럼 평가한다.

\[
C_{g,m}=\frac{\sum_{\text{valid }k}\Delta t_k}{e_j-s_j}
\]

`valid`는 값이 존재하고 DCGM blank/sentinel가 아니며, 해당 시각에 assignment가 active인 표본이다. 고정 scrape 환경의 빠른 근사는 `valid sample count / expected sample count`이며, expected는 `duration / scrape_interval`이다.

| 상태 | 기준(초기값, 운영 중 조정) | 화면 동작 |
|---|---:|---|
| 정상 | 핵심 GPU util 및 FB used coverage ≥ 0.90 | 정상 색상 |
| 경고 | 0.70 이상 0.90 미만, 또는 profiling field만 부족 | `coverage warning`, 평균 옆에 % |
| 신뢰 불가 | 핵심 field < 0.70 또는 0 | 평균/불균형을 `불충분`으로 표시, 0으로 표시 금지 |

`allocated_gpu_count`는 Slurm `AllocTRES`/step binding에서 얻은 수이고, `observed_gpu_count`는 (T_j)에서 **핵심 raw field가 한 번 이상 유효하고 assignment가 1인 고유 `gpu_uuid` 수**다. 두 수가 다르면 다음 우선순위로 진단한다: mapping 해석 실패 → exporter scrape 실패 → profile field 미지원 → 실제 step이 일부 GPU만 사용 → Slurm GRES/MIG 구성 변경.

### 5.4 GPU 불균형 플래그

각 시각 (t)에서 관측 GPU들의 GPU util 평균 \(\mu_t\), 표준편차 \(\sigma_t\)로

\[
CV_t=\frac{\sigma_t}{\max(\mu_t,\epsilon)}
\]

를 구한다. 기본 정책은 `mean util ≥ 10%`인 표본 중 `CV_t > 0.30`인 시간이 20% 이상이고 핵심 coverage ≥ 90%이면 `imbalance=warning`이다. 또한 GPU별 시간가중 util의 `max - min ≥ 20 percentage points`를 보조 조건으로 제시한다. \(\mu_t\)가 거의 0인 idle 구간은 CV가 폭주하므로 불균형 판정에서 제외하지만, 저활용 판정에는 포함한다. 임계값은 모델·교육·추론 등 워크로드별 기준선이 쌓인 뒤 조정한다.

> [!source] 출처 — Slurm 측 GPU accounting의 보조 검증
> - SchedMD [GRES accounting](https://slurm.schedmd.com/gres.html) — `AccountingStorageTRES=gres/gpu`와 `AutoDetect=nvml`에서 gpumem/gpuutil TRES를 수집하며, MIG에서는 NVML util 제한으로 제공하지 않는다고 명시한다. 이는 DCGM 관측의 대체물이 아니라 allocation/종료 후 sanity check다.

## 6. 개념 PromQL 예시

아래는 **개념식**이다. `gpu_uuid` 정규화, `$job`, `$__range`, `$__interval`, recording rule 이름은 실제 Prometheus label/schema에 맞게 치환한다. `$__range`는 대시보드가 앞 절의 (T_j)로 맞춘 범위여야 한다.

```promql
# 선택 잡에 귀속된 GPU util raw series.
# metric 이름은 해당 노드 /metrics에서 실제 방출된 이름을 쓴다.
DCGM_FI_DEV_GPU_UTIL
  and on (cluster, node, gpu_uuid)
  (jobgpu_gpu_assignment_active{cluster="$cluster", job_run_id="$job"} == 1)
```

```promql
# 일정 scrape·충분 coverage일 때의 GPU별 util 표본 평균 근사.
avg by (gpu_uuid) (
  avg_over_time((
    DCGM_FI_DEV_GPU_UTIL
      and on (cluster, node, gpu_uuid)
      (jobgpu_gpu_assignment_active{job_run_id="$job"} == 1)
  )[$__range:$__interval])
)
```

```promql
# job 전체 FB used mean / max. 첫 식은 표본 평균 근사, 둘째는 실제 관측 max.
avg(avg_over_time((jobgpu_assigned_fb_used_mib{job_run_id="$job"})[$__range]))
max(max_over_time(jobgpu_assigned_fb_used_mib{job_run_id="$job"}[$__range]))
```

`jobgpu_assigned_fb_used_mib` 같은 이름은 raw metric×active mapping을 미리 recording rule로 만든 **custom derived series**일 때만 사용한다. raw exporter가 그런 이름을 제공한다고 가정하지 않는다.

```promql
# GPU별 잡 구간 에너지 J: attribution이 끝난 mJ counter를 차분.
sum by (gpu_uuid) (
  increase(jobgpu_assigned_energy_mj_total{
    job_run_id="$job"
  }[$__range]) / 1000
)
```

`jobgpu_assigned_energy_mj_total`은 assignment를 시간축에서 적용한 custom derived series다. raw exporter가 이 이름이나 job label을 제공한다고 가정하지 않는다. 종료 시점의 단순 `last - first`를 별 GPU counter에 적용하면 재할당 잡의 에너지가 섞일 수 있다. J 단위 derived counter를 채택했다면 식의 `/1000`을 제거한다.

```promql
# 바이트 counter가 실제로 노출된 경우 PCIe TX B/s.
sum by (gpu_uuid) (
  rate(DCGM_FI_PROF_PCIE_TX_BYTES_TOTAL[$__interval])
)

# 이미 B/s gauge로 노출된 PCIe TX는 rate()하지 않고 평균한다.
avg_over_time(DCGM_FI_PROF_PCIE_TX_BYTES[$__range])
```

```promql
# 관측 GPU 수(개념): 선택 interval에서 유효 util이 있었던 UUID 수.
count(
  max_over_time(jobgpu_assigned_gpu_util_percent{job_run_id="$job"}[$__range])
)

# 할당 수와 비교할 값.
max(jobgpu_job_allocated_gpu_count{job_run_id="$job"})
```

실제 time-weighted 평균·coverage·CV는 PromQL만으로 억지로 한 줄에 만들지 말고, (a) 일정 scrape + coverage gate가 성립할 때 recording rule, 또는 (b) timestamp 간격을 적분하는 summary worker 중 하나로 명확히 구현한다. 전자를 선택하면 계산이 재현 가능하고, 후자를 선택하면 불규칙 scrape에서도 정확해진다.

> [!source] 출처 — PromQL range 함수
> - Prometheus [Query functions](https://prometheus.io/docs/prometheus/latest/querying/functions/) — `avg_over_time`, `max_over_time`, `increase`, `rate`의 공식 의미와 range-vector 처리 규칙.

## 7. 대시보드 와이어프레임

```text
┌──────────────────────────────── Job GPU Efficiency ────────────────────────────────┐
│ Cluster [c1]  Job run [c1/SLUID]  State [RUNNING]  Interval [Start ───── now]       │
│ Allocated 8 │ Observed 7 ⚠ │ Core coverage 83% ⚠ │ Imbalance WARNING ⚠             │
├────────────┬─────────────┬─────────────┬──────────┬───────────┬─────────────────────┤
│ GPU util   │ FB mean/max │ Power mean  │ Energy   │ SM active │ Tensor / DRAM       │
│ 62.4 %     │ 31.2/71 GiB │ 412 W       │ 4.8 kWh  │ 58.1 %    │ 31.7% / 74.0%       │
├─────────────────────────────────────────────────────────────────────────────────────┤
│ GPU util by UUID (time series; 동일 y-axis, gap은 gap으로 표시)                     │
├──────────────────────────────┬──────────────────────────────────────────────────────┤
│ GPU별 비교 table              │ Resource/communication time series                  │
│ UUID | node | util | FB | W   │ FB used, power, SM/tensor/DRAM, PCIe TX/RX, NVLink  │
│ ...  | ...  | ...  |... |...  │ (field 미지원은 N/A와 coverage 표시)               │
├──────────────────────────────┴──────────────────────────────────────────────────────┤
│ Diagnostics: coverage by metric · allocated-vs-observed · imbalance timeline          │
│ Job metadata: JobIDRaw, SLUID, partition, Start/End, nodes, allocation source         │
└─────────────────────────────────────────────────────────────────────────────────────┘
```

**첫 행 규칙**

- 평균 카드는 모두 `T_j` 시간 가중 평균(또는 coverage 통과한 fixed-scrape 근사)이며, 카드에 unit과 coverage badge를 함께 보인다.
- FB는 mean과 max를 함께 표시한다. 전력은 mean과 interval peak, 에너지는 GPU별 합계 Wh/kWh를 표시한다.
- `Allocated ≠ Observed`, 핵심 coverage 경고, imbalance 경고는 카드보다 앞에 고정한다.
- profiling/통신 field가 없을 때 빈 그래프를 0으로 그리지 말고 `N/A — field unavailable`과 검증 시각을 보인다.

## 8. 증상 → 다음 확인 → 일반 조치

| 증상 | 가능한 원인(확정 아님) | 다음 확인 메트릭/데이터 | 일반 조치 |
|---|---|---|---|
| 전체 GPU util 낮고 SM도 낮음 | CPU·입출력·동기화 대기, 잡이 아직 준비 단계 | GPU util, SM active, power, PCIe/NVLink rate, 시간대별 변화 | 저활용 구간을 먼저 분리해 scheduler 자원 요청·입출력 경로·단계 배치를 검토 |
| GPU util 낮지만 FB max 높음 | 메모리는 확보했지만 연산이 지속되지 않음 | FB used mean/max, SM active, power | 메모리 점유와 compute 활성 구간을 분리해 잡 구성/자원 크기를 재검토 |
| SM 높고 Tensor 낮음 | Tensor pipe를 주로 쓰지 않는 연산이거나 field 미지원 | Tensor availability/coverage, FP/SM 관련 field(선택), GPU util | Tensor 지표를 효율의 필수 조건으로 판단하지 말고 워크로드 기준선과 비교 |
| DRAM active 높고 SM·Tensor 상대적으로 낮음 | 메모리 대역폭 의존 후보 | DRAM active, FB, power, PCIe/NVLink | 반복되는 패턴인지 여러 정상 잡과 비교한 뒤 데이터 이동·배치 전략을 일반적으로 검토 |
| GPU별 util 차이가 큼 | rank/step 분배 불균등, 일부 GPU mapping 오류, 조기 종료 | UUID별 util·power·FB, assignment_active, step binding | mapping/step 할당을 먼저 검증하고, 사실이면 작업 분할·자원 요청을 재검토 |
| Allocated 8, observed 7 | UUID 해석 실패, exporter 누락, MIG/노드 변화, 실제 step 미사용 | resolution status, target up, UUID inventory, Slurm AllocTRES | 결측 GPU를 0 사용으로 결론내리지 말고 attribution 및 scrape 실패를 복구 |
| 에너지 값 급락/음수/비정상 | driver reload·counter reset·창 경계 표본 부족 | raw energy counter reset, exporter/driver 이벤트 | 해당 구간을 partial로 표기하고 reset 뒤 연속 구간만 재계산 |
| PCIe/NVLink가 0 또는 없음 | 실제 유휴, field 미지원, collector 미선택, coverage 부족 | `/metrics` HELP/TYPE, field availability, coverage | 0과 N/A를 분리; 지원되는 field를 검증한 뒤 collector를 갱신 |
| 대시보드에서 모든 완료 잡이 비슷한 값 | job interval 또는 time-axis join이 빠졌을 수 있음 | Start/End, active mapping의 historical samples, query inspector | 우선 query가 `job_run_id`와 `[Start,End)` 모두 제한하는지 검증 |

## 9. Profiling, MIG, B200, 버전 검증의 주의점

1. `DCGM_FI_PROF_*`는 일반 device gauge와 다르다. Exporter는 시작 때 GPU 0을 기준으로 지원 profiling metric group을 조회하고, 지원되지 않는 row를 건너뛴다. 따라서 한 노드에서 보였다고 모든 노드/모델에서 보인다고 가정하지 않는다.
2. NVIDIA 문서는 Ampere 및 이전 세대에서 일부 profiling metric group이 같은 하드웨어 자원을 써서 동시 관측 불가할 수 있다고 설명한다. Hopper 및 이후 세대의 GPM은 그룹을 동시에 관측할 수 있다고 설명하지만, 실제 사용 가능 field와 정확도는 GPU group·driver·DCGM 버전에서 다시 확인한다. multiplex가 필요한 세대에서는 각 field의 coverage를 별도로 보여 주고, 동시에 정확한 값처럼 하나의 efficiency score로 합치지 않는다.
3. DCGM profiling이 pause되면 BLANK 값이 저장된다. 이 설계는 BLANK를 0으로 채우지 않고 coverage 결측으로 센다.
4. MIG에서는 exporter entity가 full GPU, GPU instance 또는 둘 다일 수 있고 `GPU_I_PROFILE`, `GPU_I_ID` 같은 라벨이 추가된다. Slurm도 NVML util 제약 때문에 MIG `gpumem/gpuutil` accounting을 제공하지 않는다. 따라서 MIG 도입 시 귀속 키를 `gpu_uuid`만으로 충분하다고 단정하지 말고, `GPU instance/compute instance` 식별자를 포함하는 별도 schema 승인 시험을 한다.
5. B200은 DCGM 4.3.0 release notes에서 generic support가 추가된 모델이다. 그러나 “지원”은 이 대시보드의 모든 field/단위/동시 수집을 보장하지 않는다. B200 rollout은 아래 validation matrix를 통과한 version tuple에만 허용한다.

| 검증 항목 | 통과 조건 |
|---|---|
| GPU/driver/DCGM/exporter tuple | NVIDIA 지원 매트릭스 안이며 exporter–DCGM은 release가 짝지어진 조합 |
| exporter runtime | `dcgm-exporter --version`, `/metrics`, Prometheus target `up`을 노드별로 기록 |
| labels | `cluster,node,gpu_uuid` 정규화 후 UUID가 inventory와 1:1 대응 |
| 필드 | 각 필수 field의 HELP/TYPE/unit, nonblank coverage, entity scope 확인 |
| profiling | `dcgmi profile`/공식 capability API 결과와 exporter가 실제 방출한 field를 비교 |
| 통신 | PCIe/NVLink field가 존재하면 direction·rate/counter·link scope를 문서와 runtime으로 확인; 없으면 N/A 승인 |
| job attribution | 단일/다중 노드, multi-GPU, requeue, array, 종료 후 조회, MIG(해당 시) 테스트 |

> [!source] 출처 — 지원성과 profiling 제약
> - NVIDIA [DCGM Profiling API](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-api/dcgm-api-profiling.html) — 지원 불가 반환, Ampere 이전 group 경합, Hopper 이후 GPM 동시 관측, pause 시 BLANK 동작.
> - NVIDIA [DCGM Exporter runtime considerations](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html) — profiling row skip, MIG entity 선택, paired version 외 조합의 미지원.
> - NVIDIA [DCGM release notes](https://docs.nvidia.com/datacenter/dcgm/latest/release-notes/changelog.html) — DCGM 4.3.0의 B200 generic support 추가.
> - NVIDIA [Exporter release notes](https://docs.nvidia.com/datacenter/dcgm/latest/release-notes/dcgm-exporter.html) — release tag의 DCGM–Exporter version pairing 의미.

## 10. 구현·운영 체크리스트

- [ ] Slurm에서 `squeue` 실행 중 metadata와 `sacct` 완료 metadata를 읽을 권한·연결 방식을 확정한다.
- [ ] 각 노드의 GRES device file, NVML/DCGM UUID, exporter label을 대조하여 inventory mapping을 만든다.
- [ ] `cluster`와 `node`가 모든 raw DCGM 및 custom mapping 시계열에 같은 정규형으로 존재하는지 검증한다.
- [ ] 15초 등 명시한 scrape 간격, Prometheus retention, mapping series 보존 정책을 문서화한다.
- [ ] 필수 device fields(GPU util, FB used, power, energy)와 profiling/통신 선택 fields를 별 collector 설정으로 관리한다.
- [ ] fixed scrape 근사와 timestamp 적분 중 평균 계산 방식을 하나로 확정하고, coverage gate를 코드·문서·UI에 동일하게 적용한다.
- [ ] allocation/관측 count, mapping resolution, scrape target `up`, field availability를 별도 경보로 둔다.
- [ ] 단일 GPU, 다중 GPU, 다중 노드, 실행 중, 정상 종료, 실패 종료, requeue, node 장애, MIG(사용 시), driver reset을 acceptance test로 실행한다.
- [ ] 비밀값·command line·사용자 식별 정보는 Prometheus label로 내보내지 않는다.

## 11. 용어집

| 용어 | 뜻 |
|---|---|
| DCGM | NVIDIA Data Center GPU Manager. 데이터센터 GPU의 관측·관리·검증·통합 기능을 제공한다. |
| DCGM Exporter | 선택된 DCGM field를 Prometheus exposition format으로 노출하는 노드 exporter. |
| raw metric | exporter가 GPU 엔터티에서 직접 수집해 낸, Slurm 잡 라벨을 아직 조인하지 않은 시계열. |
| attribution | Slurm 잡 할당을 node/GPU UUID와 시간 구간으로 해석해 raw metric의 소유 잡을 결정하는 과정. |
| job run | 재queue/resize를 포함해 JobID 하나만으로는 구분되지 않을 수 있는 한 번의 실행 인스턴스. |
| `SLUID` | Slurm accounting에서 requeue/restart/resize마다 구분되는 실행 식별자. |
| TRES | Slurm의 trackable resource. GPU GRES, CPU, memory 등을 포함한다. |
| GRES | Slurm의 generic resource. 여기서는 GPU를 뜻하는 `gres/gpu`가 핵심이다. |
| gauge | 순간값. 평균·최대는 시간축의 표본/지속시간을 고려해 집계한다. |
| counter | 누적 단조 증가값. 구간 사용량은 `increase`, 단위 시간 사용량은 `rate`로 계산한다. |
| coverage | 분석 구간에서 유효 원격측정이 차지한 시간 비율. 값 0과 결측을 구별하는 지표. |
| SM active | SM에 적어도 하나의 warp가 배정된 cycle의 비율로, GPU util과 다른 profiling 관점이다. |
| Tensor active | Tensor/HMMA pipe가 active인 cycle 비율. 모든 연산의 필수 성능 지표는 아니다. |
| MIG | 하나의 물리 GPU를 독립된 GPU instance로 나누는 NVIDIA 기능. full GPU UUID만으로는 귀속이 불충분할 수 있다. |

## 12. 검토 Q&A

**Q. Slurm의 `gres/gpuutil`만으로 대시보드를 만들 수 있나?**  
A. 종료 후 sanity check에는 유용하지만, node·UUID·통신·전력·profiling 시계열과 coverage를 갖춘 잡 대시보드의 대체물은 아니다. 또한 SchedMD 문서상 MIG에서는 gpumem/gpuutil accounting이 제공되지 않는다.

**Q. 왜 GPU index가 아니라 UUID를 조인 키로 쓰나?**  
A. index는 node 로컬 순서이며 재부팅, 장치 변경, MIG 구성에서 해석이 달라질 수 있다. UUID는 exporter의 GPU entity label로 제공되므로 node와 함께 안정적인 관측 키가 된다.

**Q. profiling field가 보이지 않으면 GPU가 0%였다는 뜻인가?**  
A. 아니다. collector 미선택, GPU/driver/DCGM 미지원, 권한, profiling group 제약, pause로 인한 BLANK일 수 있다. `N/A`와 coverage를 보여야 한다.

**Q. 완료 잡의 평균을 현재 exporter 값으로 계산해도 되나?**  
A. 안 된다. 종료 잡은 Start→End 범위의 historic raw samples와 그 시각의 assignment mapping을 사용해야 한다. 현재 GPU는 다른 잡에 재할당됐을 수 있다.

**Q. `avg_over_time`이면 항상 시간 가중 평균인가?**  
A. 아니다. 규칙적인 scrape와 작은 결측일 때만 근사로 쓸 수 있다. 불규칙 간격/결측에서는 timestamp 간격을 가중치로 적분하고 coverage를 함께 공개해야 한다.

**Q. NVLink metric 이름을 대시보드에 고정해도 되나?**  
A. 고정하지 않는다. NVLink는 field/entity/link scope가 DCGM·GPU·exporter release에 따라 다를 수 있다. 선택한 tuple의 `/metrics` HELP/TYPE과 공식 field 문서로 승인한 field만 표시한다.

---

## 참고 자료

- NVIDIA: [DCGM Documentation](https://docs.nvidia.com/datacenter/dcgm/latest/)
- NVIDIA: [DCGM Exporter Metrics](https://docs.nvidia.com/datacenter/dcgm/latest/reference/dcgm-exporter-metrics.html)
- NVIDIA: [DCGM Field Identifiers](https://docs.nvidia.com/datacenter/dcgm/latest/dcgm-api/dcgm-api-field-ids.html)
- NVIDIA: [dcgm-exporter command reference](https://docs.nvidia.com/datacenter/dcgm/latest/reference/command-line-reference/dcgm-exporter.html)
- SchedMD: [Generic Resource (GRES) Scheduling](https://slurm.schedmd.com/gres.html)
- SchedMD: [`sacct`](https://slurm.schedmd.com/sacct.html)
