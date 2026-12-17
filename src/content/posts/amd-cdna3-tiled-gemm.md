---
title: AMD CDNA3 如何执行 Tiled GEMM
pubDatetime: 2026-12-16T11:27:51+08:00
author: guoenhui-tora
description: 以 AMD Instinct MI325X 为例，沿着 Tiled GEMM 的执行路径，从 GPU 如何调度 Workgroup 讲到单个 CU 如何执行 MFMA 指令，并解释驻留率、分块调优和性能计数器。
ogImage: ../../assets/images/astropaper-og.jpg
tags:
  - gpu
  - amd
  - gemm
timezone: Asia/Shanghai
hideEditPost: true
---

把一个矩阵乘法交给 GPU，整张卡怎样分工？一次乘加用到的数据，又是怎样从显存送到寄存器的？本文以 **AMD Instinct MI325X**（CDNA3 架构）为例，通过一个完整的 Tiled GEMM 算例，把 HIP 编程模型和硬件执行过程对应起来。

为了看清数据搬运和计算的关系，本文略去缓存内部机制以及取指、译码等细节。文中的分块、调度示意和资源估算都针对这个例子。

- **第 1–2 节**从矩阵分块出发，介绍 GPU 如何调度 Workgroup、单个 CU 如何执行指令，以及这些硬件机制与 HIP 编程模型的关系。
- **第 3 节**回到这个矩阵乘法，从 Grid 一路追踪到单条矩阵乘加（`MFMA`）指令。
- **第 4 节**讨论驻留率（Occupancy）、Tile 调优、软件流水线和性能计数器，第 5 节回顾整个执行过程。

---

## 1. 从矩阵分块到整张 GPU：Workgroup 如何分发到各 CU

先看一个标准的矩阵乘法（FP16 输入，FP32 累加）：

$$
A[3072, 1536] \times B[1536, 8192] = C[3072, 8192]
$$

先将输出矩阵 $C$ 划分为互不重叠的 `128 × 256` 输出块（Tile），沿 $M$ 维切出 $3072 / 128 = 24$ 份、沿 $N$ 维切出 $8192 / 256 = 32$ 份，共得到 $24 \times 32 = 768$ 个输出 Tile。各输出块之间没有数据依赖，可以并行计算。

为什么要分块？因为计算同一个输出块时，**多个输出元素可以复用同一批输入数据**。先忽略缓存，算一算得到一个 `BM × BN` 输出块需要读取多少个输入元素。

- 如果每个输出元素都独立读取 $A$ 的一整行和 $B$ 的一整列，共需读取 $2 B_M B_N K$ 个元素。
- 如果块内共享输入，$A$ 的 $B_M$ 行和 $B$ 的 $B_N$ 列各读一遍就够了，合计 $(B_M + B_N) K$ 个元素。

两种方式读取的元素个数之比为 $\frac{2 B_M B_N}{B_M + B_N}$。代入 `128 × 256`，前者约为后者的 **171 倍**。这是理想情况下的读取量之比。实际 HBM 流量还受缓存命中、跨块复用和访存方式影响。

不过，计算一个输出块所需的两块输入 `A[128, 1536]`（FP16 占 384 KiB）与 `B[1536, 256]`（768 KiB）合计超过 1 MiB，放不进单个计算单元的 64 KiB 共享存储（LDS）。因此，还要沿归约维度 `K` 按步长 `BK` 分段读入。每轮只把 `A_t[BM, BK]` 和 `B_t[BK, BN]` 放入 LDS，供本轮乘加复用。

在这一轮中，`A_t` 的每一行仍与 `B_t` 的全部 $B_N$ 列相乘，`B_t` 的每一列仍与 `A_t` 的全部 $B_M$ 行相乘。将各轮的乘积累加，就得到 `C_tile`：

$$
C_{\text{tile}} = \sum_{t=0}^{K / B_K - 1} A_t[B_M, B_K] \times B_t[B_K, B_N]
$$

在这个 HIP 实现中，我们让一个 **Workgroup**（对应 CUDA 的 Thread Block / CTA）负责一个输出块。因此，整个 Grid 包含 **768 个 Workgroup**。

根据 [AMD 的硬件规格](https://rocm.docs.amd.com/en/docs-7.0.1/reference/gpu-arch-specs.html)，MI325X 上与本例相关的资源包括片外显存（off-chip，**256 GiB HBM3E**）、片上缓存（on-chip，**L2 / Infinity Cache**）和 **304 个结构相同的计算单元**（Compute Unit，简称 CU）。

![MI325X 的 304 个 CU 经缓存访问 HBM3E。按本例的资源预算，每个 CU 可驻留两组，768 个 Workgroup 中有 608 组驻留、160 组等待。](./assets/amd-cdna3-tiled-gemm/gpu-dispatch.svg)

GPU 会根据可用资源动态派发 Workgroup。[HIP 编程模型](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html)不保证各组的执行顺序。为了估算整卡可同时驻留的 Workgroup 数量，我们把理想的均衡分配过程拆成两步：

1. 先给 304 个 CU 各分配 1 个 Workgroup，共 304 组。
2. 按第 3.3 节的资源预算，每个 CU 还可容纳 1 组。这样整卡最多同时驻留 $304 \times 2 = 608$ 组。

假设最先驻留的 608 组都还在执行，剩下的 160 组就需要等待。每当有 Workgroup 完成计算并释放资源，GPU 就可以派发后续的 Workgroup。这里的两步只是为了说明容量，硬件无需等所有 CU 都收到第一组才开始派发第二组。

全局内存访问还会经过硬件管理的缓存。为了分析数据复用，后文把输入从全局内存搬到 LDS 的过程简写为 `HBM → LDS`，省略缓存和可能的寄存器中转。这个算例主要涉及三层存储：

$$
\text{HBM（全卡 CU 共享）} \longrightarrow \text{LDS（组内共享）} \longrightarrow \text{VGPR（单 SIMD 私有）}
$$

现在把视角缩小到一个 CU。计算一个 `128 × 256` 的输出块时，CU 靠哪些硬件搬运数据、执行乘加？等待数据时，它又能做些什么？

---

## 2. 单 CU 硬件架构、核心机制与 HIP 编程模型

先看 CU 内部的数据通路，再分别讨论寄存器、Wavefront 调度和 LDS，最后把它们对应到 HIP 中的线程和线程组。

### 2.1 单 CU 硬件结构与 Load/Store 执行规则

下图展示单个 CDNA3 CU 内部的执行单元和数据通路。蓝线连接 VMEM 和各 SIMD 的寄存器，绿线表示 LDS 的读写路径。右侧虚线表示部分加载指令可以绕过 VGPR，直接把数据写入 LDS。

![单 CU 数据通路。蓝色表示全局内存与 VGPR 之间的传输，绿色表示 LDS 通路，虚线表示绕过 VGPR 的直接加载。](./assets/amd-cdna3-tiled-gemm/cu-data-paths.svg)

理解 CU 内部的访存与计算，关键在于两点：

- **计算指令从寄存器取得矩阵操作数。** VALU 执行通用向量运算，如加法、位运算和反量化。Matrix Core 执行 `MFMA` 指令。在本例中，参与矩阵乘法的 A、B 片段必须先进入向量寄存器，乘加结果也先保存在寄存器中。
- **访存和计算可以重叠。** VMEM 负责全局内存访问。一种常见的做法是先把数据读入 VGPR，再用 `ds_write` 写入 LDS。部分缓冲区加载指令也支持绕过 VGPR 直接写入 LDS（direct-to-LDS）。`ds_read` 和 `ds_write` 负责 LDS 与 VGPR 之间的数据搬运，标量单元可以处理循环计数、地址偏移和分支。一次 HBM 加载可能耗时数百个时钟周期，期间调度器可以发射其他不依赖这批数据的就绪指令。

### 2.2 VGPR 结构与 64-Lane 向量执行

在传统 CPU 架构中，一个通用寄存器通常为 32 bit 或 64 bit，用于保存单个标量值。而在 CDNA3 GPU 中，单个物理 VGPR 的容量为 **256 字节**（`64 × 32 bit`），每个 SIMD 拥有 **512 个**这样的宽向量寄存器（每个 SIMD 的寄存器容量为 `512 × 256 B = 128 KiB`，4 个 SIMD 合计 `512 KiB / CU`）。

[CDNA3 指令集手册](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf)的第 3.6.4 节区分了两类向量寄存器。单个 Wavefront 最多可使用 512 个向量寄存器，其中每类最多 256 个。两类寄存器共用所在 SIMD 的容量。实际分配时还要考虑分配粒度，本例的寄存器数量均按 8 的倍数计算。

- **ArchVGPR**（`v0 ~ v255`）：通用向量寄存器，用于访存和常规向量运算，也用于存放 MFMA 的输入操作数。
- **AccVGPR**（`a0 ~ a255`）：矩阵累加寄存器，本例用它保存 MFMA 的矩阵累加结果。

VGPR 的这种组织方式与 **SIMD**（Single Instruction, Multiple Data）的执行模型密切相关。在 CDNA3 上，一条向量指令可以让 **64 个执行通道**（Lane）对各自的数据执行相同的操作。例如，在所有 Lane 都有效时，`v_add_f32 v2, v0, v1` 只需指定 3 个 VGPR 编号，就能完成 64 次彼此独立的加法：`v2[0..63] = v0[0..63] + v1[0..63]`。

以这条普通加法指令为例，Lane $i$ 读写的都是各寄存器中的第 $i$ 个 32 位槽位。跨 Lane 交换数据需要额外的指令或共享存储。

```text
  1 physical VGPR (e.g., v0) = 64 lanes x 32-bit = 256 Bytes

  Lane:   0       1       2       3             62      63
       +-------+-------+-------+-------+-----+-------+-------+
   v0  | 32bit | 32bit | 32bit | 32bit | ... | 32bit | 32bit |
       +-------+-------+-------+-------+-----+-------+-------+
           |       |       |       |             |       |
  FP32: [1xFP32]  ...   (1 element per lane -> 1 VGPR holds 64 elements)
  FP16: [2xFP16]  ...   (packed inside each lane's 32-bit slot)
  FP8 : [4xFP8 ]  ...   (packed inside each lane's 32-bit slot)
  FP64: uses 2 VGPRs per lane (v0[i] = low 32b, v1[i] = high 32b)
```

如图所示，VGPR 始终按“每个 Lane 对应 1 个 32 位槽位”组织，并不会因为元素是 8 bit 就把 64 个 Lane 的数据压缩进 16 个槽位：

- **更宽的数据类型**（64 位，如 FP64 或 64 位地址）：一个 32 位槽位放不下一个 64 位值，因此需要 **2 个连续的 VGPR**。每个 Lane 用这两个寄存器中对应的槽位分别保存低 32 位和高 32 位。
- **更窄的数据类型**（16 位的 FP16/BF16、8 位的 FP8/INT8）：每个 Lane 仍然占用一个 32 位槽位。如果只存一个元素，槽位里就有一部分空间闲置。为了充分利用槽位，可以在同一 Lane 内将 **2 个 FP16 或 4 个 FP8** 打包（pack）到一个 32 位槽位中，配合 packed VALU 或 MFMA 指令在单条指令内处理更多元素。

这里要区分指令覆盖的 Lane 数和硬件每周期处理的 Lane 数。一个 Wavefront 有 64 个 Lane，而每个 SIMD 的 VALU 宽度为 16。按每周期处理 16 个 Lane 的简单模型，一条普通向量指令分 4 批处理，分别对应 `0..15`、`16..31`、`32..47` 和 `48..63`。这描述的是执行宽度，具体指令的延迟还要看指令类型和数据依赖。

同样覆盖 64 个 Lane，一条指令能做多少次乘加，还取决于每个 Lane 处理几个数。下表中的三条指令都计算 `dst = src0 × src1 + src2`，假设 64 个 Lane 全部有效。

<div class="wide-table">

| 指令           | 每个操作数占用的 VGPR | 每个 Lane 的数据            | Wave64 乘加次数 |
| :------------- | :-------------------- | :-------------------------- | --------------: |
| `v_fma_f32`    | 1 个                  | 1 个 FP32（32 位）          |          **64** |
| `v_fma_f64`    | 连续 2 个             | 1 个 FP64（64 位）          |          **64** |
| `v_pk_fma_f32` | 连续 2 个             | 2 个独立的 FP32（共 64 位） |         **128** |

</div>

后两条指令都使用寄存器对，但对数据的解释不同。`v_fma_f64` 把两个 32 位槽位当成同一个 FP64 的低位和高位，`v_pk_fma_f32` 则分别计算 `v6 = v0 × v2 + v4` 和 `v7 = v1 × v3 + v5`。

```text
v_fma_f32     v3,     v0,     v1,     v2
v_fma_f64     v[6:7], v[0:1], v[2:3], v[4:5]
v_pk_fma_f32  v[6:7], v[0:1], v[2:3], v[4:5]
```

当同一个 Lane 有两组独立的 FP32 运算时，编译器有机会使用 `v_pk_add_f32`、`v_pk_mul_f32` 或 `v_pk_fma_f32`。例如，同时缩放两个元素时，一条打包指令就能处理两个 FP32 值。如果第二次运算依赖第一次的结果，就不能这样合并。单条指令完成的乘加次数翻倍，整个内核能快多少还要看数据布局、寄存器压力和其他瓶颈。

> **核心概念（Wavefront）**：在 CDNA3 上，同一个 Wavefront 中的 64 个 Lane 共享指令流，硬件按 Wavefront 调度并分配寄存器。即使只有部分 Lane 有效，仍要为整个 Wavefront 分配资源。

以 80 次 FP32 加法为例，假设每个线程负责一个元素。第一个 Wavefront 的 64 个 Lane 全部有效，第二个只有前 16 个有效，其余 48 个被执行掩码（`EXEC`）屏蔽。也可以让一个 Wavefront 循环两次。无论哪种方式，尾部那 16 个元素仍要占用完整的向量寄存器，空出的槽位不能分给另一个 Wavefront。

如果一个 Wavefront 正在等待 HBM 返回数据，整个 SIMD 都要跟着等吗？

### 2.3 单 SIMD 的 8 个 PC 槽位：通过 Wavefront 调度隐藏访存延迟

一个 Wavefront 的 64 个 Lane 共享同一个程序计数器（PC）。每个驻留的 Wavefront 都要占用所在 SIMD 的一部分 VGPR。如果每个 Wavefront 使用 128 个 VGPR，单个 SIMD 的寄存器堆最多可同时容纳 $512 / 128 = 4$ 个 Wavefront。

在 CDNA3 上，每个 SIMD 有 **8 个 PC 槽位（PC Slot）**，最多可同时驻留 8 个 Wavefront。每个槽位记录一个 Wavefront 的当前执行位置（PC）和运行状态，例如已就绪（Ready）或正在等待访存完成。

多个 Wavefront 可以同时驻留。调度器从中挑选可以发射指令的 Wavefront，以隐藏访存延迟。下面以两个 Wavefront 为例：

1. 假设 Wave A 通过 VMEM 发起一次 HBM 加载，数据要经过数百个时钟周期才能返回。当 Wave A 执行到依赖这批数据的指令时，如果数据还没返回，Wave A 就得等待（Stall）。
2. 如果 Wave B 的下一条指令已经就绪，且相应的执行单元可用，调度器就可以发射它的指令。要是其他 Wavefront 也都在等待，SIMD 仍可能空闲。
3. 数据返回后，Wave A 可以重新参与调度。两个 Wavefront 的执行状态和寄存器内容都保留在硬件中。因此，调度器改为发射另一个 Wavefront 的指令时，**无需保存和恢复寄存器内容**。

因此，能否隐藏延迟，取决于等待期间有没有其他就绪指令可执行。接下来还有一个问题：如果不同 SIMD 上的 Wavefront 都要读取同一份输入数据，怎样才能只从全局内存加载一次？

### 2.4 片上共享存储 LDS：32 个 Bank、Bank Conflict 与 Bank Broadcast

一个 CU 有 4 个 SIMD，每个 SIMD 都有独立的 128 KiB 向量寄存器堆。SIMD 0 无法直接读取 SIMD 1 的 VGPR。同一个 Workgroup 的 Wavefront 可以通过 **64 KiB 的片上共享存储 LDS** 交换数据。硬件按 **Workgroup** 分配 LDS，无需将 64 KiB 均分给 4 个 SIMD。组内的 Wavefront 共享同一段 LDS 地址空间，同时驻留的不同 Workgroup 各自使用互不重叠的区间。

为支持多 Lane 并发访问，64 KiB LDS 在物理上划分为 **32 个独立的存储体（Bank）**，每个 Bank 宽 **4 字节（32 bit）**，且每周期每个 Bank 最多响应 **1 个独立地址** 的读或写。按每个 Bank 每周期提供 4 B 计算，LDS 的理论峰值带宽为 $32 \times 4\text{ B} = 128\text{ B/cycle}$。

从字节地址 0 开始，每连续 4 字节映射到一个 Bank，依次从 Bank 0 排到 Bank 31。每 **128 字节**（`32 × 4 B`）重复一次：

```text
  LDS Bank Mapping (bank_id = (byte_addr / 4) % 32, wraps every 128 Bytes)

  Bank:     B0         B1         B2       ...       B31
        +----------+----------+----------+-----+----------+
  Row 0 |   0..3   |   4..7   |  8..11   | ... | 124..127 |  <- 128 B
  Row 1 | 128..131 | 132..135 | 136..139 | ... | 252..255 |  <- 128 B
  Row 2 | 256..259 | 260..263 | 264..267 | ... | 380..383 |  <- 128 B
        +----------+----------+----------+-----+----------+
```

各个 Bank 可以同时访问不同的行。例如，`B0`、`B1`、`B2` 可以分别访问 Row 0、1、2。判断是否发生冲突，关键要看**同一批请求是否落在同一 Bank 的不同地址**。

按 [ROCm Compute Profiler 的管线模型](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-10.2.0/conceptual/cdna/pipeline-descriptions.html)，4 个 SIMD 两两共用一个 LDS 端口。每个端口每周期可向 SIMD 返回 **64 B** 数据，两个端口合计可达 128 B/cycle。以 `ds_read_b32` 为例，每个 Lane 读 4 B，一个端口每周期能返回 16 个 Lane 的数据。这里说的是带宽，不代表一条读取指令只需一个周期就能完成。

以下用 16 个 Lane 同时读取 32 位数据的例子比较三种访问模式。对于更宽的指令，判断冲突时要按[具体指令的访问阶段](https://rocm.docs.amd.com/projects/composable_kernel/en/develop/conceptual/ck_tile/hardware/lds_bank_conflicts.html)重新分组。

#### 1. 无冲突访问（Conflict-Free）

16 个 Lane 同时访问**互不相同的 Bank**。例如读取连续 16 个 FP32（地址 `0, 4, 8, ..., 60`），分别命中 `B0 ~ B15`，没有 Bank 冲突，理论上可以用满该端口的返回带宽。

#### 2. Bank Broadcast（广播读取）

多个 Lane 同时读取**同一地址上的 4 字节数据**。例如 Lane `0 ~ 15` 都读取 `addr = 0` 时，硬件可以从 `B0` 读取一次，再把结果广播给所有请求该地址的 Lane，无需按 Lane 串行读取。

#### 3. Bank Conflict（存储体冲突，访问串行化）

多个 Lane 同时访问**同一 Bank 中的不同地址**。典型反例是按列读取一个行宽恰好为 128 字节（32 个 FP32）的二维矩阵：

- Lane 0 读取第 0 行第 0 列（`addr = 0` → `B0`）
- Lane 1 读取第 1 行第 0 列（`addr = 128` → `B0`）
- Lane 2 读取第 2 行第 0 列（`addr = 256` → `B0`）
- ……

16 个 Lane 全部映射到 `B0` 的 16 个不同地址，形成 **16-way Bank Conflict**。按每个 Bank 每周期服务一个地址的简化模型，这批请求要分 16 次处理，有效带宽只有无冲突时的 $1/16$。这里比较的只是这批请求的有效带宽，整个内核的耗时还取决于其他指令能否与访存重叠。

怎样避免这种冲突？可以调整矩阵在 LDS 中的存储布局，将同一列的元素分散到不同的 Bank。关键是读写双方要遵循**同一套地址映射规则**。常见的做法有两种：

- **Padding（行末补齐）**：在 LDS 中为每行末尾多留 4 B，使行跨度从 128 B 增至 132 B（相当于 33 个 FP32）。这样，相邻两行中同一列的元素就会错开 1 个 Bank：

  ```text
  Before Padding (row = 32 FP32 = 128 B):
    Row 0, Col 0 (addr   0) -> B0
    Row 1, Col 0 (addr 128) -> B0  (conflict)
    Row 2, Col 0 (addr 256) -> B0  (conflict)

  After Padding (row = 33 FP32 = 132 B):
    Row 0, Col 0 (addr   0) -> B0
    Row 1, Col 0 (addr 132) -> B1  (no conflict)
    Row 2, Col 0 (addr 264) -> B2  (no conflict)
  ```

  此时第 $r$ 行第 0 列对应的 Bank 编号为 `(33 * r) % 32 = r % 32`，16 个 Lane 均匀分散到 `B0 ~ B15`。

- **Swizzle（行内错位重排）**：Padding 会额外占用 LDS 容量，也可能破坏向量化访存所需的地址对齐。这个例子中的 Swizzle **无需额外的 LDS 空间**。对于元素 `(row, col)`，保持行号 `row` 不变，只将列号重排为 `new_col = col ^ row`（`^` 为按位异或，二进制逐位相同得 0、不同得 1）。以 4 个 Bank（`B0 ~ B3`）的 `4 × 4` 矩阵为例：

  ```text
  Before Swizzle (store (r,c) at col = c):
            B0     B1     B2     B3
    Row 0: (0,0)  (0,1)  (0,2)  (0,3)
    Row 1: (1,0)  (1,1)  (1,2)  (1,3)   <- Col 0 all in B0 (conflict)
    Row 2: (2,0)  (2,1)  (2,2)  (2,3)
    Row 3: (3,0)  (3,1)  (3,2)  (3,3)

  After Swizzle (store (r,c) at new_col = c ^ r, row unchanged):
            B0     B1     B2     B3
    Row 0: (0,0)  (0,1)  (0,2)  (0,3)   (c ^ 0)
    Row 1: (1,1)  (1,0)  (1,3)  (1,2)   (c ^ 1)
    Row 2: (2,2)  (2,3)  (2,0)  (2,1)   (c ^ 2)
    Row 3: (3,3)  (3,2)  (3,1)  (3,0)   (c ^ 3)
  ```

  在这个例子中，**按行写入**和**按列读取**都不会发生冲突。固定 `row` 时，不同的 `col` 与 `row` 异或后得到的 `new_col` 互不相同。例如，第 1 行的 4 个元素依次写入 `B1, B0, B3, B2`。按列读取原矩阵的第 0 列时，`(0,0)`、`(1,0)`、`(2,0)`、`(3,0)` 分别落在 `B0` 到 `B3`，4 个 Bank 可以并行返回数据。

  推广到每行 32 个 FP32 的矩阵时，读写两端都可以用 `col ^ (row & 31)` 计算实际列号。这样，第 0 至 15 行的第 0 列会分散到 `B0` 到 `B15`。即使行号超过 31，重排后的列号也不会越过行边界。

### 2.5 小结：硬件结构与 HIP 编程模型的对应关系

把上面的机制放回 HIP 程序里，就能看出线程怎样组成 Wavefront，以及哪些线程可以共享同一段 LDS。下表同时列出了对应的 CUDA 术语。

<div class="wide-table">

| HIP                         | CUDA                    | CDNA3 硬件                       | 关键约束与能力                                                                            |
| :-------------------------- | :---------------------- | :------------------------------- | :---------------------------------------------------------------------------------------- |
| **Work-item**<br>（Thread） | Thread                  | 1 个 Lane                        | 每个 VGPR 中占用一个 32 位槽位                                                            |
| **Wavefront**<br>（Wave64） | Warp<br>（32 线程）     | 64 个 Lane，共用 1 个 PC 槽位    | 共享指令流，是硬件调度的基本单位                                                          |
| **Workgroup**               | Thread Block<br>（CTA） | 同一 CU 内的一个或多个 Wavefront | 组内共享 LDS，可用 `s_barrier` 同步。启动时指定组大小，例如 256 个线程对应 4 个 Wavefront |
| **Grid**                    | Grid                    | 可用全卡 304 个 CU               | 包含本次启动的所有 Workgroup，各组独立调度                                                |

</div>

---

## 3. 完整执行示例：Tiled GEMM 的 48 轮 K-loop 如何在单 CU 内运行

了解了单个 CU 的工作方式和 HIP 的四个核心概念后，我们回到第 1 节的矩阵乘法（**FP16 输入、FP32 累加**）：$A[3072, 1536] \times B[1536, 8192] = C[3072, 8192]$。

下面从 768 个 Workgroup 中选一个，跟踪它如何算出一个输出块，再看同一个 CU 怎样让多个 Workgroup 的计算与访存重叠。先固定本例的参数：

- **输出 Tile 尺寸**：`BM = 128, BN = 256`，每个 Workgroup 负责一个输出块 `C_tile[128, 256]`，整个 Grid 共 $24 \times 32 = 768$ 个 Workgroup（`WG0 ~ WG767`）。
- **K 维步长**：`BK = 32`，每个 Workgroup 需执行 $1536 / 32 = 48$ 轮 **K-loop**（$t = 0, 1, \dots, 47$）。
- **单轮 LDS 占用**（第 $t$ 轮切出的输入子块记为 `A_t`、`B_t`）：
  - `A_t[128, 32]`（FP16，2 B/元素）= $128 \times 32 \times 2 = 8\text{ KiB}$
  - `B_t[32, 256]`（FP16，2 B/元素）= $32 \times 256 \times 2 = 16\text{ KiB}$
  - 每个 Workgroup 共需 **24 KiB LDS**。
- **线程数**：每个 Workgroup 有 256 个线程，组成 **4 个 Wavefront**（`WF0 ~ WF3`）。为便于说明，假设它们分别在同一 CU 的 SIMD 0 到 3 上执行。后文的组号、SIMD 编号和槽位号都用来标识这个例子中的对应关系。

> **阅读提示**：第 3.1–3.2 节先看一个 Workgroup 怎样算完一个输出块，第 3.3 节再看两个 Workgroup 怎样在同一个 CU 上并发执行。想先了解全貌，可以从 [3.4 节的总览图](#34-全局总览从整张-gpu-到单条-mfma-的四层对应)读起。

### 3.1 4 个 SIMD 的计算分工与片上存储布局

以负责左上角输出块的 `WG0` 为例。它的 4 个 Wavefront 都要执行全部 48 轮 K-loop。每一轮，它们分工计算同一个局部矩阵乘积 $A_t[128, 32] \times B_t[32, 256]$。

具体来说，将 $A_t$ 按行分成上下两半（$A_{\text{top}} = A_t[0:64, :]$、$A_{\text{bot}} = A_t[64:128, :]$，各 `64 × 32`），将 $B_t$ 按列分成左右两半（$B_{\text{left}} = B_t[:, 0:128]$、$B_{\text{right}} = B_t[:, 128:256]$，各 `32 × 128`）：

$$
A_t[128, 32] \times B_t[32, 256] = \begin{bmatrix} A_{\text{top}} \\ A_{\text{bot}} \end{bmatrix} \begin{bmatrix} B_{\text{left}} & B_{\text{right}} \end{bmatrix} = \begin{bmatrix} A_{\text{top}} B_{\text{left}} & A_{\text{top}} B_{\text{right}} \\ A_{\text{bot}} B_{\text{left}} & A_{\text{bot}} B_{\text{right}} \end{bmatrix}
$$

输出块 `C_tile[128, 256]` 由此分成 `2 × 2` 个子块，4 个 Wavefront 各负责一块。后文用 `C_tile` 表示整个输出块，用 `C_acc` 表示单个 Wavefront 负责累加的 `64 × 128` 子块。

图中的行、列区间分别对应 $A_t$ 的行和 $B_t$ 的列。例如，SIMD 0 读取 `A_top` 和 `B_left`，负责累加左上角的 `64 × 128` 个结果。对于任意一个 Wavefront，将它读取的两块输入分别记作 `A_sub[64, 32]` 和 `B_sub[32, 128]`。

![WF0 至 WF3 分别在 SIMD 0 至 3 上累加左上、右上、左下、右下的 64 × 128 子块。同一行共享 A，同一列共享 B。](./assets/amd-cdna3-tiled-gemm/simd-tile-layout.svg)

每个 `64 × 128` 子块包含 $64 \times 128 = 8192$ 个 FP32 累加值，由一个 Wavefront 的 64 个 Lane 分担。每个 Lane 负责 $8192 / 64 = 128$ 个 FP32 累加值，因此每个 Wavefront 在整个 K-loop 期间持续占用 **128 个 AccVGPR**。

现在可以从分块图看出，输入和输出为什么适合放在不同的片上存储中：

- **输入子块放在 LDS 中共享。** 同一轮内，多个 SIMD 会读取 `A_t[128, 32]` 或 `B_t[32, 256]` 的同一部分。例如，SIMD 0 和 SIMD 1 都要读 `A_top`，SIMD 0 和 SIMD 2 都要读 `B_left`。先把输入子块加载到 LDS，就能避免为各个 SIMD 重复加载相同的数据。
- **累加结果保留在 AccVGPR 中。** 4 个 `C_acc` 彼此独立，无需在 SIMD 之间交换数据。将它们保留在各自的寄存器中，既省去了每轮读写 LDS 的开销，又为 A 和 B 留出了共享空间。

### 3.2 单个 Workgroup（WG0）的 48 轮 K-loop 执行流程

> [!NOTE] 说明
> 本节只看 WG0 怎样算完一个输出块。WG0 等待访存或同步时，SIMD 怎样穿插执行其他 Workgroup 的指令，留到第 3.3 节讨论。

计算左上角的 `C_tile[128, 256]` 时，WG0 要用到 A 的前 128 行（`128 × 1536`）和 B 的前 256 列（`1536 × 256`）。沿 K 维以 `BK = 32` 为步长，将 A 的列和 B 的行各分成 48 段。每轮只需将对应的一对输入子块加载到 LDS，再做矩阵乘加。

![WG0 将 A 的列和 B 的行各切成 48 段。以 t = 12 为例，两者都取 K 索引 384 到 415，乘积累加到同一个输出块 C_tile。](./assets/amd-cdna3-tiled-gemm/k-loop-slices.svg)

WG0 的 **4 个 Wavefront**（`WF0 ~ WF3`）各自负责累加一个 `C_acc[64, 128]` 子块。整个计算分为初始化、主循环和写回三个阶段。

#### 1. 循环前初始化

进入循环前，4 个 Wavefront 各自将保存累加结果的 128 个 AccVGPR 清零。

#### 2. 48 轮 K-loop 主循环（$t = 0, 1, \dots, 47$）

每轮都复用同一块 24 KiB 的 LDS 缓冲区。等组内所有 Wavefront 读完上一轮的输入，就可以用本轮输入覆盖这块缓冲区，而累加结果一直留在寄存器里。第 $t$ 轮分为以下三步。

##### Step A：分工加载（`HBM → LDS`）

本轮需要把 `A_t[128, 32]`（8 KiB = 8,192 B）与 `B_t[32, 256]`（16 KiB = 16,384 B）从 HBM 搬进 WG0 的 24 KiB LDS。分布在 4 个 SIMD 上的 4 个 Wavefront（共 256 个 Lane）按行分工，每行只搬一次：

- `A_t` 共 128 行：4 个 Wavefront 各搬 32 行（2 KiB），平均每个 Lane 加载 $8192 / 256 = 32\text{ B}$；
- `B_t` 共 32 行：4 个 Wavefront 各搬 8 行（4 KiB），平均每个 Lane 加载 $16384 / 256 = 64\text{ B}$。

为什么加载后需要组内同步？以 `WF0` 为例，它只负责搬运 `A_t` 的前 32 行，计算时却要用到前 64 行。即使 `WF0` 已经写完自己的部分，它还要等另一个 Wavefront 把第 32 至 63 行（行号从 0 开始）写入 LDS。

这里要区分**等待访存完成**和**组内同步**。以先将数据加载到 VGPR、再用 `ds_write` 写入 LDS 的实现为例：

1. 每个 Wavefront 用 `s_waitcnt` 等待所需的数据读入 VGPR，再执行 `ds_write`。在组内同步之前，还要用 `s_waitcnt` 等待相关的 LDS 写入完成。
2. 每个 Wavefront 随后执行 `s_barrier`。先到达同步点的 Wavefront 要等到同组其余 Wavefront 也到达这里，才能继续执行。

[CDNA3 指令集手册第 4.3、4.4 节](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf#page=27)分别说明了组内同步和数据依赖的处理方式。`s_barrier` 本身不等待访存完成。经过上面两步，`WF0` 就可以读取其他 Wavefront 写入的那部分数据了。

##### Step B：读取与矩阵乘加（`LDS → VGPR → MFMA → AccVGPR`）

此时，`A_t[128, 32]` 和 `B_t[32, 256]` 都已完整写入 LDS。每个 Wavefront 在 Step A 中只搬运了两个输入子块各自的 $1/4$，计算时却需要各读一半。

按照第 3.1 节的 `2 × 2` 分块方式，4 个 Wavefront 并行计算。每个 Wavefront 从 LDS 读取自己需要的 `A_sub[64, 32]` 和 `B_sub[32, 128]`，通过所在 SIMD 的 Matrix Core 做矩阵乘加，将结果累加到自己的 `C_acc[64, 128]` 中。

每个 Wavefront 每轮要完成一次规模为 `64 × 128 × 32` 的矩阵乘加。单条 `MFMA` 指令支持的矩阵尺寸有限。CDNA3 为 FP16 提供了多种较小尺寸的 `MFMA` 指令，例如 `32 × 32 × 8` 与 `16 × 16 × 16`。

以 `v_mfma_f32_32x32x8_f16` 为例（每条指令更新一个 `32 × 32` 的输出块，沿 $K$ 维推进 `8`），每个 Wavefront 需要在指令层面再做一次分块（**指令级 Tiled GEMM**），把 `A_sub[64, 32] × B_sub[32, 128]` 拆成多条指令完成：

- 将输出子块 `C_acc[64, 128]` 切成 $(64 / 32) \times (128 / 32) = 2 \times 4 = 8$ 个 `32 × 32` 小输出块；
- 对于每个 `32 × 32` 小输出块，将本轮长度为 `BK = 32` 的归约过程分成 $32 / 8 = 4$ 段。每段用一条 MFMA 指令将 `32 × 8` 和 `8 × 32` 的输入片段相乘，结果累加到同一个 `32 × 32` 小输出块中；
- 因此本轮每个 Wavefront 共需发射 $2 \times 4 \times 4 = 32$ 条 `v_mfma` 指令。

由于 Matrix Core 不能直接读取 LDS，每个 Wavefront 先用 `ds_read` 分批将 `A_sub` 和 `B_sub` 的片段读入 **ArchVGPR**，再用 `v_mfma` 读取这些片段，将结果累加到 **128 个 AccVGPR** 中。这 32 条指令合起来完成本轮更新，即 $C_{\text{acc}} \leftarrow C_{\text{acc}} + A_{\text{sub}} \times B_{\text{sub}}$。

除了 128 个 AccVGPR，每个 Wavefront 还需要 ArchVGPR 暂存输入片段、各 Lane 的访存地址等中间值。具体数量取决于编译结果。这里假设需要 32 个 ArchVGPR，两类寄存器合计占用所在 SIMD 的 **160 个 VGPR**。

##### Step C：每轮结束时的组内同步（`s_barrier`）

每个 Wavefront 读完本轮输入并完成计算后，再次执行 `s_barrier`。为什么还要同步一次？因为下一轮要复用同一块 LDS。如果 `WF0` 提前写入 $A_{t+1}$，就可能覆盖其他 Wavefront 尚未读完的 $A_t$。等 4 个 Wavefront 都到达这个同步点，下一轮才能安全地复用这块缓冲区。

#### 3. 收尾写回（Epilogue：`AccVGPR → HBM`）

在 48 轮循环中，$C_{\text{acc}}$ 始终保存在 AccVGPR 中，无需在两轮之间将中间结果写回显存。循环结束后，4 个 Wavefront 将各自的 `64 × 128` 个结果并行写回 HBM，合起来就是 WG0 负责的 `C_tile[128, 256]`。如果算子还融合了加偏置（bias）、逐元素激活或量化等操作，也可以在写回前直接在寄存器中完成。随后 WG0 退出，释放占用的 LDS、VGPR 和 PC 槽位。

### 3.3 单 CU 内的两层并发：4 个 SIMD 横向并行与多 PC 槽位纵向切换

如果这个 CU 上只有 WG0，那么在 Step A 等待输入数据时，或在 Step A、Step C 等待组内同步时，调度器可能没有可发射的矩阵指令。反过来，Matrix Core 忙于乘加时，部分访存单元又可能处于空闲状态。能否让另一个 Workgroup 利用这些空隙？

先算算 WG0 驻留后还剩多少资源。按第 3.2 节的假设，每个 Wavefront 使用 **160 个 VGPR**（128 个 AccVGPR 和 32 个 ArchVGPR），整个 WG0 使用 **24 KiB LDS**。分配后：

- 64 KiB LDS 还剩 40 KiB；
- 每个 SIMD 的 512 个 VGPR 还剩 352 个；
- 每个 SIMD 的 8 个 PC 槽位还剩 7 个。

这些资源足以再容纳一个 Workgroup。我们把它记作 **WG1**，让它负责另一个输出块。下表每列对应一个 SIMD，每行对应一个 PC 槽位编号。两个组各有 4 个 Wavefront，组内都从 WF0 开始编号。

| PC 槽位 | SIMD 0  | SIMD 1  | SIMD 2  | SIMD 3  |
| :-----: | :-----: | :-----: | :-----: | :-----: |
|    0    | WG0-WF0 | WG0-WF1 | WG0-WF2 | WG0-WF3 |
|    1    | WG1-WF0 | WG1-WF1 | WG1-WF2 | WG1-WF3 |
|   2–7   |  空闲   |  空闲   |  空闲   |  空闲   |

两组各占用 24 KiB LDS。假设 WG0 使用 `[0, 24) KiB`，WG1 使用 `[24, 48) KiB`，那么只剩 16 KiB。即使每个 SIMD 还有 6 个空闲槽位，剩余的 LDS 也不足以容纳同样需要 24 KiB 的第三组。

从两个方向读这张表，就能看出两种并发方式。

- **横向看同一行**，WG0 的 4 个 Wavefront 分布在 4 个 SIMD 上，共享同一段 LDS 中的 A、B 子块，并行计算同一块 `C_tile` 的四个象限。这就是第 3.1–3.2 节展开的过程。
- **纵向看同一列**，以 SIMD 0 为例，`WG0-WF0` 和 `WG1-WF0` 都已驻留，调度器可以在两者之间选择就绪指令。
  - 当 `WG0-WF0` 等待 HBM 返回数据或等待组内同步时，如果 `WG1-WF0` 的输入已经就绪，就可以发射它的矩阵指令。
  - 当 `WG0-WF0` 的 `v_mfma` 正在执行时，调度器也有机会穿插发射 `WG1-WF0` 的 VMEM、LDS 或 VALU 指令。能重叠多少取决于指令类型、数据依赖和执行资源。

如果把每组改成 512 个线程，即 8 个 Wavefront，按同样的均匀分配方式，每组会在每个 SIMD 上占用 2 个槽位。此时还要重新计算每个 Wavefront 的寄存器需求。

### 3.4 全局总览：从整张 GPU 到单条 MFMA 的四层对应

沿着左侧图中高亮的部分，从整张 GPU 逐级放大，看看 WG0 输出块左上角的一个 `32 × 32` 小块是怎样算出来的。

<figure aria-label="从整张 GPU 逐级放大到一条 MFMA 指令" class="not-prose my-7 grid grid-cols-[26%_minmax(0,1fr)] items-center gap-x-[5%] text-pretty text-sm leading-relaxed sm:text-base">
  <svg viewBox="0 0 152 80" aria-hidden="true" class="w-full text-accent">
    <pattern id="cu-grid" width="8" height="5" patternUnits="userSpaceOnUse">
      <rect width="6.5" height="3.5" fill="currentColor" opacity=".32"/>
    </pattern>
    <rect width="152" height="80" fill="url(#cu-grid)"/>
    <circle cx="75.25" cy="36.75" r="10" fill="var(--background)" stroke="currentColor" stroke-width="1.6"/>
    <rect x="72" y="35" width="6.5" height="3.5" fill="currentColor"/>
    <path d="M75.25 21v9m0 13.5v9M59.5 36.75h9m13.5 0h9" stroke="currentColor" stroke-width="1.5"/>
  </svg>
  <div>
    <a class="float-right text-sm text-accent hover:underline" href="#1-从矩阵分块到整张-gpuworkgroup-如何分发到各-cu">§1</a>
    <strong class="mb-1 block">整张 GPU · 304 个 CU</strong>
    输出矩阵 C 分成 24 × 32 个块，Grid 中的 768 个 Workgroup 各负责一块。每个 CU 驻留 2 组时，整卡共驻留 608 组，另有 160 组等待。
    <span class="mt-1.5 block text-sm text-accent"><span class="inline-block">A[3072, 1536]</span> × <span class="inline-block">B[1536, 8192]</span> = <span class="inline-block">C[3072, 8192]</span></span>
  </div>
  <span aria-hidden="true" class="col-span-2 my-1 w-[26%] text-center text-xl text-accent">↓</span>
  <svg viewBox="0 0 152 80" aria-hidden="true" class="w-full text-accent">
    <pattern id="pc-slots" width="38" height="10" patternUnits="userSpaceOnUse">
      <rect x=".5" y=".5" width="34" height="7" fill="none" stroke="var(--foreground)" opacity=".3"/>
    </pattern>
    <rect width="152" height="80" fill="url(#pc-slots)"/>
    <path fill="currentColor" d="M0 0h35v8H0zM38 0h35v8H38zM76 0h35v8H76zM114 0h35v8h-35z"/>
    <path fill="currentColor" opacity=".38" d="M0 10h35v8H0zM38 10h35v8H38zM76 10h35v8H76zM114 10h35v8h-35z"/>
  </svg>
  <div>
    <a class="float-right text-sm text-accent hover:underline" href="#33-单-cu-内的两层并发4-个-simd-横向并行与多-pc-槽位纵向切换">§3.3</a>
    <strong class="mb-1 block">单个 CU · 4 个 SIMD</strong>
    4 列对应 4 个 SIMD，8 行对应 8 个 PC 槽位。WG0 和 WG1 各占一行，一组的 MFMA 可与另一组的 VMEM、LDS 或 VALU 指令重叠执行。
    <span class="mt-1.5 block text-sm text-accent">LDS 64 KiB　<span class="inline-block">WG0 [0, 24)</span>　<span class="inline-block">WG1 [24, 48)</span>　<span class="inline-block">剩余 16 KiB</span></span>
  </div>
  <span aria-hidden="true" class="col-span-2 my-1 w-[26%] text-center text-xl text-accent">↓</span>
  <svg viewBox="0 0 152 80" aria-hidden="true" class="w-full text-accent">
    <path fill="currentColor" opacity=".15" d="M78 2h74v36H78zM0 42h74v36H0zM78 42h74v36H78z"/>
    <rect y="2" width="74" height="36" fill="currentColor"/>
    <g text-anchor="middle" font-size="19" fill="var(--foreground)">
      <text x="37" y="27" fill="var(--accent-foreground)">0</text><text x="115" y="27">1</text>
      <text x="37" y="67">2</text><text x="115" y="67">3</text>
    </g>
  </svg>
  <div>
    <a class="float-right text-sm text-accent hover:underline" href="#31-4-个-simd-的计算分工与片上存储布局">§3.1</a>
    <strong class="mb-1 block">WG0 · 4 个 Wavefront</strong>
    输出块 C_tile（128 × 256）分成 4 个子块 C_acc（64 × 128），每个 Wavefront 负责一块。每轮沿 K 维推进 32，48 轮复用 24 KiB LDS。
    <span class="mt-1.5 block text-sm text-accent"><span class="inline-block">加载到 LDS → 组内同步</span> <span class="inline-block">→ 4 路 MFMA → 组内同步</span></span>
  </div>
  <span aria-hidden="true" class="col-span-2 my-1 w-[26%] text-center text-xl text-accent">↓</span>
  <svg viewBox="0 0 152 80" aria-hidden="true" class="w-full text-accent">
    <pattern id="mfma-tiles" width="38" height="40" patternUnits="userSpaceOnUse">
      <rect x="1" y="2" width="36" height="36" fill="currentColor" opacity=".15"/>
    </pattern>
    <rect width="152" height="80" fill="url(#mfma-tiles)"/>
    <rect x="1" y="2" width="36" height="36" fill="currentColor"/>
  </svg>
  <div>
    <a class="float-right text-sm text-accent hover:underline" href="#step-b读取与矩阵乘加lds--vgpr--mfma--accvgpr">§3.2</a>
    <strong class="mb-1 block">SIMD 0 · WF0</strong>
    单条 MFMA 更新一个 32 × 32 的小块，沿 K 维推进 8。WF0 每轮处理 8 个小块，每块累加 4 次，共发射 32 条 MFMA。
    <span class="mt-1.5 block text-sm text-accent"><span class="inline-block">LDS → ds_read → ArchVGPR</span> <span class="inline-block">→ MFMA → AccVGPR</span></span>
  </div>
  <figcaption class="col-span-2 mt-6 border-t border-muted pt-4 text-sm leading-relaxed">
    <strong>48 轮后写回</strong>　每个 Wavefront 将保存在 AccVGPR 中的 64 × 128 个结果写回 HBM。
  </figcaption>
</figure>

在这个例子中，每个 Workgroup 占用 24 KiB LDS。组内每个 Wavefront 占用一个 PC 槽位，还需要约 32 个 ArchVGPR 暂存输入和地址，另用 128 个 AccVGPR 保存累加结果。**同一个 CU 要容纳第三个 Workgroup，哪项硬件资源会最先成为限制因素？**

---

## 4. 结合硬件模型理解算子优化与 Kernel Profiling

在第 3 节的例子中，最先限制驻留组数的是 LDS。换一个 Tile 尺寸或者多加一份缓冲区，结论还成立吗？下面先估算资源上限，再看怎样用性能计数器检验调优思路。

### 4.1 从硬件资源约束到理论驻留率（Occupancy）

本例中，每个 Workgroup 有 4 个 Wavefront，分别占用 4 个 SIMD 上的一个 PC 槽位。先假设其他资源充足，只考虑 **PC 槽位、VGPR 和 LDS**。分别算出这三项资源各能容纳多少个 Workgroup，取其中的最小值，就能得到单个 CU 最多可同时驻留的组数。

$$
\text{Resident WGs per CU} = \min\left(\underbrace{\vphantom{\left\lfloor\frac{1}{2}\right\rfloor}\qquad 8\qquad}_{\text{PC 槽位上限}},\ \underbrace{\left\lfloor\frac{512}{\text{VGPR/Wave}}\right\rfloor}_{\text{VGPR 上限}},\ \underbrace{\left\lfloor\frac{64\text{ KiB}}{\text{LDS/WG}}\right\rfloor}_{\text{LDS 上限}}\right)
$$

代入第 3 节的参数，$\min(8,\ \lfloor 512 / 160 \rfloor,\ \lfloor 64 / 24 \rfloor) = \min(8,\ 3,\ 2) = 2$。只考虑 PC 槽位，单个 CU 能容纳 8 组。只考虑 VGPR，则能容纳 3 组。但两组已经占用了 48 KiB LDS，**剩余的 16 KiB** 不够第三组使用。

那么，驻留两组对应多高的理论驻留率？在本例的均匀分配方式下，每个 SIMD 最多可驻留 2 个 Wavefront，硬件上限为 8 个，因此理论驻留率为 $2/8 = 25\%$。

估算实际内核的理论驻留率时，需要使用编译后确定的寄存器和 LDS 分配量，并考虑分配粒度、SGPR 等其他约束。运行期间的平均驻留率还会受到任务规模和收尾阶段的影响。

> [!TIP] 核心结论（驻留率与性能）
> 更多驻留的 Wavefront 能给调度器提供更多选择，但**驻留率越高，性能未必越好**。
>
> 回到第 2.3 节和第 3.3 节的例子。一个 Wavefront 可能在等待 HBM 返回数据，也可能在 `s_barrier` 处等待同组的其他 Wavefront。此时，同一 SIMD 上驻留的 Wavefront 越多，调度器就越有机会找到其他已就绪的 Wavefront，继续发射指令。
>
> 如果每个 SIMD 驻留 2–4 个 Wavefront（驻留率为 25%–50%）就能隐藏大部分延迟，继续缩小 Tile 可能降低片上数据复用率，强行压低寄存器用量还可能导致寄存器溢出。是否值得提高驻留率，最终要看内核耗时。

### 4.2 Tile 调优：约束权衡与参数搜索空间

调整 Tile 时，需要在**片上数据复用、单 CU 驻留率和整卡并行度**之间权衡。先区分输出块的尺寸和每轮计算的深度。

- **增大 `BM` 或 `BN`**。根据第 1 节推导的复用比 $\frac{2 B_M B_N}{B_M + B_N}$，块内输入的复用收益会提高。但在 `BK` 和线程数不变时，更大的输出块通常需要更多累加寄存器和 LDS。输出矩阵切出的块数也可能减少，导致部分 CU 无任务可做。
- **减小 `BM` 或 `BN`**。同一个矩阵能分出更多 Workgroup，单组资源压力通常也更小。代价是块内复用减少，同一份输入可能被更多 Workgroup 重复加载。
- **改变 `BK`**。保持 `BM` 和 `BN` 不变时，增大 `BK` 会让每轮计算量和输入数据量同比例增加，因此上面的复用比保持不变。它主要改变每轮搬运的数据量、K-loop 轮数以及同步和预取的安排。

例如，把 `BK` 从 32 增大到 64，K-loop 从 48 轮减到 24 轮。按本例的 FP16 输入和单缓冲布局，每组所需的 LDS 从 24 KiB 增至 48 KiB。输出块依然是 `128 × 256`，每个 Wavefront 要保留的 FP32 累加值数量也没有变化。

最合适的配置取决于硬件、矩阵尺寸和算子本身的开销。例如，权重解包、融合激活函数都可能改变寄存器需求。大模型推理中，权重维度 `N` 与 `K` 往往固定，`M` 却可能从几十变化到数千。

- `M` 较小时，可以先减小 `BM`。如果将 `M × N` 的输出矩阵分块后仍不足 304 组，还可以尝试 **Split-K**，把 K 维上的部分和交给多个 Workgroup 并行计算，再合并结果。只有提高并行度带来的收益超过额外的归约开销，Split-K 才能提速。
- `M` 较大、Workgroup 已经足够多时，可以尝试增大输出 Tile，提高片上复用率。

一种常见做法是针对目标 GPU 和常用的 `M` 区间，离线实测候选配置（Autotuning），生成查找表供运行时选用。

除了 `BM / BN / BK`，还有三个参数需要配合调节：

- **Workgroup 线程数**。为充分利用 Wave64，通常选 64 的倍数，例如 256 个线程（4 个 Wavefront）或 512 个线程（8 个 Wavefront）。以 `256 × 256` 的输出块为例，平均分给 4 个 Wavefront 时，每个 Wavefront 需要 256 个 AccVGPR。分给 8 个时只需 128 个。反过来，输出块太小而 Wavefront 太多，也可能无法给每个 Wavefront 分到一个完整的 MFMA 输出块。
- **MFMA 指令形状**。以 FP16 的 `16 × 16 × 16` 和 `32 × 32 × 8` 为例。当 `BM = 16` 且不做填充时，前者能直接匹配输出高度。两者都能用时，还需比较指令条数、寄存器占用和实测吞吐。
- **软件流水线深度（`num_stages`）**。下一节以单缓冲和双缓冲为例，讨论如何让数据加载与计算重叠。

### 4.3 软件流水线：双缓冲何时值得用？

第 3 节的单缓冲实现每轮都按“加载到 LDS → 组内同步 → MFMA 计算 → 组内同步”的顺序执行。等待下一轮输入时，调度器可以发射另一个 Workgroup 的指令。能否在同一组内部提前加载下一轮数据？

可以。仍以 `BK = 32` 为例，我们在 LDS 中分配两块各为 24 KiB 的缓冲区，称为 **LDS 双缓冲**。第 $t$ 轮用 Buffer 0 中的数据做乘加时，提前发起第 $t+1$ 轮的加载，将数据放入 Buffer 1。等新数据就绪并完成必要的同步后，两块缓冲区交换用途。

![固定 BK = 32，单缓冲交替加载与计算，双缓冲在计算本轮时预取下一轮。横轴为示意时间，不代表实测耗时。](./assets/amd-cdna3-tiled-gemm/lds-pipeline.svg)

第 4.2 节将 `BK` 从 32 增至 64，这里则将缓冲区数量从 1 增至 2。两种做法都让每组的 LDS 用量增至 48 KiB，但对 K-loop 轮数的影响不同。

| 配置              | K-loop 轮数 | 每组 LDS | 每个 CU 最多驻留的组数（仅考虑 LDS） |
| :---------------- | ----------: | -------: | -----------------------------------: |
| `BK = 32`，单缓冲 |          48 |   24 KiB |                                    2 |
| `BK = 64`，单缓冲 |          24 |   48 KiB |                                    1 |
| `BK = 32`，双缓冲 |          48 |   48 KiB |                                    1 |

双缓冲能否提速，取决于**预取节省的等待时间**能否抵消**驻留组数减少带来的性能损失**。如果还要暂存反量化后的中间张量，剩余的 16 KiB 可能不够用，额外的 `LDS ↔ VGPR` 搬运也可能抵消收益。

用 Triton 调优时，`num_stages` 表示流水线级数。比较 `num_stages=1` 和 `num_stages=2` 时，不能只看参数就断定 LDS 用量翻倍。[AMD 对 MI300X 上 GEMM 的分析](https://rocm.blogs.amd.com/software-tools-optimization/scheduling_memory_ops_gfx942/README.html)展示了另一种安排：只用一块 LDS，交替使用不同的 VGPR 暂存预取的数据。此时要特别留意寄存器压力。

### 4.4 Kernel Profiling：如何区分计算和访存瓶颈

假设改成双缓冲后，内核反而变慢了。是等待数据的时间增加了，还是为了预取而多做了地址计算？先分清两个问题：CU 发射了**多少条指令**？这些指令最终产生了**多少内存流量**？

用 `rocprofv3` 等工具分析时，可以先看下面四组指标。名称和统计口径参考 [AMD 的 MI300 系列计数器说明](https://rocm.docs.amd.com/en/docs-10.2.0/reference/gpu-arch/mi300-mi200-performance-counters.html)，实际采集时以目标 GPU 和工具版本提供的计数器为准。

<div class="wide-table">

| 计数器                                       | 统计对象                         | 指标解读注意事项                                              |
| :------------------------------------------- | :------------------------------- | :------------------------------------------------------------ |
| `TCC_EA0_RDREQ_DRAM`<br>`TCC_EA0_WRREQ_DRAM` | 从 L2 发往本地 HBM 的读写请求    | 估算带宽还需要请求大小和耗时                                  |
| `SQ_INSTS_VMEM`<br>`SQ_INSTS_LDS`            | CU 发射的向量访存指令和 LDS 指令 | VMEM 可能命中缓存，指令数无法直接换算成 HBM 流量              |
| `SQ_INSTS_MFMA`                              | 发射的矩阵乘加指令               | 结合指令形状可推算运算量，单看条数无法得出 Matrix Core 利用率 |
| `SQ_INSTS_VALU`                              | 向量算术逻辑指令，**包含 MFMA**  | 估算非矩阵向量指令数时要减去 MFMA                             |

</div>

**先看访存。** 即使两次运行发射的 VMEM 指令一样多，缓存命中率的差异仍可能导致 L2 向外发出的请求数不同。即使请求数一样，[L2 与 Infinity Fabric 接口](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-10.2.0/conceptual/cdna/l2-cache.html)上的 32 B 和 64 B 请求对应的字节数也不同。分析带宽时要区分请求目的地、大小和统计位置，再结合内核耗时与等待周期判断。

**再看计算。** 取同一次内核执行中统计范围一致的两个计数器读数。当 `SQ_INSTS_MFMA` 大于零时，可以算出每条 MFMA 平均伴随多少条非矩阵 VALU 指令：

$$
R = \frac{\text{SQ\_INSTS\_VALU} - \text{SQ\_INSTS\_MFMA}}{\text{SQ\_INSTS\_MFMA}}
$$

例如，假设总 VALU 计数为 120，MFMA 计数为 80，非矩阵 VALU 就是 40 条，$R = 0.5$。这表示平均每两条 MFMA 伴随一条其他 VALU 指令。它衡量的是**指令数量之比**，无法直接推算两类指令各占多少执行时间。

在 CDNA3 上，MFMA 通过 VALU 路径发射，部分执行周期可以与其他向量运算重叠。具体能重叠多少取决于指令类型和数据依赖。比较相同问题规模、相同 MFMA 形状的实现时，如果 $R$ 上升且内核变慢，可以分两种情况排查：

- **访存受限**，例如某些小批量矩阵乘法。检查地址计算、权重解包或类型转换是否推迟了下一批 VMEM 加载，再对照带宽和等待时间。
- **计算受限**，例如某些大批量矩阵乘法。检查额外的 VALU 指令能否与 MFMA 重叠，以及相邻 MFMA 的发射间隔是否变长。

如果 $R$ 上升而总耗时下降，额外的地址计算可能换来了更好的数据复用或访存重叠。回到双缓冲的例子，只有把 LDS 和寄存器占用、访存等待与内核耗时放在一起比较，才能判断这次改动是否值得。

---

## 5. 总结

回到开头的矩阵乘法。跟踪 `C` 左上角的一个 `32 × 32` 小块，就能把三条线索连起来。

- **计算怎样拆分？** 整个 Grid 有 768 个 Workgroup。WG0 负责一个 `128 × 256` 的输出块 `C_tile`，其中左上角的 `64 × 128` 子块 `C_acc` 由 WF0 负责。再往下分，WF0 每轮要更新 8 个 `32 × 32` 的小块。
- **数据怎样流动？** 每轮的 A、B 子块通过 LDS 共享。WF0 把需要的片段读入 ArchVGPR，用 MFMA 更新 AccVGPR。以左上角的 `32 × 32` 小块为例，WF0 每轮用 4 条 MFMA 指令更新它，48 轮共用 192 条，最后才把结果写回 HBM。
- **性能怎样判断？** 在这个例子里，24 KiB 的单缓冲允许两个 Workgroup 同时驻留。改用 LDS 双缓冲后，只能驻留一组，却有机会提前加载下一轮输入。究竟哪种更快，要看实际省下了多少等待时间，以及为此占用了多少资源。
