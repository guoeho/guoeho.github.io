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

GPU 怎样把一次大规模矩阵乘法分给众多计算单元？执行一条矩阵乘加指令时，数据又是怎样从显存送到寄存器的？本文以 **AMD Instinct MI325X**（CDNA3 架构）为例，跟踪一次 Tiled GEMM 的执行过程。

如果还不熟悉沿 $M$、$N$ 分块和沿 $K$ 分段累加的原理，可以先读[《图解 Tiled GEMM》](/posts/tiled-gemm/)。

下文聚焦数据搬运与计算，略去缓存内部机制以及取指、译码等细节。

- **第 1–2 节**介绍 GPU 如何分派任务，以及计算单元如何调度线程、搬运数据。
- **第 3 节**跟踪一个输出块的计算过程，直到单条矩阵乘加指令。
- **第 4 节**讨论如何调整分块、让访存与计算重叠，并用性能计数器分析瓶颈。

---

## 1. 从矩阵分块到整张 GPU：Workgroup 如何分发到各 CU

矩阵 $A$ 和 $B$ 的元素以 FP16 存储，乘积以 FP32 累加。取 $M=3072$、$N=8192$、$K=1536$。

$$
\underbrace{A}_{3072\times1536} \times \underbrace{B}_{1536\times8192} = \underbrace{C}_{3072\times8192}
$$

将 $C$ 划分成大小为 $B_M\times B_N$ 的输出块（Tile），其中 $B_M$ 和 $B_N$ 分别表示每个 Tile 的行数和列数。取 $B_M=128$、$B_N=256$，沿 $M$ 维切成 24 份，沿 $N$ 维切成 32 份，共得到 $24\times32=768$ 个可以独立计算的 Tile。

在 HIP 中，一组协作执行任务的线程称为 **Workgroup（线程组）**。我们让一个 Workgroup 负责一个 Tile，因此需要 768 个 Workgroup。

启动矩阵乘法内核（Kernel）时，这些 Workgroup 共同构成一个 **Grid（网格）**。GPU 将每个 Workgroup 分配到一个计算单元（Compute Unit，简称 CU）上执行。

**同一个 Workgroup 的线程可以共享输入数据。** 以一个 $B_M\times B_N$ 的 Tile 为例，暂时忽略缓存，比较以下两种方式的读取量。

- **独立读取。** 每算一个输出元素，都读取 $A$ 的一行和 $B$ 的一列，总共读取 $2 B_M B_N K$ 个元素。
- **共享输入。** 整个 Workgroup 只需将 $A$ 中对应的 $B_M$ 行和 $B$ 中对应的 $B_N$ 列各读一遍，总共读取 $(B_M+B_N)K$ 个元素。

两种方式的读取量之比为 $\frac{2 B_M B_N}{B_M+B_N}$。对一个 $128\times256$ 的 Tile，前者约为后者的 **171 倍**。这是理想情况下的估算，实际显存流量还受缓存命中、不同 Tile 之间的数据复用和访存方式影响。

为了复用输入，Workgroup 可以把数据暂存在 CU 的片上共享存储（Local Data Share，简称 LDS）中。但 $A$ 的 128 行和 $B$ 的 256 列分别占用 384 KiB 和 768 KiB，合计超过 1 MiB，远超**单个 CU 的 64 KiB LDS**。

因此，Workgroup 沿 $K$ 维以 $B_K$ 为步长分段加载输入。第 $t$ 轮加载的两个子矩阵分别是 $A_t$（$B_M\times B_K$）和 $B_t$（$B_K\times B_N$）。各轮的乘积累加到同一个输出块 $C_{\mathrm{tile}}$ 中。这里假设 $K$ 能被 $B_K$ 整除，轮次从 0 开始编号。

$$
C_{\mathrm{tile}} = \sum_{t=0}^{K/B_K-1} A_t B_t
$$

根据 [AMD 的硬件规格](https://rocm.docs.amd.com/en/docs-7.0.1/reference/gpu-arch-specs.html)，MI325X 有 **304 个 CU**。一个 Workgroup 获得执行所需的资源后，就**驻留**在对应的 CU 上，直到执行完毕。每个 CU 能同时驻留多少个 Workgroup，取决于 LDS、寄存器等资源的用量。

![MI325X 的 304 个 CU 经缓存访问 HBM3E。每个 CU 同时驻留两个 Workgroup 时，768 个 Workgroup 中有 608 个驻留，160 个等待派发。](./assets/amd-cdna3-tiled-gemm/gpu-dispatch.svg)

按第 3.3 节的资源预算，每个 CU 最多同时驻留两个 Workgroup。所有 CU 都达到这一上限时，768 个 Workgroup 中有 $304\times2=608$ 个驻留，其余 160 个等待派发。一旦有 CU 释放出足够的资源，GPU 就可以继续派发任务。[HIP 编程模型](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/programming_model.html)不保证 Workgroup 的执行顺序。

所有 CU 都能访问卡上的 256 GiB 高带宽显存（HBM3E）。计算一个 Tile 时，输入数据沿着下面的路径进入寄存器。

$$
\text{显存（HBM）} \longrightarrow \text{共享存储（LDS）} \longrightarrow \text{向量寄存器（VGPR）}
$$

后文用 HBM → LDS 表示从全局内存加载输入到 LDS 的过程，省略了 L2、Infinity Cache 等缓存以及可能的寄存器中转。

---

## 2. 单 CU 硬件架构、核心机制与 HIP 编程模型

从 768 个 Workgroup 中选一个，记作 WG0。它的 256 个线程协作计算一个 $128\times256$ 的 Tile。CDNA3 以 **Wavefront** 为单位调度线程，每个 Wavefront 包含 64 个线程。这样，WG0 正好分成 4 个 Wavefront，记作 WF0 至 WF3。

### 2.1 单 CU 硬件结构与 Load/Store 执行规则

以 WF0 为例，它的 64 个线程各占一个通道（Lane）。**同一个 Wavefront 中的 Lane 共享一条指令流**。执行一条向量指令时，每个有效的 Lane 都对自己的数据执行相同的操作。这就是 **SIMD**（Single Instruction, Multiple Data，单指令多数据）。

一个 CU 有 4 个 SIMD 单元，每个 Wavefront 在其中一个单元上执行。为便于说明，假设 WF0 至 WF3 分别在 SIMD 0 至 3 上执行。

下图中，蓝线表示全局内存与向量寄存器之间的数据通路，绿线表示 LDS 的读写路径。

![单 CU 数据通路。蓝色表示全局内存与 VGPR 之间的传输，绿色表示 LDS 通路，虚线表示绕过 VGPR 的直接加载。](./assets/amd-cdna3-tiled-gemm/cu-data-paths.svg)

沿着图中的箭头，WG0 从加载输入到完成矩阵乘加要经过三步。

1. **加载输入。** 向量访存单元（VMEM）负责访问全局内存。常见的做法是先把输入读入 VGPR，再用 `ds_write` 写入 LDS。部分加载指令也能绕过 VGPR 直接写入 LDS（图中右侧的虚线）。
2. **读取共享数据。** 每个 Wavefront 用 `ds_read` 从 LDS 读出自己需要的输入片段，存入所在 SIMD 的 VGPR。
3. **执行乘加。** 矩阵计算单元（Matrix Core）执行矩阵乘加指令（MFMA），从寄存器取数并将结果累加到寄存器中。

图中的向量算术逻辑单元（VALU）负责加法、位运算等通用向量运算。循环计数、基址计算和分支控制等各 Lane 共有的工作可以交给标量单元处理。

这三步之间存在数据依赖。等待输入时，调度器仍能发射其他已经就绪的指令。

### 2.2 VGPR 结构与 64-Lane 向量执行

一个 VGPR 有 64 个 32 位槽位，**每个 Lane 对应一个槽位**。因此，WF0 的 64 个 Lane 可以在同一个 VGPR 中各存一个 FP32 值。每个 VGPR 占 256 字节，每个 SIMD 的 512 个 VGPR 共占 128 KiB，一个 CU 的 4 个 SIMD 合计有 512 KiB 向量寄存器空间。

根据 [CDNA3 指令集手册第 3.6.4 节](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf)，一个 Wavefront 最多可使用 512 个向量寄存器，分为两类，每类最多 256 个。

- **ArchVGPR**（`v0 ~ v255`）：通用向量寄存器，用于访存和常规向量运算，也用于存放 MFMA 的输入操作数。
- **AccVGPR**（`a0 ~ a255`）：矩阵累加寄存器，本例用它保存 MFMA 的矩阵累加结果。

两类寄存器共用所在 SIMD 的寄存器空间。考虑到硬件的分配粒度，本文按 8 的倍数估算每个 Wavefront 的 VGPR 用量。

执行 `v_add_f32 v2, v0, v1` 时，Lane $i$ 从 `v0` 和 `v1` 的第 $i$ 个槽位取数，相加后写入 `v2` 的同一位置。跨 Lane 交换数据则需要额外的指令或共享存储。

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

槽位的宽度固定为 32 位，数据类型决定了每个 Lane 怎样使用这些槽位。

- **宽于 32 位**的值要跨寄存器存放。例如，FP64 或 64 位地址需要两个连续的 VGPR，每个 Lane 用两个对应的槽位分别保存低 32 位和高 32 位。
- **窄于 32 位**的值可以打包（pack）。例如，一个 Lane 可以把 2 个 FP16 或 4 个 FP8 放进同一个槽位，供支持这种布局的指令使用。

一条指令覆盖 64 个 Lane，执行单元可以分批处理。以宽度为 16 的 VALU 为例，按每周期处理 16 个 Lane 估算，一条普通向量指令分 4 批执行。实际延迟还取决于指令类型和数据依赖。

同一条指令能完成多少次乘加，还取决于每个 Lane 处理几个数。下表中的三条指令都计算 `dst = src0 × src1 + src2`，假设 64 个 Lane 全部有效。

<div class="wide-table">

| 指令           | 每个操作数占用的 VGPR | 每个 Lane 的数据            | 每个 Wavefront 的乘加次数 |
| :------------- | :-------------------- | :-------------------------- | ------------------------: |
| `v_fma_f32`    | 1 个                  | 1 个 FP32（32 位）          |                    **64** |
| `v_fma_f64`    | 连续 2 个             | 1 个 FP64（64 位）          |                    **64** |
| `v_pk_fma_f32` | 连续 2 个             | 2 个独立的 FP32（共 64 位） |                   **128** |

</div>

后两条指令都使用寄存器对，但对数据的解释不同。`v_fma_f64` 把两个 32 位槽位当成同一个 FP64 的低位和高位，`v_pk_fma_f32` 则分别计算 `v6 = v0 × v2 + v4` 和 `v7 = v1 × v3 + v5`。

```text
v_fma_f32     v3,     v0,     v1,     v2
v_fma_f64     v[6:7], v[0:1], v[2:3], v[4:5]
v_pk_fma_f32  v[6:7], v[0:1], v[2:3], v[4:5]
```

如果同一 Lane 内的两次 FP32 运算彼此独立，编译器就有机会使用 `v_pk_add_f32`、`v_pk_mul_f32` 或 `v_pk_fma_f32` 等打包指令。若第二次运算依赖第一次的结果，就无法这样合并。打包能提高单条指令的运算量，实际加速效果还取决于数据布局和寄存器压力。

在 CDNA3 上，**通常把每个 Workgroup 的线程数设为 64 的倍数**，以免最后一个 Wavefront 因线程不足而空出部分 Lane。

例如，一个 Workgroup 如果只有 80 个线程，仍需两个 Wavefront。第一个用满 64 个 Lane，第二个只有 16 个 Lane 有效，另外 48 个被执行掩码（`EXEC`）屏蔽。由于**寄存器按整个 Wavefront 分配**，这 48 个 Lane 对应的寄存器槽位即使闲置，也无法分给其他 Wavefront。

### 2.3 单 SIMD 的 8 个 PC 槽位：通过 Wavefront 调度隐藏访存延迟

同一个 Wavefront 的 64 个 Lane 共用一个程序计数器（PC），记录下一条要执行的指令。每个 SIMD 有 **8 个 PC 槽位**，分别保存最多 8 个 Wavefront 的执行位置和运行状态。

实际能驻留多少个 Wavefront，还要看寄存器用量。例如，每个 Wavefront 都需要 128 个 VGPR 时，512 个 VGPR 只能容纳 $512/128=4$ 个 Wavefront，剩下的 4 个 PC 槽位只能空着。

假设同一个 SIMD 上驻留着两个 Wavefront，分别记作 Wave A 和 Wave B。

1. Wave A 通过 VMEM 发起一次 HBM 加载，数据可能要经过数百个时钟周期才能返回。如果下一条指令依赖这批数据，Wave A 就得等待。
2. 此时，只要 Wave B 的下一条指令就绪且执行单元可用，调度器就可以发射这条指令。
3. 数据返回后，Wave A 可以继续执行。两个 Wavefront 的状态和寄存器内容始终保留在硬件中，切换时**无需保存和恢复寄存器内容**。

这样，SIMD 就能利用等待数据的时间完成其他工作，从而**隐藏访存延迟**。如果所有驻留的 Wavefront 都在等待，SIMD 仍可能空闲。

### 2.4 片上共享存储 LDS：32 个 Bank、Bank Conflict 与 Bank Broadcast

每个 SIMD 都有独立的寄存器空间，SIMD 0 无法直接读取 SIMD 1 的 VGPR。WF0 和 WF1 如果要复用同一份输入，可以把它放在 LDS 中。CU 按 Workgroup 分配 LDS，**同一个 Workgroup 的 Wavefront 共享同一段 LDS**，不同 Workgroup 使用的地址区间互不重叠。

LDS 划分为 **32 个独立的存储体（Bank）**，可以并行响应多个 Lane 的请求。每个 Bank 宽 4 字节，按每周期响应一个独立地址估算，LDS 的理论峰值带宽为 $32\times4=128$ 字节/周期。

下图把 32 个 Bank 记作 B0 到 B31。从地址 0 开始，每连续 4 字节映射到一个 Bank。排完一轮后回到 B0，因此相隔 128 字节的地址会落在同一个 Bank。

```text
  LDS Bank Mapping (bank_id = (byte_addr / 4) % 32, wraps every 128 Bytes)

  Bank:     B0         B1         B2       ...       B31
        +----------+----------+----------+-----+----------+
  Row 0 |   0..3   |   4..7   |  8..11   | ... | 124..127 |  <- 128 B
  Row 1 | 128..131 | 132..135 | 136..139 | ... | 252..255 |  <- 128 B
  Row 2 | 256..259 | 260..263 | 264..267 | ... | 380..383 |  <- 128 B
        +----------+----------+----------+-----+----------+
```

各个 Bank 可以同时访问不同的行。例如，B0、B1、B2 可以分别访问第 0、1、2 行。判断是否发生冲突，关键要看**同一批请求是否落在同一 Bank 的不同地址**。

按 [ROCm Compute Profiler 的管线模型](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-10.2.0/conceptual/cdna/pipeline-descriptions.html)，4 个 SIMD 两两共用一个 LDS 端口。每个端口每周期可向 SIMD 返回 **64 B** 数据，两个端口合计可达 128 B/cycle。以 `ds_read_b32` 为例，每个 Lane 读 4 B，一个端口每周期能返回 16 个 Lane 的数据。这里说的是带宽，不代表一条读取指令只需一个周期就能完成。

以下用 16 个 Lane 同时读取 32 位数据的例子比较三种访问模式。对于更宽的指令，判断冲突时要按[具体指令的访问阶段](https://rocm.docs.amd.com/projects/composable_kernel/en/develop/conceptual/ck_tile/hardware/lds_bank_conflicts.html)重新分组。

#### 1. 无冲突访问（Conflict-Free）

16 个 Lane 同时访问**互不相同的 Bank**。例如，连续 16 个 FP32 元素的起始地址依次为 $0,4,8,\ldots,60$，分别落在 B0 到 B15。此时没有 Bank 冲突，理论上可以用满该端口的返回带宽。

#### 2. Bank Broadcast（广播读取）

多个 Lane 同时读取**同一地址上的 4 字节数据**。例如，Lane 0 到 Lane 15 都读取地址 0 时，硬件只需从 B0 读取一次，就可以把结果广播给所有请求该地址的 Lane。

#### 3. Bank Conflict（存储体冲突，访问串行化）

多个 Lane 同时访问**同一 Bank 中的不同地址**。例如，矩阵的每行有 32 个 FP32 元素，恰好占 128 字节。假设矩阵从地址 0 开始存放，让 16 个 Lane 分别读取连续 16 行的第 0 列，访问地址就依次相差 128 字节。

这 16 个地址全都落在 B0，形成 **16-way Bank Conflict**。按每个 Bank 每周期服务一个地址估算，这批请求要分 16 次处理，有效带宽只有无冲突时的 $1/16$。整个内核的耗时还取决于其他指令能否与访存重叠。

为了让同一列的元素分散到不同的 Bank，可以调整矩阵在 LDS 中的存储布局。读写双方都要遵循**同一套地址映射规则**。下面比较两种常见做法。

- **Padding（行末补齐）**。在每行末尾多留 4 字节，使行跨度从 128 字节增至 132 字节（相当于 33 个 FP32）。这样，相邻两行中同一列的元素就会错开一个 Bank。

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

  此时第 $r$ 行第 0 列对应的 Bank 编号为 $(33r)\bmod 32 = r\bmod 32$。16 个 Lane 的请求恰好分散到 B0 至 B15。

- **Swizzle（行内错位重排）**。Padding 会额外占用 LDS 容量，也可能破坏向量化访存所需的地址对齐。另一种做法是保持行号不变，用行号与列号按位异或来确定实际存储的列号，即 `new_col = col ^ row`。这种重排**无需额外的 LDS 空间**。以 4 个 Bank 和一个 $4\times4$ 的矩阵为例。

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

  重排后，**按行写入和按列读取都不会发生冲突**。同一行内，不同列号与相同行号异或后仍然互不相同。例如，第 1 行的 4 个元素依次写入 B1、B0、B3、B2。再看原矩阵的第 0 列，它的 4 个元素分别落在 B0、B1、B2、B3，可以并行读取。

  推广到每行 32 个 FP32 的矩阵时，读写两端都可以用 `col ^ (row & 31)` 计算实际列号。这样，第 0 至 15 行的第 0 列会分散到 B0 至 B15。即使行号超过 31，重排后的列号也不会越过行边界。

### 2.5 小结：硬件结构与 HIP 编程模型的对应关系

下表汇总了从单个线程到一次内核启动的对应关系，并列出 CUDA 中相近的概念。

<div class="wide-table">

| HIP                         | CUDA                    | CDNA3 硬件                       | 关键约束与能力                                         |
| :-------------------------- | :---------------------- | :------------------------------- | :----------------------------------------------------- |
| **Work-item**<br>（Thread） | Thread                  | 1 个 Lane                        | 每个 VGPR 中占用一个 32 位槽位                         |
| **Wavefront**<br>（Wave64） | Warp<br>（32 线程）     | 64 个 Lane，共用 1 个 PC 槽位    | 共享指令流，是硬件调度的基本单位                       |
| **Workgroup**               | Thread Block<br>（CTA） | 同一 CU 内的一个或多个 Wavefront | 同一个 Workgroup 的线程共享 LDS，可用 `s_barrier` 同步 |
| **Grid**                    | Grid                    | 可用全卡 304 个 CU               | 包含一次内核启动的所有 Workgroup，执行顺序由硬件决定   |

</div>

---

## 3. 完整执行示例：Tiled GEMM 的 48 轮 K-loop 如何在单 CU 内运行

WG0 负责一个 $128\times256$ 的 Tile，即 $B_M=128$、$B_N=256$。沿 $K$ 维以 $B_K=32$ 为步长，每轮加载一对输入块并将乘积累加到这个 Tile 上。这个循环称为 **K-loop**。

沿 $K$ 维共有 1536 个元素，按每轮 32 个划分，K-loop 共执行 **48 轮**，编号为 $t=0,1,\ldots,47$。第 $t$ 轮从索引 $32t$ 开始，沿 $K$ 维取连续的 32 个位置。

- 从 $A$ 中取对应的 32 列，得到 $A_t$，大小为 $128\times32$，以 FP16 存储占 8 KiB。
- 从 $B$ 中取对应的 32 行，得到 $B_t$，大小为 $32\times256$，以 FP16 存储占 16 KiB。

WG0 用同一块 **24 KiB 的 LDS 缓冲区**存放每轮的 $A_t$ 和 $B_t$，这种安排称为**单缓冲**。

[第 3.4 节](#34-全局总览从整张-gpu-到单条-mfma-的四层对应)用一张图展示了从整张 GPU 到单条 MFMA 指令的分工。

### 3.1 4 个 SIMD 的计算分工与片上存储布局

每轮计算 $A_tB_t$ 时，**4 个 Wavefront 各负责一个象限**。将 $A_t$ 按行分成上下两个 $64\times32$ 的子块，将 $B_t$ 按列分成左右两个 $32\times128$ 的子块。两两相乘，恰好得到这四个象限。

$$
A_t B_t = \begin{bmatrix} A_{\mathrm{top}} \\ A_{\mathrm{bot}} \end{bmatrix} \begin{bmatrix} B_{\mathrm{left}} & B_{\mathrm{right}} \end{bmatrix} = \begin{bmatrix} A_{\mathrm{top}} B_{\mathrm{left}} & A_{\mathrm{top}} B_{\mathrm{right}} \\ A_{\mathrm{bot}} B_{\mathrm{left}} & A_{\mathrm{bot}} B_{\mathrm{right}} \end{bmatrix}
$$

每个 Wavefront 在 48 轮中始终更新 $C_{\mathrm{tile}}$ 的同一个 $64\times128$ 子块，记作 $C_{\mathrm{acc}}$。它用到的两个输入子块记作 $A_{\mathrm{sub}}$ 和 $B_{\mathrm{sub}}$。例如，图中的 WF0 读取 $A_{\mathrm{top}}$ 和 $B_{\mathrm{left}}$，负责左上象限。

![WF0 至 WF3 分别在 SIMD 0 至 3 上累加左上、右上、左下、右下的 64 × 128 子块。同一行共享 A，同一列共享 B。](./assets/amd-cdna3-tiled-gemm/simd-tile-layout.svg)

WF0 负责的 $64\times128=8192$ 个 FP32 累加值由 64 个 Lane 分担，每个 Lane 负责 128 个。一个 AccVGPR 能为每个 Lane 保存一个 FP32 值，因此 WF0 在整个 K-loop 期间需要 **128 个 AccVGPR**。其余 3 个 Wavefront 的用量相同。

同一行的两个象限共用 $A_t$ 的一半，同一列的两个象限共用 $B_t$ 的一半。例如，WF0 和 WF1 都读 $A_{\mathrm{top}}$，WF0 和 WF2 都读 $B_{\mathrm{left}}$。**把输入放在 LDS 中共享**，WG0 每轮只需从全局内存加载一次 $A_t$ 和 $B_t$。

每个 Wavefront 只更新自己的 $C_{\mathrm{acc}}$，无需与其他 Wavefront 交换结果。因此，**累加值可以一直留在 AccVGPR 中**，省去每轮通过 LDS 读写中间结果的开销。

### 3.2 单个 Workgroup（WG0）的 48 轮 K-loop 执行流程

WG0 负责的 Tile 决定了它读取 $A$ 的哪 128 行和 $B$ 的哪 256 列。**这 128 行和 256 列在整个 K-loop 中保持不变。**

图中高亮的是 $t=12$ 时的输入。起始索引为 $32\times12=384$，因此 $A_{12}$ 取第 384 至 415 列，$B_{12}$ 取第 384 至 415 行（从 0 开始编号）。

![WG0 将 A 的列和 B 的行各切成 48 段。以 t = 12 为例，两者都取 K 索引 384 到 415，乘积累加到同一个输出块 C_tile。](./assets/amd-cdna3-tiled-gemm/k-loop-slices.svg)

#### 1. 循环前初始化

进入循环前，4 个 Wavefront 各自将保存累加结果的 128 个 AccVGPR 清零。

#### 2. 48 轮 K-loop 主循环

下面跟踪第 $t$ 轮中 4 个 Wavefront 的执行过程。

##### Step A：分工加载（HBM → LDS）

WG0 的 4 个 Wavefront 按行分工，将 $A_t$ 和 $B_t$ 从 HBM 搬入 LDS。每行只搬一次。

- $A_t$ 共 128 行，每个 Wavefront 搬 32 行（2 KiB），平均每个 Lane 加载 32 B。
- $B_t$ 共 32 行，每个 Wavefront 搬 8 行（4 KiB），平均每个 Lane 加载 64 B。

以 WF0 为例，它只搬运 $A_t$ 的前 32 行，计算时却要用到前 64 行。因此，它还得等另一个 Wavefront 把第 32 至 63 行写入 LDS。

如果先将数据加载到 VGPR，再用 `ds_write` 写入 LDS，需要分两步处理这些依赖。

1. **等待访存完成。** 每个 Wavefront 用 `s_waitcnt` 等待数据读入 VGPR，再执行 `ds_write`，随后用 `s_waitcnt` 等待相关的 LDS 写入完成。
2. **Workgroup 同步。** 每个 Wavefront 随后执行 `s_barrier`。等 WG0 的 4 个 Wavefront 都到达这个同步点，才能继续执行。

这两步缺一不可。`s_barrier` 本身不等待访存完成，单靠 `s_waitcnt` 也无法保证其他 Wavefront 已写完数据。具体机制见 [CDNA3 指令集手册第 4.3、4.4 节](https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/instruction-set-architectures/amd-instinct-mi300-cdna3-instruction-set-architecture.pdf#page=27)。

##### Step B：读取与矩阵乘加（LDS → VGPR → MFMA → AccVGPR）

加载时，每个 Wavefront 只搬运了 $A_t$ 和 $B_t$ 各自的四分之一。计算时，它要从 LDS 读取两者各自的一半，即第 3.1 节的 $A_{\mathrm{sub}}$ 和 $B_{\mathrm{sub}}$，用来更新 $C_{\mathrm{acc}}$。

每个 Wavefront 每轮要完成一次规模为 $64\times128\times32$ 的矩阵乘加。这里三个数依次对应 $M$、$N$、$K$ 维的长度。CDNA3 的 FP16 MFMA 指令支持的矩阵尺寸包括 $32\times32\times8$ 和 $16\times16\times16$。

以 `v_mfma_f32_32x32x8_f16` 为例，每条指令更新一个 $32\times32$ 的输出块，沿 $K$ 维推进 8 个元素。因此，Wavefront 还要在**指令层面再做一次分块**。

- 沿 $M$、$N$ 划分输出。将 $64\times128$ 的 $C_{\mathrm{acc}}$ 切成 $2\times4=8$ 个大小为 $32\times32$ 的小块。
- 沿 $K$ 分段累加。本轮的 $B_K=32$，每个小块都要分 $32/8=4$ 段计算。每段用一条 MFMA 指令将 $32\times8$ 和 $8\times32$ 的输入片段相乘，结果累加到同一个小块中。

每轮要更新 8 个小块，每块需要 4 条指令，因此每个 Wavefront 共需发射 **32 条 MFMA 指令**。Matrix Core 无法直接读取 LDS，Wavefront 要先用 `ds_read` 分批把输入片段读入 ArchVGPR。随后，MFMA 指令从寄存器取数，将结果累加到 AccVGPR 中。这 32 条指令合起来完成一次子块更新。

$$
C_{\mathrm{acc}} \leftarrow C_{\mathrm{acc}} + A_{\mathrm{sub}} B_{\mathrm{sub}}
$$

除了 128 个 AccVGPR，每个 Wavefront 还需要 ArchVGPR 暂存输入片段、各 Lane 的访存地址等中间值。具体数量取决于编译结果。这里假设需要 32 个 ArchVGPR，两类寄存器合计占用所在 SIMD 的 **160 个 VGPR**。

##### Step C：复用 LDS 前的同步

下一轮还要使用同一块 LDS 缓冲区。如果 WF0 提前写入 $A_{t+1}$，就可能覆盖其他 Wavefront 尚未读完的 $A_t$。因此，WG0 的 4 个 Wavefront 在本轮结束时再次执行 `s_barrier`，确保所有 Wavefront 都读完当前输入后再覆盖缓冲区。

#### 3. 收尾写回（Epilogue，AccVGPR → HBM）

48 轮循环中，$C_{\mathrm{acc}}$ 始终保存在 AccVGPR 中。循环结束后，4 个 Wavefront 将各自的 $64\times128$ 个结果并行写回 HBM，合起来就是 WG0 负责的整个输出块 $C_{\mathrm{tile}}$。如果算子还融合了加偏置（bias）、逐元素激活或量化等操作，也可以在写回前直接在寄存器中完成。随后 WG0 退出，释放占用的 LDS、VGPR 和 PC 槽位。

### 3.3 单 CU 内的两层并发：4 个 SIMD 横向并行与多 PC 槽位纵向切换

WG0 的 Wavefront 等待输入或同步时，Matrix Core 可能空闲。此时，如果同一个 CU 还能容纳另一个 Workgroup，调度器就有机会利用这些空隙。

WG0 占用 24 KiB LDS，CU 还剩 40 KiB。每个 SIMD 上驻留着一个 Wavefront，占用 160 个 VGPR 和一个 PC 槽位，还剩 352 个 VGPR 和 7 个槽位。**这些资源足以再容纳一个 Workgroup**，记作 WG1。

下表每列对应一个 SIMD，每行对应一个 PC 槽位编号。WG0 和 WG1 的 Wavefront 都从 WF0 开始编号。例如，WG1-WF0 表示 WG1 中的第一个 Wavefront。

| PC 槽位 | SIMD 0  | SIMD 1  | SIMD 2  | SIMD 3  |
| :-----: | :-----: | :-----: | :-----: | :-----: |
|    0    | WG0-WF0 | WG0-WF1 | WG0-WF2 | WG0-WF3 |
|    1    | WG1-WF0 | WG1-WF1 | WG1-WF2 | WG1-WF3 |
|   2–7   |  空闲   |  空闲   |  空闲   |  空闲   |

- **横向看一行**，同一个 Workgroup 的 4 个 Wavefront 在 4 个 SIMD 上并行计算一个 Tile 的四个象限。
- **纵向看一列**，以 SIMD 0 为例，WG0-WF0 和 WG1-WF0 同时驻留。当 WG0-WF0 等待访存或同步时，调度器可以发射 WG1-WF0 的就绪指令。两者的矩阵乘加和访存也有机会重叠，具体取决于指令类型、数据依赖和执行资源。

此时每个 SIMD 还有 6 个空闲槽位，但 WG0 和 WG1 已经占用 48 KiB LDS。**剩余的 16 KiB LDS 不足以容纳第三个 Workgroup。**

如果把每个 Workgroup 的线程数增加到 512，8 个 Wavefront 均匀分布在 4 个 SIMD 上，就会在每个 SIMD 上占用 2 个槽位。此时还要重新估算每个 Wavefront 的寄存器用量。

### 3.4 全局总览：从整张 GPU 到单条 MFMA 的四层对应

沿着图中高亮的部分，从整张 GPU 逐级放大到 WG0、WF0，最后看一条 MFMA 指令更新的 $32\times32$ 个结果。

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
    输出矩阵 C 分成 24 × 32 个 Tile。每个 CU 驻留两个 Workgroup 时，768 个 Workgroup 中有 608 个驻留，160 个等待派发。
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
    4 列对应 4 个 SIMD，8 行对应 8 个 PC 槽位。WG0 和 WG1 各占一行。WG0 的 MFMA 可以与 WG1 的访存或向量运算重叠执行。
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
    <span class="mt-1.5 block text-sm text-accent"><span class="inline-block">加载到 LDS → 同步</span> <span class="inline-block">→ 4 路 MFMA → 同步</span></span>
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

---

## 4. 结合硬件模型理解算子优化与 Kernel Profiling

第 3 节中，LDS 容量限制了每个 CU 能同时驻留的 Workgroup 数量。调整 Tile 大小或增加缓冲区后，限制因素可能随之改变。

### 4.1 从硬件资源约束到理论驻留率（Occupancy）

每个 Workgroup 在 4 个 SIMD 上各驻留一个 Wavefront。假设其他资源充足，分别计算 PC 槽位、VGPR 和 LDS 允许同时驻留的 Workgroup 数量，**取三者的最小值**。

$$
\text{Resident WGs per CU} = \min\left(\underbrace{\vphantom{\left\lfloor\frac{1}{2}\right\rfloor}\qquad 8\qquad}_{\text{PC 槽位上限}},\ \underbrace{\left\lfloor\frac{512}{\text{VGPR/Wave}}\right\rfloor}_{\text{VGPR 上限}},\ \underbrace{\left\lfloor\frac{64\text{ KiB}}{\text{LDS/WG}}\right\rfloor}_{\text{LDS 上限}}\right)
$$

代入第 3 节的参数，PC 槽位、VGPR 和 LDS 对应的上限分别为 $8$、$\lfloor512/160\rfloor=3$ 和 $\lfloor64/24\rfloor=2$，所以每个 CU 最多同时驻留 **2 个 Workgroup**。

**理论驻留率（Occupancy）**是指在给定资源用量下，最多能驻留的 Wavefront 数占硬件上限的比例。这里每个 SIMD 最多能驻留 2 个 Wavefront，硬件上限为 8 个，因此理论驻留率为 $2/8=25\%$。

对实际内核做估算时，要使用编译后确定的寄存器和 LDS 分配量，并考虑分配粒度、标量寄存器（SGPR）等其他约束。运行期间的平均驻留率还会受到任务规模和收尾阶段的影响。

> [!TIP] 核心结论（驻留率与性能）
> **驻留率越高，性能未必越好。** 更多的 Wavefront 能给调度器提供更多选择。如果每个 SIMD 驻留 2–4 个 Wavefront 就能隐藏大部分延迟，继续缩小 Tile 可能降低数据复用率。强行压低寄存器用量还可能导致寄存器溢出，增加额外的访存开销。最终要看内核耗时。

### 4.2 Tile 调优：约束权衡与参数搜索空间

调整 Tile 时，需要在**输入复用、驻留率和整卡并行度**之间权衡。先看影响输出块大小的 $B_M$、$B_N$ 和决定每轮计算深度的 $B_K$。

- **增大 $B_M$ 或 $B_N$**。第 1 节推导的复用比 $\frac{2 B_M B_N}{B_M + B_N}$ 随之增大。但在 $B_K$ 和线程数不变时，更大的输出块通常需要更多累加寄存器和 LDS。输出块的数量也会减少，可能导致部分 CU 无任务可做。
- **减小 $B_M$ 或 $B_N$**。同一个矩阵能分给更多 Workgroup 计算，单个 Workgroup 占用的资源通常也更少。代价是输入复用率下降，同一份数据可能被更多 Workgroup 重复加载。
- **改变 $B_K$**。固定 $B_M$ 和 $B_N$ 后，增大 $B_K$ 会让每轮的计算量和输入数据量同比例增加，复用比保持不变。变化的是每轮搬运的数据量、K-loop 轮数以及同步和预取的安排。

例如，将 $B_K$ 从 32 增大到 64，K-loop 就从 48 轮减到 24 轮。按前面的 FP16 输入和单缓冲布局，每个 Workgroup 所需的 LDS 从 24 KiB 增至 48 KiB。输出块仍为 $128\times256$，每个 Wavefront 要保留的 FP32 累加值数量也没有变化。

最合适的配置取决于硬件、矩阵尺寸和算子本身的开销。例如，权重解包、融合激活函数都可能改变寄存器需求。大模型推理中，权重维度 $N$ 与 $K$ 往往固定，$M$ 却可能从几十变化到数千。

- $M$ 较小时，可以先减小 $B_M$。如果分块后仍不足 304 个 Workgroup，还可以尝试 **Split-K**。沿 $K$ 维把同一个 Tile 的计算分给多个 Workgroup，再将各自算出的部分和相加。只有提高并行度的收益超过额外的归约开销，Split-K 才能提速。
- $M$ 较大、Workgroup 已经足够多时，可以尝试增大输出 Tile，提高片上复用率。

一种常见做法是针对目标 GPU 和常用的 $M$ 区间，离线实测候选配置（Autotuning），生成查找表供运行时选用。

除了 $B_M$、$B_N$ 和 $B_K$，还有三个参数需要配合调节。

- **每个 Workgroup 的线程数**。以 $256\times256$ 的输出块为例，256 个线程对应 4 个 Wavefront，平均分工时每个 Wavefront 需要 256 个 AccVGPR。增加到 512 个线程后，8 个 Wavefront 分担同样的输出，每个只需 128 个 AccVGPR。如果输出块太小，也可能无法给每个 Wavefront 分到一个完整的 MFMA 输出块。
- **MFMA 指令形状**。以 FP16 的 $16\times16\times16$ 和 $32\times32\times8$ 为例。当 $B_M = 16$ 且不做填充时，前者能直接匹配输出高度。两者都能用时，还需比较指令条数、寄存器占用和实测吞吐。
- **软件流水线深度**。提前加载后续轮次的输入，就有机会让数据搬运与当前轮的计算重叠。具体做法见[第 4.3 节](#43-软件流水线双缓冲何时值得用)。

### 4.3 软件流水线：双缓冲何时值得用？

第 3 节的单缓冲实现中，必须等所有 Wavefront 读完本轮输入，才能覆盖 LDS 中的数据。如果希望在本轮计算时就预取下一轮输入，可以在 LDS 中再留一块缓冲区。

仍取 $B_K=32$，为每个 Workgroup 分配两块各 24 KiB 的缓冲区。用 Buffer 0 中的数据计算第 $t$ 轮时，提前将第 $t+1$ 轮的输入加载到 Buffer 1。等新数据就绪且同一个 Workgroup 的所有 Wavefront 都完成同步后，两块缓冲区交换用途。这就是 **LDS 双缓冲**。

![固定 BK = 32，单缓冲交替加载与计算，双缓冲在计算本轮时预取下一轮。横轴为示意时间，不代表实测耗时。](./assets/amd-cdna3-tiled-gemm/lds-pipeline.svg)

第 4.2 节将 $B_K$ 从 32 增至 64，这里则将缓冲区数量从 1 增至 2。两种做法都让每个 Workgroup 的 LDS 用量增至 48 KiB，但对 K-loop 轮数的影响不同。下表仅考虑 LDS 容量对驻留数量的限制。

| 配置               | K-loop 轮数 | 每个 Workgroup 的 LDS 用量 | 每个 CU 最多驻留的 Workgroup 数 |
| :----------------- | ----------: | -------------------------: | ------------------------------: |
| $B_K = 32$，单缓冲 |          48 |                     24 KiB |                               2 |
| $B_K = 64$，单缓冲 |          24 |                     48 KiB |                               1 |
| $B_K = 32$，双缓冲 |          48 |                     48 KiB |                               1 |

双缓冲让每个 CU 能同时驻留的 Workgroup 从两个减到一个。能否提速，取决于**预取节省的等待时间**能否抵消**并发度降低带来的损失**。如果还要暂存反量化后的中间张量，剩余的 16 KiB 可能不够用，额外的 LDS ↔ VGPR 搬运也可能抵消收益。

用 Triton 调优时，`num_stages` 表示流水线级数。比较 `num_stages=1` 和 `num_stages=2` 时，不能只看参数就断定 LDS 用量翻倍。[AMD 对 MI300X 上 GEMM 的分析](https://rocm.blogs.amd.com/software-tools-optimization/scheduling_memory_ops_gfx942/README.html)展示了另一种安排：只用一块 LDS，交替使用不同的 VGPR 暂存预取的数据。此时要特别留意寄存器压力。

### 4.4 Kernel Profiling：如何区分计算和访存瓶颈

假设改用双缓冲后，内核反而变慢了。可以从两个角度排查，看看**实际传输了多少数据**，以及**为了预取多执行了多少条指令**。

用 `rocprofv3` 等工具分析时，可以先看下面四类计数器。它们分别记录内存请求或指令数量，结合耗时和等待周期才能判断瓶颈。名称和统计口径参考 [AMD 的 MI300 系列计数器说明](https://rocm.docs.amd.com/en/docs-10.2.0/reference/gpu-arch/mi300-mi200-performance-counters.html)，实际采集时以目标 GPU 和工具版本为准。

<div class="wide-table">

| 计数器                                       | 统计对象                         | 指标解读注意事项                                              |
| :------------------------------------------- | :------------------------------- | :------------------------------------------------------------ |
| `TCC_EA0_RDREQ_DRAM`<br>`TCC_EA0_WRREQ_DRAM` | 从 L2 发往本地 HBM 的读写请求    | 估算带宽还需要请求大小和耗时                                  |
| `SQ_INSTS_VMEM`<br>`SQ_INSTS_LDS`            | CU 发射的向量访存指令和 LDS 指令 | VMEM 可能命中缓存，指令数无法直接换算成 HBM 流量              |
| `SQ_INSTS_MFMA`                              | 发射的矩阵乘加指令               | 结合指令形状可推算运算量，单看条数无法得出 Matrix Core 利用率 |
| `SQ_INSTS_VALU`                              | 向量算术逻辑指令，**包含 MFMA**  | 估算非矩阵向量指令数时要减去 MFMA                             |

</div>

**先看访存。** 同样数量的 VMEM 指令，缓存命中率不同，L2 向外发出的请求数就可能不同。请求数相同，传输的字节数也未必相同。例如，[L2 与 Infinity Fabric 的接口](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/docs-10.2.0/conceptual/cdna/l2-cache.html)同时支持 32 B 和 64 B 的请求。估算带宽时，要先确认请求的目的地、大小和统计位置。

**再看计算。** 取同一次内核执行中统计范围一致的两个计数器读数。当 `SQ_INSTS_MFMA` 大于零时，可以算出每条 MFMA 平均伴随多少条非矩阵 VALU 指令：

$$
R = \frac{\text{SQ\_INSTS\_VALU} - \text{SQ\_INSTS\_MFMA}}{\text{SQ\_INSTS\_MFMA}}
$$

例如，总 VALU 计数为 120，MFMA 计数为 80 时，$R=0.5$，即平均每两条 MFMA 伴随一条其他 VALU 指令。这个比值反映的是**指令数量之比**，无法直接推算两类指令各占多少执行时间。

在 CDNA3 上，MFMA 通过 VALU 路径发射，部分执行周期可以与其他向量运算重叠。具体能重叠多少取决于指令类型和数据依赖。比较相同问题规模、相同 MFMA 形状的实现时，如果 $R$ 上升且内核变慢，可以分两种情况排查：

- **访存受限**，例如某些小批量矩阵乘法。检查地址计算、权重解包或类型转换是否推迟了下一批 VMEM 加载，再对照带宽和等待时间。
- **计算受限**，例如某些大批量矩阵乘法。检查额外的 VALU 指令能否与 MFMA 重叠，以及相邻 MFMA 的发射间隔是否变长。

如果 $R$ 上升而总耗时下降，额外的地址计算可能换来了更好的数据复用或访存重叠。回到双缓冲的例子，判断预取是否值得，还要结合 LDS 和寄存器占用、访存等待时间以及内核总耗时。

---

## 5. 总结

- **计算怎样拆分？** 768 个 Workgroup 各负责一个 $128\times256$ 的 Tile。每个 Workgroup 的 4 个 Wavefront 各自累加一个 $64\times128$ 的子块，再将它拆成 8 个 $32\times32$ 的小块来计算。
- **数据怎样流动？** 每轮的输入先加载到 LDS，供同一个 Workgroup 的 4 个 Wavefront 共享。每个 Wavefront 用 MFMA 更新保存在 AccVGPR 中的累加值。每个 $32\times32$ 的小块每轮需要 4 条 MFMA 指令，48 轮共需 192 条，最后才把结果写回 HBM。
- **性能怎样判断？** 采用单缓冲时，每个 CU 能同时驻留两个 Workgroup。改用双缓冲后，每个 CU 只能驻留一个 Workgroup，但可以提前加载下一轮输入。究竟哪种更快，要看实际省下了多少等待时间，以及为此占用了多少资源。
