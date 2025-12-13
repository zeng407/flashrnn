// Copyright 2024 NXAI GmbH, All Rights Reserved
// Author: Korbinian Poeppel
// Adapted from the haste library
//
// See:
// Copyright 2020 LMNT, Inc. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// fused kernel using 16x16x16 MM

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>

#include "../util/blas.h"
#include "../util/cuda_error.h"
#include "../util/inline_ops.cuh"
#include "flashrnn.h"
#include <cooperative_groups.h>
#include <driver_types.h>
#include <mma.h>
#include <stdio.h>

#ifndef _FLASHRNN_POINTWISE_INCLUDED
#include "flashrnn_fused_pointwise_base.cuh"
#endif

// 基本數學宏定義
#define CEIL_DIV(a, b) (((a) + (b)-1) / (b))  // 向上取整除法
#define MAX(a, b) (((a) > (b)) ? (a) : (b))    // 取最大值
#define MIN(a, b) (((a) < (b)) ? (a) : (b))    // 取最小值

#define DEBUG  // 啟用調試輸出

namespace {

namespace cg = cooperative_groups;
using namespace nvcuda;

// ============================================================================
// Gate 順序與維度說明
// ============================================================================
// gate 順序: i(input) f(forget) z(cell) o(output)
// FLASHRNN_NUM_GATES_R: 1  - 從 recurrent 狀態計算的 gate 數量
//             1 - - -       (例如 LSTM 只有 1 個，sLSTM 有 4 個)
// FLASHRNN_NUM_GATES_I: 3  - 從輸入計算的 gate 數量
//             - 1 1 1
//
// 維度符號說明:
// G: gate 總數
// FLASHRNN_NUM_GATES_R: 每個隱藏維度的 recurrent gates 數量 (LSTM=1, sLSTM=4)
// FLASHRNN_NUM_GATES_I: 從輸入計算的 gates 數量
// FLASHRNN_NUM_GATES_T: 總 gate 數量
// S: 狀態數量 (states)
// T: 時間步數 (time steps)
// B: batch 大小
// H: 隱藏層維度 (hidden dim)
// I: 輸入維度 (input dim)
//
// 命名慣例:
// dim  = 記憶體中的實際大小
// count = 沿軸的數量
// 高階 dim = count * dim
// tile dim = total dim / tile count

#ifndef FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE

// ============================================================================
// Tiling 參數配置 (針對 hidden size 1024 優化)
// ============================================================================
// 這些參數控制如何將計算分割到 CUDA blocks 和 warps 上，以最大化記憶體帶寬和計算效率

// FRTCH: Forward Recurrent Tiling Count Hidden
// 將隱藏維度分成幾個 tile (1 表示不分割)
#define FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN 1

// FRTCG: Forward Recurrent Tiling Count Gate  
// 將 gate 維度分成幾個 tile (64 對 1024 維度最優)
#define FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE 64

// FBTCB: Forward Block Tiling Count Batch
// 每個 block 處理多少個 batch tile
#define FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH 1

// FWTCB: Forward Warp Tiling Count Batch
// 額外的 warp 用於處理 batch (增加並行度)
#define FLASHRNN_FORWARD_WARP_TILING_COUNT_BATCH 1

// FWLCB: Forward Warp Looping Count Batch
// 每個 warp 循環處理的 batch 數 (使用額外 shared memory 儲存)
#define FLASHRNN_FORWARD_WARP_LOOPING_COUNT_BATCH 1

// FWLCG: Forward Warp Looping Count Gate
// 每個 warp 循環處理的 gate 數
#define FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE 1

// FWTCH: Forward Warp Tiling Count Hidden
// 隱藏維度的 warp-level tiling (4 對 1024 維度較優，8 更佳)
#define FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN 4

// FWRCH: Forward Warp Recurrent Cached Hidden
// 在暫存器中快取的 recurrent hidden tile 數 (16 對 1024 維度較優，8 更佳)
#define FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN 16

// FMTC: Forward Multihead Tiling Count
// 多頭注意力機制的 tiling 數量
#define FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT 1

// FSMP: Forward Shared Memory Padding
// Shared memory padding 避免 bank conflict
#define FLASHRNN_FORWARD_SHARED_MEMORY_PADDING 8

// 網路結構參數
#define FLASHRNN_HIDDEN_SIZE 1024  // 隱藏層大小
#define FLASHRNN_NUM_HEADS 1       // 注意力頭數

// FWTDB: Forward Warp Tiling Dim Batch
// Warp 處理的 batch 維度大小 (使用 WMMA 16x16x16 tile)
#define FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH 8

// FWTDG: Forward Warp Tiling Dim Gate
// Warp 處理的 gate 維度大小
#define FLASHRNN_FORWARD_WARP_TILING_DIM_GATE 32

#endif

#undef FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE
#define FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE 64

#undef FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN
#define FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN 64

// #undef FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN
// #define FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN 2

// #undef FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN  
// #define FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN 4

// #undef FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE
// #define FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE 2

// #undef FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH
// #define FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH 16

#define FRTCH FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN
#define FRTCG FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE
#define FBTCB FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH
#define FWTCB FLASHRNN_FORWARD_WARP_TILING_COUNT_BATCH
#define FWLCB FLASHRNN_FORWARD_WARP_LOOPING_COUNT_BATCH
#define FWLCG FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE
#define FWTCH FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN
#define FWRCH FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN
#define FMTC FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT
#define FSMP FLASHRNN_FORWARD_SHARED_MEMORY_PADDING
#define FWTDB FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH
#define FWTDG FLASHRNN_FORWARD_WARP_TILING_DIM_GATE
#define FWTDH FLASHRNN_FORWARD_WARP_TILING_DIM_HIDDEN

#ifdef FLASHRNN_USE_DTYPE_FLOAT32
#define MAT_DTYPE wmma::precision::tf32
#define DTYPE float
#define ACC_DTYPE float
#endif
#ifdef FLASHRNN_USE_DTYPE_FLOAT16
#define MAT_DTYPE __half
#define DTYPE __half
#define ACC_DTYPE __half
#endif
#ifdef FLASHRNN_USE_DTYPE_BFLOAT16
#define MAT_DTYPE __nv_bfloat16
#define DTYPE __nv_bfloat16
#define ACC_DTYPE float
#endif

#define HS FLASHRNN_HIDDEN_SIZE
#define NH FLASHRNN_NUM_HEADS

#define WARP_SIZE 32

// #endif
#define _FLOAT4FACTOR 8

// ============================================================================
// Kernel 啟動參數計算
// ============================================================================

// _FUSED_KERNEL_MAX_THREADS: 計算每個 block 的最大 thread 數
// 公式考慮了 warp 大小、tiling 配置與 gate 分割方式
#define _FUSED_KERNEL_MAX_THREADS                                              \
  (WARP_SIZE * FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN *                     \
   FLASHRNN_NUM_GATES_R * FLASHRNN_HIDDEN_SIZE / FLASHRNN_NUM_HEADS /          \
   FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE /                              \
   FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE *                                  \
   FLASHRNN_FORWARD_WARP_TILING_COUNT_BATCH /                                  \
   FLASHRNN_FORWARD_WARP_TILING_DIM_GATE)

// _FUSED_KERNEL_MIN_BLOCKS: 計算 kernel 需要的最小 block 數
// 確保有足夠的 block 覆蓋所有 gate、batch、hidden 與 multihead 的 tile
#define _FUSED_KERNEL_MIN_BLOCKS                                               \
  (FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE *                              \
   FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH *                                 \
   FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN *                            \
   FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT)

// #undef _FUSED_KERNEL_MAX_THREADS
// #undef _FUSED_KERNEL_MIN_BLOCKS
// #define _FUSED_KERNEL_MAX_THREADS 192
// #define _FUSED_KERNEL_MIN_BLOCKS 1
// ============================================================================
// FLASHRNNCellFusedForward: Fused RNN 前向傳播主 kernel
// ============================================================================
// 此 kernel 將矩陣乘法與 pointwise 操作融合，減少記憶體往返次數
// 
// 模板參數:
//   Training: 是否為訓練模式 (影響是否儲存中間結果供反向傳播使用)
//
// 參數說明:
//   steps: 時間步數 T
//   batch_dim: batch 大小 B
//   Wx: 預計算的輸入投影 [T, B, NUM_GATES_I, H] - 已完成 W*x
//   R: recurrent 權重矩陣 [NUM_GATES_R, H, H] - 用於計算 R*h(t-1)
//   b: gate 的偏置項 [NUM_GATES_T, H]
//   states: RNN 狀態張量 [NUM_STATES, T+1, B, H] - 儲存每個時間步的狀態
//   g_r_out: recurrent gate 輸出 [T, NUM_GATES_R, B, H] - 用於反向傳播
//   g_i_out: input gate 輸出 [T, NUM_GATES_I, B, H] - 用於反向傳播
//   gate_buffer: 暫存 buffer 用於跨 block 累加
template <bool Training>
__global__ void __launch_bounds__(_FUSED_KERNEL_MAX_THREADS,
                                  _FUSED_KERNEL_MIN_BLOCKS)
    FLASHRNNCellFusedForward(
        const uint steps, const uint batch_dim,
        const FLASHRNN_DTYPE_W *Wx,
        const FLASHRNN_DTYPE_R *R,
        const FLASHRNN_DTYPE_B *b,
        FLASHRNN_DTYPE_S *states,
        FLASHRNN_DTYPE_G *g_r_out,
        FLASHRNN_DTYPE_G *g_i_out,
        ACC_DTYPE *gate_buffer) {
  

        // if ((threadIdx.x == 0) && (threadIdx.y == 0) && (blockIdx.x == 0) && (blockIdx.y == 0) &&
        //     (blockIdx.z == 0)) {
        //   printf("_FUSED_KERNEL_MAX_THREADS: %d\n", _FUSED_KERNEL_MAX_THREADS);
        //   printf("_FUSED_KERNEL_MIN_BLOCKS: %d\n", _FUSED_KERNEL_MIN_BLOCKS);
        // }

  // ============================================================================
  // 初始化維度與索引計算
  // ============================================================================
  
  // 計算每個 head 的維度
  const uint head_dim = FLASHRNN_HIDDEN_SIZE / FLASHRNN_NUM_HEADS;
  
  // WMMA (Warp Matrix Multiply-Accumulate) 要求:
  // - batch size 至少為 8 (對應 WMMA 的 M 維度)
  // - hidden dim 至少為 32 (對應 WMMA 的 N/K 維度)
  // - 每個 thread 處理一個 (8 x 32) 的 tile
  
  // 計算 hidden 維度的 grid 分割數
  const uint hidden_grid_dim = FRTCH;
#ifdef DEBUG
  // if ((threadIdx.x == 0) && (hidden_grid_dim != gridDim.z / FMHTC)) {
  //   printf("ERROR for hidden_grid_dim: %d, %d, %d\n", gridDim.z, FMHTC, FRTCH);
  // }
#endif

  // 從 blockIdx.z 解碼出當前處理的 hidden tile 和 multihead 索引
  const uint hidden_block_idx = blockIdx.z % hidden_grid_dim;
  const uint multihead_idx = blockIdx.z / hidden_grid_dim * head_dim;

  // ============================================================================
  // Shared Memory 配置
  // ============================================================================
  // R 矩陣的 tile: [head_dim/RTCH, NUM_GATES_R*head_dim/RTCG]
  // 使用 float4 對齊以提高記憶體訪問效率
  extern __shared__ float4 sbuf[];
  FLASHRNN_DTYPE_R *R_shared = (FLASHRNN_DTYPE_R *)sbuf;

  // ============================================================================
  // Thread-local 暫存器配置
  // ============================================================================
  
  // states_local: 儲存當前時間步的 RNN 狀態 (cell state, hidden state 等)
  // 大小根據 warp 處理的 batch/gate tile 數量計算
  FLASHRNN_DTYPE_S
  states_local[CEIL_DIV(FLASHRNN_FORWARD_WARP_LOOPING_COUNT_BATCH *
                            FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH *
                            FLASHRNN_FORWARD_WARP_TILING_DIM_GATE *
                            FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE,
                        FLASHRNN_NUM_GATES_R * FRTCH * FWTCH * WARP_SIZE)]
              [FLASHRNN_NUM_STATES];
  
  // biases_local: 快取 bias 值避免重複從 global memory 讀取
  FLASHRNN_DTYPE_B biases_local[FLASHRNN_FORWARD_WARP_LOOPING_COUNT_BATCH]
                               [FLASHRNN_NUM_GATES_T];

  // ============================================================================
  // Shared Memory Buffer 分配策略
  // ============================================================================
  
  // 計算需要放在 shared memory 的 R 矩陣部分大小
  // 如果 warp 能用 register cache 存下所有 hidden tile，就不需要 shared memory
  int head_dim_per_block_shared =
      ((int)(head_dim / FRTCH) - (int)(FWTDH * FWTCH * FWRCH));
  if (head_dim_per_block_shared < 0) {
    head_dim_per_block_shared = 0;  // 全部用 register cache
  }
  
  // mmul_buffer: 存放矩陣乘法中間結果的 buffer
  // 位置在 R_shared 之後，並加上 padding 避免 bank conflict
  ACC_DTYPE *mmul_buffer =
      (ACC_DTYPE *)(((FLASHRNN_DTYPE_R *)(sbuf)) +
                    (head_dim_per_block_shared + FSMP) *
                        (FLASHRNN_NUM_GATES_R * head_dim / FRTCG));
  if (head_dim_per_block_shared == 0) {
    mmul_buffer = (ACC_DTYPE *)sbuf;  // 沒有 R_shared，直接從頭開始
  }

  // ==========================================================================
  // Thread 索引與迭代次數計算
  // ==========================================================================
  
  // BatchIterations: 需要迭代處理 batch 的次數（總 batch 分成多次處理）
  const uint BatchIterations =
      batch_dim / FWTDB / FWLCB / gridDim.y / blockDim.y;
  
  // batch_idx: 當前 thread 負責的全域 batch 索引
  const uint batch_idx =
      FWLCB * FWTDB * (blockIdx.y * blockDim.y + threadIdx.y);
  
  // block_batch_idx: 當前 thread 在 block 內的 batch 索引
  const uint block_batch_idx = FWLCB * FWTDB * threadIdx.y;
  
  // gate_warp_idx: 當前 warp 負責的全域 gate 索引
  const uint gate_warp_idx = FWTDG * FWLCG *
                             ((blockDim.x / FWTCH * blockIdx.x +
                               (threadIdx.x % (blockDim.x / FWTCH))) /
                              warpSize);

  // gate_warp_local_idx: warp 在 block 內的局部 gate 索引
  const uint gate_warp_local_idx =
      FWTDG * FWLCG * ((threadIdx.x % (blockDim.x / FWTCH)) / warpSize);
  
  // gate_blocklevel_idx: thread 在 block 內處理的 gate 索引
  const uint gate_blocklevel_idx = gate_warp_local_idx + threadIdx.x % FWTDG;
  
  // gate_warp_overcount: 每個 warp 內有多少組 thread 處理同一組 gate
  const uint gate_warp_overcount = warpSize / FWTDG;

  // rgate_dim: recurrent gate 的總維度
  const uint rgate_dim = FLASHRNN_NUM_GATES_R * head_dim;

  if (gate_warp_idx < rgate_dim && batch_idx < batch_dim) {
    uint wtch_idx = threadIdx.x / (blockDim.x / FWTCH);

    const uint B_H = batch_dim * FLASHRNN_HIDDEN_SIZE;
    FLASHRNN_DTYPE_A gates[FLASHRNN_NUM_GATES_T];
#if FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE *                             \
        FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN >                       \
    1
    cg::grid_group gr = cg::this_grid();
#endif

#if (FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN > 0)
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, FWTDB, FWTDG, FWTDH,
                           MAT_DTYPE, nvcuda::wmma::col_major>
        b_frag_cache[FWLCG][FWRCH];

    // ========================================================================
    // 載入 R 矩陣到 Register Cache (WMMA fragments)
    // ========================================================================
    // 如果 FWRCH > 0，將部分 R 矩陣載入到 WMMA fragment 暫存器中
    // 這樣可以減少後續時間步中重複從 shared/global memory 讀取
    if (FWRCH > 0) {
#pragma unroll
      for (uint wlcg_idx = 0; wlcg_idx < FWLCG; wlcg_idx++) {
        for (uint wrch_idx = 0; wrch_idx < FWRCH; wrch_idx++) {
          // 計算當前 tile 在 R 矩陣中的偏移量
          uint R_offset =
              FLASHRNN_NUM_GATES_R * multihead_idx * head_dim +
              (blockIdx.x * FLASHRNN_NUM_GATES_R * head_dim / FRTCG +
               gate_warp_local_idx + wlcg_idx * FWTDG) *
                  head_dim +
              hidden_block_idx * (head_dim / FRTCH) +
              wtch_idx * (head_dim / FRTCH / FWTCH) + wrch_idx * FWTDH;
          // 使用 WMMA API 載入 16x16 的矩陣 tile
          nvcuda::wmma::load_matrix_sync(b_frag_cache[wlcg_idx][wrch_idx],
                                         R + R_offset, head_dim);
        }
      }
    }
#endif
    // ========================================================================
    // 將 R 矩陣載入 Shared Memory（未被 register cache 的部分）
    // ========================================================================
    uint local_hidden_offset = FWRCH * FWTDH;  // register cached 部分的偏移
    uint local_hidden_warp_dim = head_dim / FRTCH / FWTCH;  // 每個 warp 處理的 hidden dim
    
    if (head_dim_per_block_shared > 0) {
#ifdef DEBUG
      if ((threadIdx.x == 0) && (blockIdx.x == 0)) {
        printf("Assigning R, head_dim_block_shared: %d, local_hidden_offset: "
               "%d, local_hidden_warp_dim: %d\n",
               head_dim_per_block_shared, local_hidden_offset,
               local_hidden_warp_dim);
      }
#endif
      // 所有 thread 協作載入 R 矩陣到 shared memory
#pragma unroll
      for (uint j = 0; j < (head_dim_per_block_shared)*FLASHRNN_NUM_GATES_R *
                               head_dim / FRTCG;
           j += blockDim.y * blockDim.x) {
        // 計算當前 thread 處理的線性索引
        uint local_linear_idx = (j + threadIdx.y * blockDim.x + threadIdx.x);
        
        // 將線性索引轉換為 2D 座標：gate 與 hidden
        uint local_gate_idx = local_linear_idx / (head_dim_per_block_shared);
        uint local_hidden_idx =
            (local_linear_idx) % (head_dim_per_block_shared);
        
        // 計算在 warp 內與 block 內的位置
        uint local_hidden_warp_idx =
            local_hidden_idx % (local_hidden_warp_dim - local_hidden_offset);
        uint local_hidden_block_idx =
            local_hidden_idx / (local_hidden_warp_dim - local_hidden_offset);
        
        // 計算在全域 R 矩陣中的位置
        uint global_idx =
            FLASHRNN_NUM_GATES_R * multihead_idx * head_dim +
            (blockIdx.x * FLASHRNN_NUM_GATES_R * head_dim / FRTCG +
             local_gate_idx) *
                head_dim + // gate 維度偏移
            hidden_block_idx * (head_dim / FRTCH) +
            local_hidden_offset + local_hidden_warp_idx +
            local_hidden_block_idx * local_hidden_warp_dim; // hidden 維度偏移

        // 從全域記憶體複製到 shared memory（加上 padding）
        if (local_gate_idx < FLASHRNN_NUM_GATES_R * head_dim / FRTCG) {
          ((R_shared + local_gate_idx * (head_dim_per_block_shared + FSMP) +
            local_hidden_idx))[0] = ((R + global_idx))[0];
        }
      }
    }

    // ========================================================================
    // 計算 overthreading 索引（用於處理 thread 數超過所需的情況）
    // ========================================================================
    const uint overthreading_idx = threadIdx.x / (head_dim / FRTCG / FWLCG);
    const uint overthreading_count = MAX(
        1, blockDim.x / (head_dim / FRTCG / FWLCG));
    // overthreading_count = FLASHRNN_NUM_GATES_R * FWTCH * warpSize / FWTDG
    
    // ========================================================================
    // 載入 Bias 到 thread-local register
    // ========================================================================
    // 每個 thread 預先載入自己需要的 bias，避免重複從 global memory 讀取

    for (uint local_it = 0;
         local_it < CEIL_DIV(FWTDB * FWLCB * FWTDG * FWLCG,
                             FLASHRNN_NUM_GATES_R * FRTCH * FWTCH * WARP_SIZE);
         local_it++) {
      // 計算當前迭代處理的總索引
      const uint local_total_it =
          local_it * hidden_grid_dim * overthreading_count +
          hidden_block_idx * overthreading_count + overthreading_idx;
      
      // 解碼出 gate loop 索引
      const uint wlcg_idx = local_total_it % FWLCG;
      
      // 計算當前 thread 負責的 state 索引（局部與全域）
      const uint local_state_idx = (threadIdx.x % (head_dim / FRTCG / FWLCG) +
                                    wlcg_idx * (head_dim / FRTCG / FWLCG));
      const uint global_state_idx =
          multihead_idx +
          (gate_warp_idx - gate_warp_local_idx) / FLASHRNN_NUM_GATES_R +
          local_state_idx;

      // 從 global memory 載入所有 gate 的 bias
      for (uint gate_idx = 0; gate_idx < FLASHRNN_NUM_GATES_T; gate_idx++) {
        biases_local[wlcg_idx][gate_idx] =
            b[FLASHRNN_NUM_GATES_T * global_state_idx + gate_idx];
      }
    }

    // 同步確保所有 thread 都完成 shared memory 的載入
    __syncthreads();

    // ========================================================================
    // WMMA Fragment 宣告（用於 Tensor Core 矩陣運算）
    // ========================================================================
    // a_frag: 存放 states/hidden (h_{t-1}) 的 fragment [FWTDB x FWTDH]
    // 使用 row_major 排列
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, FWTDB, FWTDG, FWTDH,
                           MAT_DTYPE, nvcuda::wmma::row_major>
        a_frag;
    
    // b_frag: 存放 R 矩陣的 fragment [FWTDH x FWTDG]
    // 使用 col_major 排列以配合矩陣乘法
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, FWTDB, FWTDG, FWTDH,
                           MAT_DTYPE, nvcuda::wmma::col_major>
        b_frag;

    // c_frag: 累加器 fragment，存放矩陣乘法結果 [FWTDB x FWTDG]
    // 針對每個 batch loop 需要獨立的累加器
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, FWTDB, FWTDG, FWTDH,
                           ACC_DTYPE>
        c_frag[FWLCB];

    // ========================================================================
    // 主迴圈: 遍歷所有 batch iterations
    // ========================================================================
    // 由於 batch 可能很大，需要分多次迭代處理
    for (uint batch_it = 0; batch_it < BatchIterations; batch_it++) {
      // 計算當前 batch iteration 的 Wx 輸入索引
      // Wx 維度: [T, B, NUM_GATES_I, H]
      uint input_idx =
          FLASHRNN_NUM_GATES_I *
          (batch_idx + batch_it * blockDim.y * gridDim.y * FWLCB * FWTDB) *
          FLASHRNN_HIDDEN_SIZE;
      
      // 計算當前 batch 在 states 陣列中的偏移
      uint state_offset =
          (batch_idx + batch_it * blockDim.y * gridDim.y * FWLCB * FWTDB) *
          FLASHRNN_HIDDEN_SIZE;

      // ======================================================================
      // 載入初始狀態到 thread-local register
      // ======================================================================
      // 將 t=0 時刻的 RNN 狀態（cell state, hidden state 等）載入暫存器
      // 這樣後續時間步可以快速更新而不需重複從 global memory 讀取
      for (uint local_it = 0; local_it < CEIL_DIV(FWLCB * FWTDB * FWTDG * FWLCG,
                                                  FLASHRNN_NUM_GATES_R * FRTCH *
                                                      FWTCH * WARP_SIZE);
           local_it++) {
        const uint local_total_it =
            local_it * hidden_grid_dim * overthreading_count +
            hidden_block_idx * overthreading_count + overthreading_idx;
        const uint wlcg_idx = local_total_it % FWLCG;
        const uint local_batch_idx = local_total_it / FWLCG;

        if (local_batch_idx < FWLCB * FWTDB) {
          // 計算當前 thread 負責的 state 索引
          const uint local_state_idx =
              (threadIdx.x % (head_dim / FRTCG / FWLCG) +
               wlcg_idx * (head_dim / FRTCG / FWLCG));
          const uint global_state_idx =
              multihead_idx +
              (gate_warp_idx - gate_warp_local_idx) / FLASHRNN_NUM_GATES_R +
              local_state_idx;

          // 從 global memory 載入初始狀態（t=0）
          const uint state_pos = state_offset +
                                 local_batch_idx * FLASHRNN_HIDDEN_SIZE +
                                 global_state_idx;
          for (uint state_idx = 0; state_idx < FLASHRNN_NUM_STATES;
               state_idx++) {
            states_local[local_it][state_idx] =
                states[state_pos + state_idx * B_H * (steps + 1)];
          }
        }
      }
      // ======================================================================
      // 時間步主迴圈: 對每個時間步 t 進行 RNN 計算
      // ======================================================================
      for (uint t = 0; t < steps; t++) {
        // ==================================================================
        // Gate 迴圈: 遍歷 warp 負責的所有 gate tile
        // ==================================================================
        for (uint wlcg_idx = 0; wlcg_idx < FWLCG; wlcg_idx++) {

          uint state_offset_loc =
              state_offset + hidden_block_idx * (head_dim / FRTCH);

          if (gate_warp_local_idx + wlcg_idx * FWTDG <
              FLASHRNN_NUM_GATES_R * head_dim / FRTCG) {
            // ============================================================
            // 矩陣乘法: 計算 h(t-1) * R 的貢獻
            // ============================================================
            
            // 初始化 WMMA accumulator fragments 為 0
#pragma unroll
            for (uint local_batch_idx = 0; local_batch_idx < FWLCB;
                 local_batch_idx++) {
              nvcuda::wmma::fill_fragment(c_frag[local_batch_idx], 0.0f);
            }
            
            // 累加矩陣乘法結果
#if FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN > 0
            // ========================================================
            // 使用 Register Cache 的 R 矩陣進行快速矩陣乘法
            // ========================================================
            for (uint wrch_idx = 0; wrch_idx < FWRCH; wrch_idx++) {
              uint midx =
                  wrch_idx * FWTDH + wtch_idx * (head_dim / FRTCH / FWTCH);
              
              for (uint local_batch_idx = 0; local_batch_idx < FWLCB;
                   local_batch_idx++) {
                // 載入 states (h(t-1)) 到 WMMA fragment a_frag
                nvcuda::wmma::load_matrix_sync(
                    a_frag,
                    states + local_batch_idx * FWTDB * FLASHRNN_HIDDEN_SIZE +
                        multihead_idx + state_offset_loc + midx,
                    FLASHRNN_HIDDEN_SIZE);

                // 執行 WMMA 矩陣乘法累加: C = A * B_cache + C
                // A = h(t-1), B = R (從 register cache), C = 累加結果
                nvcuda::wmma::mma_sync(c_frag[local_batch_idx], a_frag,
                                       b_frag_cache[wlcg_idx][wrch_idx],
                                       c_frag[local_batch_idx]);
              }
            }
#endif
            // ========================================================
            // 使用 Shared Memory 的 R 矩陣進行矩陣乘法
            // ========================================================
            // 處理未被 register cache 的 hidden 維度部分
            uint R_offset = (gate_warp_local_idx + wlcg_idx * FWTDG) *
                            (head_dim_per_block_shared + FSMP);
            
            // 遍歷當前 warp 負責的 hidden tile（跳過已快取的部分）
            for (uint midx =
                     wtch_idx * (head_dim / FRTCH / FWTCH) + FWRCH * FWTDH;
                 midx < (wtch_idx + 1) * (head_dim / FRTCH / FWTCH);
                 midx += FWTDH) {
              // 計算在 shared memory 中的索引（考慮 padding）
              uint R_idx =
                  R_offset +
                  (midx -
                   (wtch_idx * (head_dim / FRTCH / FWTCH) + FWRCH * FWTDH)) +
                  wtch_idx * (head_dim / FRTCH / FWTCH - FWRCH * FWTDH);

              // 從 shared memory 載入 R 矩陣 fragment
              nvcuda::wmma::load_matrix_sync(
                  b_frag, R_shared + R_idx, (head_dim_per_block_shared + FSMP));
              
              // 對每個 batch tile 執行矩陣乘法
              for (uint local_batch_idx = 0; local_batch_idx < FWLCB;
                   local_batch_idx++) {
                // 載入 states (h_{t-1}) fragment
                nvcuda::wmma::load_matrix_sync(
                    a_frag,
                    states + local_batch_idx * FWTDB * FLASHRNN_HIDDEN_SIZE +
                        multihead_idx + state_offset_loc + midx,
                    FLASHRNN_HIDDEN_SIZE);

                // 執行 WMMA 矩陣乘法累加
                nvcuda::wmma::mma_sync(c_frag[local_batch_idx], a_frag, b_frag,
                                       c_frag[local_batch_idx]);
              }
            }

            // ========================================================
            // 將 WMMA 結果寫回 shared memory buffer
            // ========================================================
            for (uint local_batch_idx = 0; local_batch_idx < FWLCB;
                 local_batch_idx++) {
              // 計算寫入位置（考慮 warp tiling 與 padding）
              nvcuda::wmma::store_matrix_sync(
                  mmul_buffer +
                      (wtch_idx * (blockDim.y * FWTDB * FWLCB) +
                       block_batch_idx + local_batch_idx * FWTDB) *
                          (FLASHRNN_NUM_GATES_R * head_dim / FRTCG + FSMP) +
                      gate_warp_local_idx + wlcg_idx * FWTDG,
                  c_frag[local_batch_idx],
                  (FLASHRNN_NUM_GATES_R * head_dim / FRTCG + FSMP),
                  nvcuda::wmma::mem_row_major);
            }
          }

          // ==============================================================
          // 在 FWTCH 維度累加結果
          // ==============================================================
          // 如果 hidden 維度被分成多個 warp tile，需要累加所有 tile 的結果
          if (FWTCH > 1) {
            __syncthreads();  // 確保所有 warp 都寫完
          }

          if (gate_warp_local_idx + wlcg_idx * FWTDG <
              FLASHRNN_NUM_GATES_R * head_dim / FRTCG) {
            // ==========================================================
            // 沿 FWTCH 維度累加矩陣乘法結果
            // ==========================================================
            // 將同一 gate 但不同 warp (hidden tile) 的結果相加
            for (uint local_batch_idx = wtch_idx * gate_warp_overcount +
                                        (threadIdx.x % warpSize) / FWTDG;
                 local_batch_idx < FWLCB * FWTDB;
                 local_batch_idx += FWTCH * gate_warp_overcount) {
              // 累加所有 hidden tile 的貢獻
              for (uint local_wtch_idx = 1; local_wtch_idx < FWTCH;
                   local_wtch_idx++) {
                // mmul_buffer[batch, gate] += mmul_buffer[batch + tile_offset, gate]
                mmul_buffer[(local_batch_idx + block_batch_idx) *
                                (FLASHRNN_NUM_GATES_R * head_dim / FRTCG +
                                 FSMP) +
                            gate_blocklevel_idx + wlcg_idx * FWTDG] =
                    add_g(mmul_buffer[(local_batch_idx + block_batch_idx) *
                                          (FLASHRNN_NUM_GATES_R * head_dim /
                                               FRTCG +
                                           FSMP) +
                                      gate_blocklevel_idx + wlcg_idx * FWTDG],
                          mmul_buffer
                              [(local_batch_idx + block_batch_idx +
                                local_wtch_idx * blockDim.y * FWTDB * FWLCB) *
                                   (FLASHRNN_NUM_GATES_R * head_dim / FRTCG +
                                    FSMP) +
                               gate_blocklevel_idx + wlcg_idx * FWTDG]);
              }
            }
          } else {
#ifdef DEBUG
            printf("Got a problematic matmul index\n");
#endif
          }
        }
        __syncthreads();  // 確保所有 thread 完成累加
        
#if FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN > 1
        // ====================================================================
        // 跨 Block 累加（當 hidden 維度分散在多個 block 時）
        // ====================================================================
        // 將 block-level 的結果寫入 global memory buffer
        // 稍後會在 grid synchronization 後累加所有 block 的貢獻

        const uint gate_overthreading_warp_idx =
            (threadIdx.x % warpSize) / FWTDG;
        const uint gate_overthreading_warp_count = warpSize / FWTDG;
        // const uint gate_overthreading_idx =
        //     threadIdx.x / ((FLASHRNN_NUM_GATES_R * head_dim) / FRTCG);
        const uint gate_overthreading_block_idx =
            (threadIdx.x / ((FLASHRNN_NUM_GATES_R * head_dim * warpSize) /
                            FRTCG / FWTDG / FWLCG));
        // const uint gate_overthreading_block_dim =
        //     (blockDim.x / ((FLASHRNN_NUM_GATES_R * head_dim * warpSize) /
        //                    FRTCG / FWTDG / FWLCG));
        const uint gate_overthreading_count =
            blockDim.x / ((FLASHRNN_NUM_GATES_R * head_dim) / FRTCG / FWLCG);

        // 將 block-level 的矩陣乘法結果寫入 global gate_buffer
#pragma unroll
        for (uint local_it = 0;
             local_it <
             CEIL_DIV(FWLCB * FWTDB * FWTDG * FWLCG, FWTCH * WARP_SIZE);
             local_it++) {
          const uint local_total_it =
              local_it * gate_overthreading_count +
              gate_overthreading_block_idx * gate_overthreading_warp_count +
              gate_overthreading_warp_idx;
          const uint wlcg_idx = local_total_it % FWLCG;
          const uint local_batch_idx = local_total_it / FWLCG;
          const uint gate_idx = gate_warp_idx + threadIdx.x % FWTDG;
          
          if (local_batch_idx < FWLCB * FWTDB) {
            // 寫入格式: gate_buffer[hidden_block][batch][gate]
            gate_buffer[(hidden_block_idx * FLASHRNN_HIDDEN_SIZE *
                             FLASHRNN_NUM_GATES_R * batch_dim /
                             BatchIterations +
                         (batch_idx + local_batch_idx) *
                             (FLASHRNN_HIDDEN_SIZE * FLASHRNN_NUM_GATES_R) +
                         FLASHRNN_NUM_GATES_R * multihead_idx +
                         wlcg_idx * FWTDG + gate_idx)] =
                ((mmul_buffer +
                  (block_batch_idx + local_batch_idx) *
                      (FLASHRNN_NUM_GATES_R * head_dim / FRTCG + FSMP) +
                  wlcg_idx * FWTDG + gate_blocklevel_idx))[0];
          }
        }
#if FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE *                             \
        FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN >                       \
    1
        // ==================================================================
        // Grid-level 同步
        // ==================================================================
        // 確保所有 block 都將結果寫入 gate_buffer 後才繼續
        // 這是 cooperative kernel 的關鍵功能
        gr.sync();
#endif
#endif

        // ====================================================================
        // Pointwise 運算階段
        // ==================================================================
        // 遍歷所有 tile，執行 RNN cell 的非線性運算
#pragma unroll
        for (uint local_it = 0;
             local_it <
             CEIL_DIV(FWLCB * FWTDB * FWTDG * FWLCG,
                      FLASHRNN_NUM_GATES_R * FRTCH * FWTCH * WARP_SIZE);
             local_it++) {
          const uint local_total_it =
              local_it * hidden_grid_dim * overthreading_count +
              hidden_block_idx * overthreading_count + overthreading_idx;
          const uint wlcg_idx = local_total_it % FWLCG;
          const uint local_batch_idx = local_total_it / FWLCG;

          if (local_batch_idx < FWLCB * FWTDB) {
            // convert stored g to DTYPE_G
            const uint local_state_idx =
                (threadIdx.x % (head_dim / FRTCG / FWLCG) +
                 wlcg_idx * (head_dim / FRTCG / FWLCG));
            const uint global_state_idx =
                multihead_idx +
                (gate_warp_idx - gate_warp_local_idx) / FLASHRNN_NUM_GATES_R +
                local_state_idx;

            for (uint gidx = 0; gidx < FLASHRNN_NUM_GATES_T; gidx++) {
              gates[gidx] = float2type<FLASHRNN_DTYPE_A>(
                  type2float(biases_local[wlcg_idx][gidx]));
            }

            // ========================================================
            // 累加 recurrent 貢獻: R*h(t-1)
            // ========================================================
#pragma unroll
            for (uint gidx = 0; gidx < FLASHRNN_NUM_GATES_R; gidx++) {
              // 從 mmul_buffer 讀取當前 gate 的矩陣乘法結果
              float acc = type2float(
                  *(mmul_buffer +
                    (block_batch_idx + local_batch_idx) *
                        (FLASHRNN_NUM_GATES_R * head_dim / FRTCG + FSMP) +
                    gidx + FLASHRNN_NUM_GATES_R * local_state_idx));
              // ==========================================================
              // 跨 hidden block 累加 recurrent 貢獻
              // ==========================================================
              // 當 FRTCH > 1 時，需要從 gate_buffer 累加其他 block 的結果
#pragma unroll
              for (uint acc_idx = 1; acc_idx < FRTCH; acc_idx++) {
                const uint int_acc_idx = (hidden_block_idx + acc_idx) % FRTCH;
                // 從 gate_buffer 讀取其他 hidden block 的貢獻並累加
                acc += ((float *)gate_buffer)[(
                    int_acc_idx * FLASHRNN_HIDDEN_SIZE * FLASHRNN_NUM_GATES_R *
                        batch_dim / BatchIterations +
                    (batch_idx + local_batch_idx) *
                        (FLASHRNN_HIDDEN_SIZE * FLASHRNN_NUM_GATES_R) +
                    FLASHRNN_NUM_GATES_R * global_state_idx + gidx)];
              }
              if (!FLASHRNN_SIMPLE_AGG) {
                // =======================================================
                // 儲存 Ry 用於反向傳播
                // =======================================================
                g_r_out[B_H * FLASHRNN_NUM_GATES_R * t +
                        (batch_idx +
                         batch_it * blockDim.y * gridDim.y * FWLCB * FWTDB +
                         local_batch_idx) *
                            FLASHRNN_HIDDEN_SIZE * FLASHRNN_NUM_GATES_R +
                        FLASHRNN_NUM_GATES_R * global_state_idx + gidx] =
                    float2type<FLASHRNN_DTYPE_G>(acc);
                // 對 recurrent 項套用激活函數（如 sigmoid, tanh）
                acc = FLASHRNNRecurrentActivation(acc, gidx);
              }
              // 將 recurrent 貢獻加到 gate 值上
              gates[gidx] = float2type<FLASHRNN_DTYPE_A>(
                  add_g(type2float(gates[gidx]), acc));
            }

            // ==========================================================
            // 加入輸入項 Wx
            // ==========================================================
            // 將預先計算的 Wx (input projection) 加到對應的 gate 上
            for (uint gidx = 0; gidx < FLASHRNN_NUM_GATES_W; gidx++) {
              gates[FLASHRNN_NUM_GATES_I - FLASHRNN_NUM_GATES_W + gidx] =
                  float2type<FLASHRNN_DTYPE_A>(add_g(
                      type2float(gates[FLASHRNN_NUM_GATES_I -
                                       FLASHRNN_NUM_GATES_W + gidx]),
                      type2float(
                          Wx[input_idx +
                             FLASHRNN_NUM_GATES_W * local_batch_idx *
                                 FLASHRNN_HIDDEN_SIZE +
                             FLASHRNN_NUM_GATES_W * global_state_idx + gidx])));
            }

            // 計算當前 state 在記憶體中的位置
            const uint state_pos = state_offset +
                                   local_batch_idx * FLASHRNN_HIDDEN_SIZE +
                                   global_state_idx;
            
            // ========================================================
            // Pointwise 操作: 執行 RNN cell 的非線性運算
            // ========================================================
            // 包括: sigmoid, tanh, element-wise 乘法等
            // 根據 RNN 類型 (LSTM/GRU/sLSTM) 執行不同的計算
            FLASHRNNPointwiseForward<Training>(
                states_local[local_it], gates, 1, states + state_pos + B_H,
                states + state_pos + B_H * (steps + 1) + B_H, B_H * (steps + 1),
                g_r_out + B_H * FLASHRNN_NUM_GATES_R * t +
                    (batch_idx +
                     batch_it * blockDim.y * gridDim.y * FWLCB * FWTDB +
                     local_batch_idx) *
                        FLASHRNN_HIDDEN_SIZE * FLASHRNN_NUM_GATES_R +
                    FLASHRNN_NUM_GATES_R * global_state_idx,
                1,
                g_i_out + B_H * FLASHRNN_NUM_GATES_I * t +
                    (batch_idx +
                     batch_it * blockDim.y * gridDim.y * FWLCB * FWTDB +
                     local_batch_idx) *
                        FLASHRNN_HIDDEN_SIZE * FLASHRNN_NUM_GATES_I +
                    FLASHRNN_NUM_GATES_I * global_state_idx,
                1);
          }
        }
#if FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE *                             \
        FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN >                       \
    1
        // Grid-level 同步，確保所有 block 完成當前時間步
        gr.sync();
#else
        // Block-level 同步（單 block 時只需要 __syncthreads）
        __syncthreads();
#endif

        // ==================================================================
        // 更新指標，準備下一個時間步
        // ==================================================================
        input_idx += FLASHRNN_NUM_GATES_W * B_H;  // 移動到下一時間步的 Wx
        state_offset += B_H;  // 移動到下一時間步的 state
      }
    }
  }
}

} // anonymous namespace

namespace flashrnn_fused {
// ============================================================================
// ForwardPass::private_data - 前向傳播內部狀態
// ============================================================================
// 封裝所有 CUDA 資源與配置參數
struct ForwardPass::private_data {
  bool training;           // 是否為訓練模式
  int batch_size;          // Batch 大小
  int hidden_size;         // 隱藏層維度
  int num_heads;           // 注意力頭數
  cublasHandle_t main_blas_handle;  // 主 cuBLAS handle

  cublasHandle_t *blas_handle_K;    // 每個 kernel stream 的 cuBLAS handle
  cudaStream_t stream;              // 主 CUDA stream

  cudaStream_t *stream_K;           // 多頭平行處理的 stream 陣列

  cudaEvent_t *event_K;             // 用於同步 stream 的 event 陣列
  cudaEvent_t ready_event;          // 標記資料準備完成
  cudaEvent_t finished_event;       // 標記計算完成
};

// ============================================================================
// ForwardPass 建構子
// ============================================================================
// 初始化所有 CUDA 資源，為多頭平行處理建立獨立的 stream
ForwardPass::ForwardPass(const bool training, const int batch_size,
                         const int hidden_size, const int num_heads,
                         const cublasHandle_t &blas_handle,
                         const cudaStream_t &stream)
    : data_(new private_data) {
  // 儲存基本配置
  data_->training = training;
  data_->batch_size = batch_size;
  data_->hidden_size = hidden_size;
  data_->num_heads = num_heads;
  data_->main_blas_handle = blas_handle;

  // 計算需要的 stream 數量（每個 multihead tile 一個 stream）
  uint num_multihead_streams =
      num_heads / FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT;
  
  // 分配 stream、event 和 cuBLAS handle 陣列
  data_->stream_K =
      (cudaStream_t *)malloc(sizeof(cudaStream_t) * num_multihead_streams);
  data_->event_K =
      (cudaEvent_t *)malloc(sizeof(cudaEvent_t) * num_multihead_streams);
  data_->blas_handle_K =
      (cublasHandle_t *)malloc(sizeof(cublasHandle_t) * num_multihead_streams);

  // 為每個 stream 建立對應的 CUDA 資源
  for (uint i = 0; i < num_multihead_streams; i++) {
    cudaStreamCreate(&data_->stream_K[i]);                            // 建立 stream
    cublasCreate(&data_->blas_handle_K[i]);                          // 建立 cuBLAS handle
    cudaEventCreateWithFlags(&data_->event_K[i], cudaEventDisableTiming);  // 建立同步 event
  }

  // 建立全域同步用的 event
  cudaEventCreateWithFlags(&data_->ready_event, cudaEventDisableTiming);
  cudaEventCreateWithFlags(&data_->finished_event, cudaEventDisableTiming);
}

void ForwardPass::Set(const bool training, const int batch_size,
                      const int hidden_size, const int num_heads,
                      const cublasHandle_t &blas_handle,
                      const cudaStream_t &stream) {
  data_->training = training;
  data_->batch_size = batch_size;
  data_->hidden_size = hidden_size;
  data_->main_blas_handle = blas_handle;
  data_->stream = stream;
  uint num_multihead_streams =
      data_->num_heads / FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT;
  if (FLASHRNN_NUM_HEADS != data_->num_heads) {
    // deconstruct old allocations
    for (uint i = 0; i < num_multihead_streams; i++) {
      cudaStreamSynchronize(data_->stream_K[i]);
      cudaEventDestroy(data_->event_K[i]);
      cudaStreamDestroy(data_->stream_K[i]);
      cublasDestroy(data_->blas_handle_K[i]);
    }
    num_multihead_streams =
        FLASHRNN_NUM_HEADS / FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT;
    free(data_->blas_handle_K);
    free(data_->event_K);
    free(data_->stream_K);

    // allocate new allocations
    data_->stream_K =
        (cudaStream_t *)malloc(sizeof(cudaStream_t) * num_multihead_streams);
    data_->event_K =
        (cudaEvent_t *)malloc(sizeof(cudaEvent_t) * num_multihead_streams);
    data_->blas_handle_K = (cublasHandle_t *)malloc(sizeof(cublasHandle_t) *
                                                    num_multihead_streams);

    for (uint i = 0; i < num_multihead_streams; i++) {
      cudaStreamCreate(&data_->stream_K[i]);
      cublasCreate(&data_->blas_handle_K[i]);
      cudaEventCreateWithFlags(&data_->event_K[i], cudaEventDisableTiming);
    }
  }
  data_->num_heads = FLASHRNN_NUM_HEADS;
}

// ============================================================================
// ForwardPass 解構子
// ============================================================================
// 清理所有 CUDA 資源，確保沒有記憶體洩漏
ForwardPass::~ForwardPass() {
  // 銷毀全域 event
  cudaEventDestroy(data_->finished_event);
  cudaEventDestroy(data_->ready_event);

  // 計算需要清理的 stream 數量
  uint num_multihead_streams =
      data_->num_heads / FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT;
  
  // 清理每個 stream 的資源
  for (uint i = 0; i < num_multihead_streams; i++) {
    cudaStreamSynchronize(data_->stream_K[i]);   // 等待 stream 完成所有工作
    cudaEventDestroy(data_->event_K[i]);         // 銷毀 event
    cudaStreamDestroy(data_->stream_K[i]);       // 銷毀 stream
    cublasDestroy(data_->blas_handle_K[i]);      // 銷毀 cuBLAS handle
  }

  // 釋放陣列記憶體
  free(data_->blas_handle_K);
  free(data_->event_K);
  free(data_->stream_K);
  delete data_;
}

int ForwardPass::Run(
    const int steps,
    const FLASHRNN_DTYPE_R *R, // Weight matrix for recurrent state (Ry) [y,H*4]
    const FLASHRNN_DTYPE_B *b, // Bias for gates (Wx + Ry + b) [H*4]
    const FLASHRNN_DTYPE_W *x, // Input vector [T,N,C]
    FLASHRNN_DTYPE_S *s,       // Cell states [S+1,N,H]
    FLASHRNN_DTYPE_G *g_r,     // Output vector (Wx + Ry + b) [S,N,H*3])
    FLASHRNN_DTYPE_G *g_i,
    FLASHRNN_ACC_DTYPE *gate_buffer) { // Output vector (Wx + Ry + b) [S,N,H]
  const blas<void>::set_pointer_mode scoped1(data_->main_blas_handle);

  const uint batch_size = data_->batch_size;
  const uint head_dim = data_->hidden_size / FLASHRNN_NUM_HEADS;

  const cublasHandle_t blas_handle = data_->main_blas_handle;

  const cudaStream_t *stream_K = data_->stream_K;
  const cudaEvent_t *event_K = data_->event_K;
  cudaStream_t blas_save_stream;
  uint recurrent_tiling_count_gate = MIN(
      FLASHRNN_NUM_GATES_R * head_dim / FLASHRNN_FORWARD_WARP_TILING_DIM_GATE /
          FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE,
      MAX(WARP_SIZE * FLASHRNN_NUM_GATES_R * head_dim / 1024 /
              FLASHRNN_FORWARD_WARP_TILING_DIM_GATE /
              FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE,
          FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE)); // because the
                                                          // maximal block
                                                          // size is 1024

  if (recurrent_tiling_count_gate !=
      FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE) {
    fprintf(stderr,
            "The specified forward RECURRENT_TILING_COUNT_GATE should be: %d\n",
            recurrent_tiling_count_gate);
    fprintf(stderr, "Values: RTCG: %d, RTCH: %d, WTCG: %d, BCB: %d, WTCH: %d\n",
            FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE,
            FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN,
            FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE,
            FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH,
            FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN);
    return 1;
  }

  const dim3 blockDim(WARP_SIZE * FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN *
                          FLASHRNN_NUM_GATES_R * FLASHRNN_HIDDEN_SIZE /
                          FLASHRNN_NUM_HEADS /
                          FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE /
                          FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE /
                          FLASHRNN_FORWARD_WARP_TILING_DIM_GATE,
                      FLASHRNN_FORWARD_WARP_TILING_COUNT_BATCH, 1);
  // const dim3 blockDim(32, 6);
  const dim3 gridDim(recurrent_tiling_count_gate,
                     FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH,
                     FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN *
                         FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT);

  // Recurrent matrix tile and matmul gate buffer, 2 for float32 of mmul
  // buffer shared memory size is in bytes!, this is why the sizeof is needed
  

  int head_dim_per_block =
      (head_dim / FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN -
       (FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN *
        FLASHRNN_FORWARD_WARP_TILING_DIM_HIDDEN *
        FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN));
  const uint sharedMemorySizeR =
      (head_dim_per_block > 0)
          ? sizeof(DTYPE) * FLASHRNN_NUM_GATES_R * head_dim /
                recurrent_tiling_count_gate *
                (head_dim_per_block + FLASHRNN_FORWARD_SHARED_MEMORY_PADDING)
          : 0;
  const uint sharedMemorySizeMatmul =
      sizeof(ACC_DTYPE) * FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH *
      FLASHRNN_FORWARD_WARP_LOOPING_COUNT_BATCH *
      FLASHRNN_FORWARD_WARP_TILING_COUNT_BATCH *
      FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN *
      (FLASHRNN_NUM_GATES_R * head_dim / recurrent_tiling_count_gate +
       FLASHRNN_FORWARD_SHARED_MEMORY_PADDING);
  const uint sharedMemorySize = sharedMemorySizeR + sharedMemorySizeMatmul;

#ifdef DEBUG
  printf("Shared Memory Size: %d (= %d (= %d * %d) + "
         "%d))\n",
         sharedMemorySize, sharedMemorySizeR,
         FLASHRNN_NUM_GATES_R * head_dim / recurrent_tiling_count_gate,
         head_dim_per_block, sharedMemorySizeMatmul);
#endif

#ifdef DEBUG
    printf("===== FlashRNN Tiling Configuration =====\n");

    cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0); // 0 = device id
  printf("Shared memory per block: %zu bytes\n", prop.sharedMemPerBlock);
  printf("Shared memory per multiprocessor: %zu bytes\n", prop.sharedMemPerMultiprocessor);

    printf("Grid Dim: (%d, %d, %d)\n", gridDim.x, gridDim.y, gridDim.z);
    printf("Block Dim: (%d, %d, %d)\n", blockDim.x, blockDim.y, blockDim.z);

    printf("FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN = %d\n",
           FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN);

    printf("FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE = %d\n",
           FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE);

    printf("FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH = %d\n",
           FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH);

    printf("FLASHRNN_FORWARD_WARP_TILING_COUNT_BATCH = %d\n",
           FLASHRNN_FORWARD_WARP_TILING_COUNT_BATCH);

    printf("FLASHRNN_FORWARD_WARP_LOOPING_COUNT_BATCH = %d\n",
           FLASHRNN_FORWARD_WARP_LOOPING_COUNT_BATCH);

    printf("FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE = %d\n",
           FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE);

    printf("FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN = %d\n",
           FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN);

    printf("FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN = %d\n",
           FLASHRNN_FORWARD_WARP_RECURRENT_CACHED_HIDDEN);

    printf("FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT = %d\n",
           FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT);

    printf("FLASHRNN_FORWARD_SHARED_MEMORY_PADDING = %d\n",
           FLASHRNN_FORWARD_SHARED_MEMORY_PADDING);

    printf("FLASHRNN_HIDDEN_SIZE = %d\n",
           FLASHRNN_HIDDEN_SIZE);

    printf("FLASHRNN_NUM_HEADS = %d\n",
           FLASHRNN_NUM_HEADS);

    printf("FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH = %d\n",
           FLASHRNN_FORWARD_WARP_TILING_DIM_BATCH);

    printf("FLASHRNN_FORWARD_WARP_TILING_DIM_GATE = %d\n",
           FLASHRNN_FORWARD_WARP_TILING_DIM_GATE);

    printf("min = %d\n",
           FLASHRNN_NUM_GATES_R * head_dim / FLASHRNN_FORWARD_WARP_TILING_DIM_GATE /
          FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE);
    printf("=========================================\n");
    printf("The specified forward RECURRENT_TILING_COUNT_GATE should be: %d\n",
            recurrent_tiling_count_gate);
    printf("Values: FRTCG: %d, FRTCH: %d, FWLCG: %d, FBTCB: %d, FWTCH: %d, FWTDH: %d\n",
            FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE,
            FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN,
            FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE,
            FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH,
            FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN,
            FLASHRNN_FORWARD_WARP_TILING_DIM_HIDDEN);
#endif
  int maxActiveBlocks;

  // define kernel and increase shared memory from
  // default
  auto kernel = FLASHRNNCellFusedForward<true>;
  cudaError_t err = cudaSuccess;
  err = cudaFuncSetAttribute(kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
  if (err != cudaSuccess) {
    fprintf(stderr, "Error setting shared mem attribute carveout");
  }
  err = cudaFuncSetAttribute(
      kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sharedMemorySize);
  if (err != cudaSuccess) {
    fprintf(stderr, "Error setting shared mem attribute size");
  }

  bool use_blas_input_stream = false;
  if (cublasGetStream(blas_handle, &blas_save_stream) ==
      CUBLAS_STATUS_SUCCESS) {
    use_blas_input_stream = true;
  } else {
    use_blas_input_stream = false;
  }
  cudaEventRecord(event_K[0], data_->stream);
  if (use_blas_input_stream) {
    cudaEventRecord(event_K[0], blas_save_stream);
  }

  // ==========================================================================
  // 多頭平行處理：為每個 head 啟動獨立的 kernel
  // ==========================================================================
  for (uint i = 0;
       i < FLASHRNN_NUM_HEADS / FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT; i++) {
    // 計算當前 head 在記憶體中的起始位置
    uint head_idx = i * head_dim * FLASHRNN_FORWARD_MULTIHEAD_TILING_COUNT;
    
    // 等待主 stream 的資料準備完成
    cudaStreamWaitEvent(stream_K[i], event_K[0]);

#if FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE *                             \
        FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN >                       \
    1
    // ========================================================================
    // Cooperative Kernel Launch (用於需要 grid-level 同步的情況)
    // ========================================================================
    // 計算每個 head 對應的指標位置
    void *x_h = (void *)(x + FLASHRNN_NUM_GATES_W * head_idx);
    void *g_r_h = (void *)(g_r + FLASHRNN_NUM_GATES_R * head_idx);
    void *g_i_h = (void *)(g_i + FLASHRNN_NUM_GATES_I * head_idx);
    void *R_h = (void *)(R + FLASHRNN_NUM_GATES_R * head_dim * head_idx);
    void *b_h = (void *)(b + FLASHRNN_NUM_GATES_T * head_idx);
    void *s_h = (void *)(s + head_idx);
    void *gate_buffer_h =
        (void *)(gate_buffer + FLASHRNN_NUM_GATES_R * head_idx);

    // 打包 kernel 參數
    void *kernelArgs[] = {
        (void *)&steps, (void *)&batch_size, (void *)&x_h,
        (void *)&R_h,   (void *)&b_h,        (void *)&s_h,
        (void *)&g_r_h, (void *)&g_i_h,      (void *)&gate_buffer_h};
    
    // 啟動協作式 kernel（支援跨 block 同步）
    err =
        cudaLaunchCooperativeKernel((void *)kernel, gridDim, blockDim,
                                    kernelArgs, sharedMemorySize, stream_K[i]);
#else

    kernel<<<gridDim, blockDim, sharedMemorySize, stream_K[i]>>>(
        steps, batch_size, x + FLASHRNN_NUM_GATES_W * head_idx,
        R + FLASHRNN_NUM_GATES_R * head_dim * head_idx,
        b + FLASHRNN_NUM_GATES_T * head_idx, s + head_idx,
        g_r + FLASHRNN_NUM_GATES_R * head_idx,
        g_i + FLASHRNN_NUM_GATES_I * head_idx,
        (ACC_DTYPE *)gate_buffer + FLASHRNN_NUM_GATES_R * head_idx);

#endif
    cudaEventRecord(event_K[i], stream_K[i]);
    cudaStreamWaitEvent(data_->stream, event_K[i]);
    if (use_blas_input_stream) {
      cudaStreamWaitEvent(blas_save_stream, event_K[i]);
    }
  }
  if (err == cudaSuccess) {
#ifdef DEBUG
    printf("NO ERROR until after execution\n");
#endif
    err = cudaPeekAtLastError();
  }
  if (err != cudaSuccess) {
    fprintf(stderr, "Error after forward kernel launch: %s\n",
            cudaGetErrorString(err));
    fprintf(stderr,
            "Values: RTCG: %d, RTCH: %d, WTCG: %d, BCB: "
            "%d, WTCH: %d\n",
            FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE,
            FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN,
            FLASHRNN_FORWARD_WARP_LOOPING_COUNT_GATE,
            FLASHRNN_FORWARD_BLOCK_TILING_COUNT_BATCH,
            FLASHRNN_FORWARD_WARP_TILING_COUNT_HIDDEN);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor2(blockDim, sharedMemorySize,
                                                   (void *)kernel);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &maxActiveBlocks, (void *)kernel, blockDim.x, sharedMemorySize);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    fprintf(stderr,
            "Multiprocessors: %d, Max active Blocks: "
            "%d, Shared Mem per Block "
            "%lu, per MP: %lu\n",
            prop.multiProcessorCount, maxActiveBlocks, prop.sharedMemPerBlock,
            prop.sharedMemPerMultiprocessor);
    fprintf(stderr, "gridDim: %d, %d, %d, blockDim: %d, %d, %d\n", gridDim.x,
            gridDim.y, gridDim.z, blockDim.x, blockDim.y, blockDim.z);
    fprintf(stderr, "R_block_tile size: %d, %d -> %d\n",
            FLASHRNN_NUM_GATES_R * head_dim /
                FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_GATE,
            head_dim / FLASHRNN_FORWARD_RECURRENT_TILING_COUNT_HIDDEN,
            sharedMemorySizeR);
    fprintf(stderr, "MMUL BUF SIZE : %d\n", sharedMemorySizeMatmul);
    fprintf(stderr, "Pre-Kernel launch with shared mem: %d\n",
            sharedMemorySize);

    return 1;
  }
  if (use_blas_input_stream) {
    cublasSetStream(blas_handle, blas_save_stream);
  }
  return 0;
}

} // namespace flashrnn_fused
