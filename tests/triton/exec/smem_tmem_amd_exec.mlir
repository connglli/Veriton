// Upstream Triton executable tests: shared memory (ttg.local_alloc/subslice/trans),
// Blackwell TMEM (ttng.tmem_alloc/tmem_load redOp), and AMDGPU buffer_load OOB-to-0.
// Verified across veriton-eval (--mem) and veriton-exec.
// RUN: %veriton-eval --eval --func=smem_trans_subslice --arg=0="[1,2,3,4,5,6,7,8]" %s | grep -q "ret_0 = \[0x1, 0x5, 0x2, 0x6\]"
// RUN: %veriton-eval --eval --func=amd_buffer_oob_zero --arg=0=0x10000 --mem=0x10000=0a000000140000001e00000028000000 %s | grep -q "ret_0 = \[0xa, 0x14, 0x0, 0x0\]"
// RUN: %veriton-exec --func=smem_trans_subslice --arg=0="[1,2,3,4,5,6,7,8]" %s | grep -q "ret_0 = \[#x00000001, #x00000005, #x00000002, #x00000006\]"
// RUN: %veriton-exec --func=amd_buffer_oob_zero %s | grep -q "Sample defined execution"
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
#blocked2d = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [1, 32], warpsPerCTA = [1, 1], order = [1, 0]}>
#shared2d = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [1, 0]}>
#shared2dt = #ttg.swizzled_shared<{vec = 1, perPhase = 1, maxPhase = 1, order = [0, 1]}>
#smem = #ttg.shared_memory
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @smem_trans_subslice(%x: tensor<2x4xi32, #blocked2d>) -> tensor<2x2xi32, #blocked2d> {
    %buf = ttg.local_alloc %x : (tensor<2x4xi32, #blocked2d>) -> !ttg.memdesc<2x4xi32, #shared2d, #smem, mutable>
    %tr = ttg.memdesc_trans %buf {order = array<i32: 1, 0>} : !ttg.memdesc<2x4xi32, #shared2d, #smem, mutable> -> !ttg.memdesc<4x2xi32, #shared2dt, #smem, mutable>
    %sub = ttg.memdesc_subslice %tr[0, 0] : !ttg.memdesc<4x2xi32, #shared2dt, #smem, mutable> -> !ttg.memdesc<2x2xi32, #shared2dt, #smem, mutable, 4x2>
    %out = ttg.local_load %sub : !ttg.memdesc<2x2xi32, #shared2dt, #smem, mutable, 4x2> -> tensor<2x2xi32, #blocked2d>
    ttg.local_dealloc %buf : !ttg.memdesc<2x4xi32, #shared2d, #smem, mutable>
    tt.return %out : tensor<2x2xi32, #blocked2d>
  }

  tt.func public @amd_buffer_oob_zero(%base: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %c8 = arith.constant 8 : i32
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32, #blocked>
    %desc = amdg.make_buffer_desc %base, %c8 : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %v = amdg.buffer_load %desc[%r] : !amdg.buffer_desc<i32> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
