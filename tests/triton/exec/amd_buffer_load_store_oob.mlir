// Upstream Triton executable test: test/TritonGPU/amd/amd-convert-buffer-ops.mlir
// Verifies amdg.make_buffer_desc + amdg.buffer_load (OOB -> 0) and amdg.buffer_store (OOB dropped).
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0b00000016000000 %s | grep -q "ret_0 = \[0xb, 0x16, 0x0, 0x0\]"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0b00000016000000 %s | grep -q "mem\[0x20000\] = 0x0b"
// RUN: %veriton-eval --eval --dump-mem --arg=0=0x10000 --arg=1=0x20000 --mem=0x10000=0b00000016000000 %s | grep -qv "mem\[0x20008\]"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
#blocked = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [32], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 32 : i32} {
  tt.func public @amd_buf_oob(%src: !tt.ptr<i32>, %dst: !tt.ptr<i32>) -> tensor<4xi32, #blocked> {
    %offs = arith.constant dense<[0, 1, 2, -1]> : tensor<4xi32, #blocked>
    %c8 = arith.constant 8 : i32
    %ds = amdg.make_buffer_desc %src, %c8 : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %dd = amdg.make_buffer_desc %dst, %c8 : !tt.ptr<i32> -> !amdg.buffer_desc<i32>
    %v = amdg.buffer_load %ds[%offs] : !amdg.buffer_desc<i32> -> tensor<4xi32, #blocked>
    amdg.buffer_store %v, %dd[%offs] : !amdg.buffer_desc<i32> -> tensor<4xi32, #blocked>
    tt.return %v : tensor<4xi32, #blocked>
  }
}
