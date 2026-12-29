// Upstream Triton executable regression: python/test/regression/test_functional_regressions.py
// (test_reverse_range).
// Verifies negative-stride load in_ptr + (4 - arange(0, 4)) across veriton-eval (--mem)
// and veriton-exec (symbolic execution).
// RUN: %veriton-eval --eval --arg=0=0x10000 --mem=0x10000=000000000a000000140000001e00000028000000 %s | grep -q "ret_0 = \[0x28, 0x1e, 0x14, 0xa\]"
// RUN: %veriton-exec %s | grep -q "Sample defined execution"
module {
  tt.func public @reverse_range(%in_ptr: !tt.ptr<i32>) -> tensor<4xi32> {
    %c4 = arith.constant dense<4> : tensor<4xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %off = arith.subi %c4, %r : tensor<4xi32>
    %bp = tt.splat %in_ptr : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ptrs = tt.addptr %bp, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %ptrs : tensor<4x!tt.ptr<i32>>
    tt.return %v : tensor<4xi32>
  }
}
