// Hardware-independent target profile compilation check via tools/triton_exec.py.
// REQUIRES: triton-python
// RUN: %triton-exec --list-profiles | grep -q "sm90:"
// RUN: %triton-exec --compile-only --profile=sm75 %s | grep -q "COMPILED profile=sm75"
// RUN: %triton-exec --compile-only --profile=sm80 %s | grep -q "COMPILED profile=sm80"
// RUN: %triton-exec --compile-only --profile=sm90 %s | grep -q "COMPILED profile=sm90"
// RUN: %triton-exec --compile-only --profile=sm100 %s | grep -q "COMPILED profile=sm100"
// RUN: %triton-exec --compile-only --profile=gfx942 %s | grep -q "COMPILED profile=gfx942"
// RUN: %triton-exec --compile-only --profile=gfx1100 %s | grep -q "COMPILED profile=gfx1100"
module {
  tt.func public @vec_scale(%in: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                            %out: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                            %k: i32) {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %bp_in = tt.splat %in : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %bp_out = tt.splat %out : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %ip = tt.addptr %bp_in, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %op = tt.addptr %bp_out, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %v = tt.load %ip : tensor<4x!tt.ptr<i32>>
    %sk = tt.splat %k : i32 -> tensor<4xi32>
    %res = arith.muli %v, %sk : tensor<4xi32>
    tt.store %op, %res : tensor<4x!tt.ptr<i32>>
    tt.return
  }
}
