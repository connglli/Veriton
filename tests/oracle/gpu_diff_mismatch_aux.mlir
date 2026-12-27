// Auxiliary differing kernel used by gpu_diff_oracle.test.
// RUN: %veriton-tv --passes=canonicalize %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @arith_loop_k(%in: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                               %out: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                               %k: i32) {
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %bp_out = tt.splat %out : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %op = tt.addptr %bp_out, %r : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %sk = tt.splat %k : i32 -> tensor<8xi32>
    tt.store %op, %sk : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
