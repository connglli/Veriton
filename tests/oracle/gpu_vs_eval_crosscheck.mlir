// 3-way oracle check: real Triton GPU execution vs zero-Z3 veriton-eval vs Z3 veriton-tv.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=evalbuf:i32:8 --arg=1=evalbuf:i32:8 --arg=2=i32:7 %s | grep -q "ORACLE_MATCH"
// RUN: %veriton-tv --passes=triton-combine,canonicalize %s | grep -q "Transformation seems to be correct!"
module {
  tt.func public @arith_loop_k(%in: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                               %out: !tt.ptr<i32> {tt.divisibility = 16 : i32},
                               %k: i32) {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %r = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %bp_in = tt.splat %in : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %bp_out = tt.splat %out : !tt.ptr<i32> -> tensor<8x!tt.ptr<i32>>
    %ip = tt.addptr %bp_in, %r : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %op = tt.addptr %bp_out, %r : tensor<8x!tt.ptr<i32>>, tensor<8xi32>
    %c6 = arith.constant dense<6> : tensor<8xi32>
    %mask = arith.cmpi slt, %r, %c6 : tensor<8xi32>
    %v = tt.load %ip, %mask, %r : tensor<8x!tt.ptr<i32>>
    %sk = tt.splat %k : i32 -> tensor<8xi32>
    %acc = scf.for %i = %c0 to %c3 step %c1 iter_args(%cur = %v) -> (tensor<8xi32>) : i32 {
      %si = tt.splat %i : i32 -> tensor<8xi32>
      %t1 = arith.addi %cur, %sk : tensor<8xi32>
      %t2 = arith.xori %t1, %si : tensor<8xi32>
      scf.yield %t2 : tensor<8xi32>
    }
    tt.store %op, %acc, %mask : tensor<8x!tt.ptr<i32>>
    tt.return
  }
}
