// Upstream Triton regression: python/test/regression/test_functional_regressions.py (test_inductor_cummax_bool)
// Live GPU vs veriton-eval bit-exact cross-check on concrete and evalbuf i1 inputs.
// REQUIRES: triton-gpu
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=buf:i1:0,1,0,1,1,0,0,1 --arg=1=buf:i1:8 --arg=2=buf:i64:8 %s | grep -q "ORACLE_MATCH"
// RUN: %triton-exec --compare-eval=%veriton-eval --arg=0=evalbuf:i1:8 --arg=1=evalbuf:i1:8 --arg=2=evalbuf:i64:8 %s | grep -q "ORACLE_MATCH"
module {
  tt.func public @k_inductor_cummax_bool(%in_ptr0: !tt.ptr<i1>, %out_ptr0: !tt.ptr<i1>, %out_ptr1: !tt.ptr<i64>) {
    %c0 = arith.constant dense<0> : tensor<8xi8>
    %off = tt.make_range {start = 0 : i32, end = 8 : i32} : tensor<8xi32>
    %ib = tt.splat %in_ptr0 : !tt.ptr<i1> -> tensor<8x!tt.ptr<i1>>
    %ip = tt.addptr %ib, %off : tensor<8x!tt.ptr<i1>>, tensor<8xi32>
    %ib8 = tt.bitcast %ip : tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>
    %iv8 = tt.load %ib8 : tensor<8x!tt.ptr<i8>>
    %iv1 = arith.cmpi ne, %iv8, %c0 : tensor<8xi8>
    %idx = arith.extsi %off : tensor<8xi32> to tensor<8xi64>
    %res:2 = "tt.scan"(%iv1, %idx) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a0: i1, %a1: i64, %b0: i1, %b1: i64):
      %gt = arith.cmpi ugt, %a0, %b0 : i1
      %eq = arith.cmpi eq, %a0, %b0 : i1
      %igt = arith.cmpi sgt, %a1, %b1 : i64
      %tie = arith.andi %eq, %igt : i1
      %take = arith.ori %gt, %tie : i1
      %ov = arith.select %take, %a0, %b0 : i1
      %oi = arith.select %take, %a1, %b1 : i64
      tt.scan.return %ov, %oi : i1, i64
    }) : (tensor<8xi1>, tensor<8xi64>) -> (tensor<8xi1>, tensor<8xi64>)
    %ob0 = tt.splat %out_ptr0 : !tt.ptr<i1> -> tensor<8x!tt.ptr<i1>>
    %op0 = tt.addptr %ob0, %off : tensor<8x!tt.ptr<i1>>, tensor<8xi32>
    %op08 = tt.bitcast %op0 : tensor<8x!tt.ptr<i1>> -> tensor<8x!tt.ptr<i8>>
    %ov8 = arith.extui %res#0 : tensor<8xi1> to tensor<8xi8>
    tt.store %op08, %ov8 : tensor<8x!tt.ptr<i8>>
    %ob1 = tt.splat %out_ptr1 : !tt.ptr<i64> -> tensor<8x!tt.ptr<i64>>
    %op1 = tt.addptr %ob1, %off : tensor<8x!tt.ptr<i64>>, tensor<8xi32>
    tt.store %op1, %res#1 : tensor<8x!tt.ptr<i64>>
    tt.return
  }
}
