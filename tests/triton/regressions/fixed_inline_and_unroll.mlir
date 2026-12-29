// Upstream Triton valid pass suite: test/Triton/inline-hints.mlir & loop-unroll.mlir
// Verifies interprocedural inlining and loop-unroll (both odd-trip epilogue and dynamic-bound) passes.
// RUN: %veriton-tv --passes=inline,canonicalize %s | grep -q "0 incorrect transformations"
// RUN: %veriton-tv --passes=triton-loop-unroll --unroll=6 %s | grep -q "0 incorrect transformations"
module {
  tt.func private @helper_add_mul(%a: tensor<4xi32>, %b: tensor<4xi32>) -> tensor<4xi32> {
    %s = arith.addi %a, %b : tensor<4xi32>
    %m = arith.muli %s, %b : tensor<4xi32>
    tt.return %m : tensor<4xi32>
  }

  tt.func public @caller_inline(%x: tensor<4xi32>, %y: tensor<4xi32>) -> tensor<4xi32> {
    %r = tt.call @helper_add_mul(%x, %y) : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }

  tt.func public @unroll_factor2_mem(%ptr: tensor<4x!tt.ptr<i32>>) -> tensor<4xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c5 = arith.constant 5 : i32
    %step = arith.constant dense<1> : tensor<4xi32>
    %zero = arith.constant dense<0> : tensor<4xi32>
    %res:2 = scf.for %i = %c0 to %c5 step %c1 iter_args(%acc = %zero, %p = %ptr) -> (tensor<4xi32>, tensor<4x!tt.ptr<i32>>) : i32 {
      %v = tt.load %p : tensor<4x!tt.ptr<i32>>
      %na = arith.addi %acc, %v : tensor<4xi32>
      %np = tt.addptr %p, %step : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
      scf.yield %na, %np : tensor<4xi32>, tensor<4x!tt.ptr<i32>>
    } {tt.loop_unroll_factor = 2 : i32}
    tt.return %res#0 : tensor<4xi32>
  }

  tt.func public @unroll_factor2_dyn(%ub: i32, %k: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res = scf.for %i = %c0 to %ub step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %t = arith.addi %i, %k : i32
      %na = arith.xori %acc, %t : i32
      scf.yield %na : i32
    } {tt.loop_unroll_factor = 2 : i32}
    tt.return %res : i32
  }
}
