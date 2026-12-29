// Upstream Triton regression: python/test/regression/test_functional_regressions.py
// (test_iv_dependent_matmul: valid equivalence between pre_load and post_load pointer induction).
module {
  tt.func public @src(%base: !tt.ptr<i32>) -> tensor<4xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %z = arith.constant dense<0> : tensor<4xi32>
    %c4 = arith.constant dense<4> : tensor<4xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p0 = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %res = scf.for %k = %c0 to %c3 step %c1 iter_args(%acc = %z) -> (tensor<4xi32>) : i32 {
      %sk = tt.splat %k : i32 -> tensor<4xi32>
      %off = arith.muli %sk, %c4 : tensor<4xi32>
      %pk = tt.addptr %p0, %off : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
      %v = tt.load %pk : tensor<4x!tt.ptr<i32>>
      %na = arith.addi %acc, %v : tensor<4xi32>
      scf.yield %na : tensor<4xi32>
    }
    tt.return %res : tensor<4xi32>
  }

  tt.func public @tgt(%base: !tt.ptr<i32>) -> tensor<4xi32> {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %z = arith.constant dense<0> : tensor<4xi32>
    %c4 = arith.constant dense<4> : tensor<4xi32>
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %bp = tt.splat %base : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>>
    %p0 = tt.addptr %bp, %r : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
    %res:2 = scf.for %k = %c0 to %c3 step %c1 iter_args(%acc = %z, %p = %p0) -> (tensor<4xi32>, tensor<4x!tt.ptr<i32>>) : i32 {
      %v = tt.load %p : tensor<4x!tt.ptr<i32>>
      %na = arith.addi %acc, %v : tensor<4xi32>
      %np = tt.addptr %p, %c4 : tensor<4x!tt.ptr<i32>>, tensor<4xi32>
      scf.yield %na, %np : tensor<4xi32>, tensor<4x!tt.ptr<i32>>
    }
    tt.return %res#0 : tensor<4xi32>
  }
}
