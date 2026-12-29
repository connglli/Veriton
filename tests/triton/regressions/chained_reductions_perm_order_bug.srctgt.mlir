// Upstream Triton regression: python/test/unit/language/test_core.py (test_chained_reductions)
// Wrong permutation order before chained reductions produces mismatched sums.
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2x2x2xi32>) -> tensor<2xi32> {
    %p = tt.trans %x {order = array<i32: 2, 0, 1>} : tensor<2x2x2xi32> -> tensor<2x2x2xi32>
    %r0 = "tt.reduce"(%p) <{axis = 2 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %r1 = "tt.reduce"(%r0) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2xi32>) -> tensor<2xi32>
    tt.return %r1 : tensor<2xi32>
  }

  tt.func public @tgt(%x: tensor<2x2x2xi32>) -> tensor<2xi32> {
    %p = tt.trans %x {order = array<i32: 1, 2, 0>} : tensor<2x2x2xi32> -> tensor<2x2x2xi32>
    %r0 = "tt.reduce"(%p) <{axis = 2 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    %r1 = "tt.reduce"(%r0) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %s = arith.addi %a, %b : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2xi32>) -> tensor<2xi32>
    tt.return %r1 : tensor<2xi32>
  }
}
