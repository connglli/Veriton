// Upstream Triton regression: python/test/unit/language/test_core.py (linear_recurrence scan)
// Swapping LHS/RHS in the non-commutative affine recurrence (a2*a1, a2*b1 + b2) miscompiles scan.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %ra, %rb = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a1: i32, %b1: i32, %a2: i32, %b2: i32):
      %na = arith.muli %a2, %a1 : i32
      %p = arith.muli %a2, %b1 : i32
      %nb = arith.addi %p, %b2 : i32
      tt.scan.return %na, %nb : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    tt.return %ra, %rb : tensor<4xi32>, tensor<4xi32>
  }

  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %ra, %rb = "tt.scan"(%a, %b) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a1: i32, %b1: i32, %a2: i32, %b2: i32):
      %na = arith.muli %a1, %a2 : i32
      %p = arith.muli %a1, %b2 : i32
      %nb = arith.addi %p, %b1 : i32
      tt.scan.return %na, %nb : i32, i32
    }) : (tensor<4xi32>, tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>)
    tt.return %ra, %rb : tensor<4xi32>, tensor<4xi32>
  }
}
