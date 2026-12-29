// Upstream Triton regression: python/test/unit/language/test_core.py (int8 dot accumulation)
// Zero-extending i8 dot operands instead of sign-extending miscompiles negative entries.
// ERROR: Value mismatch
module {
  tt.func public @src(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>) -> tensor<2x2xi32> {
    %z = arith.constant dense<0> : tensor<2x2xi32>
    %c = tt.dot %a, %b, %z : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xi32>
    tt.return %c : tensor<2x2xi32>
  }

  tt.func public @tgt(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>) -> tensor<2x2xi32> {
    %au = arith.extui %a : tensor<2x2xi8> to tensor<2x2xi32>
    %bu = arith.extui %b : tensor<2x2xi8> to tensor<2x2xi32>
    %ae = tt.expand_dims %au {axis = 2 : i32} : tensor<2x2xi32> -> tensor<2x2x1xi32>
    %ab = tt.broadcast %ae : tensor<2x2x1xi32> -> tensor<2x2x2xi32>
    %be = tt.expand_dims %bu {axis = 0 : i32} : tensor<2x2xi32> -> tensor<1x2x2xi32>
    %bb = tt.broadcast %be : tensor<1x2x2xi32> -> tensor<2x2x2xi32>
    %p = arith.muli %ab, %bb : tensor<2x2x2xi32>
    %c = "tt.reduce"(%p) <{axis = 1 : i32}> ({
    ^bb0(%x: i32, %y: i32):
      %s = arith.addi %x, %y : i32
      tt.reduce.return %s : i32
    }) : (tensor<2x2x2xi32>) -> tensor<2x2xi32>
    tt.return %c : tensor<2x2xi32>
  }
}
