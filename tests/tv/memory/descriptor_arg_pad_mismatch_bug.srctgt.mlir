// Symbolic !tt.tensordesc function argument may have PAD_NAN, so replacing an
// OOB descriptor_load with hardcoded zero is unsound.
// RUN: not %veriton-tv %s | grep -q "Value mismatch"
module {
  tt.func @src(%d: !tt.tensordesc<4xf32>) -> tensor<4xf32> {
    %neg = arith.constant -4 : i32
    %r = tt.descriptor_load %d[%neg] : !tt.tensordesc<4xf32> -> tensor<4xf32>
    tt.return %r : tensor<4xf32>
  }

  tt.func @tgt(%d: !tt.tensordesc<4xf32>) -> tensor<4xf32> {
    %z = arith.constant dense<0.0> : tensor<4xf32>
    tt.return %z : tensor<4xf32>
  }
}
