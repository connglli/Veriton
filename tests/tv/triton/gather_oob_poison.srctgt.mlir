// Out-of-bounds gather index produces poison.
// ERROR: Target is more poisonous than source
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%src: tensor<4xi32>) -> tensor<4xi32> {
    %z = arith.constant dense<0> : tensor<4xi32>
    tt.return %z : tensor<4xi32>
  }
  tt.func public @tgt(%src: tensor<4xi32>) -> tensor<4xi32> {
    %idx = arith.constant dense<99> : tensor<4xi32>
    %g = tt.gather %src[%idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %g : tensor<4xi32>
  }
}
