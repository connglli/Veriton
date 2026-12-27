// Sound: reshape(2x2 -> 4) then reshape(4 -> 2x2) is identity.
module {
  tt.func public @src(%x: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %r1 = tt.reshape %x : tensor<2x2xi32> -> tensor<4xi32>
    %r2 = tt.reshape %r1 : tensor<4xi32> -> tensor<2x2xi32>
    tt.return %r2 : tensor<2x2xi32>
  }
  tt.func public @tgt(%x: tensor<2x2xi32>) -> tensor<2x2xi32> {
    tt.return %x : tensor<2x2xi32>
  }
}
