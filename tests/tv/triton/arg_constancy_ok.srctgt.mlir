// Sound: tt.constancy = 4 on a 4-element tensor arg guarantees all 4 lanes are equal.
module {
  tt.func public @src(%x: tensor<4xi32> {tt.constancy = 4 : i32}) -> tensor<4xi32> {
    %r = tt.reshape %x : tensor<4xi32> -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
  tt.func public @tgt(%x: tensor<4xi32> {tt.constancy = 4 : i32}) -> tensor<4xi32> {
    %c0 = arith.constant dense<0> : tensor<4xi32>
    %g = tt.gather %x[%c0] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %g : tensor<4xi32>
  }
}
