// Sound: trans(trans(x, [1,0]), [1,0]) == x.
module {
  tt.func public @src(%x: tensor<2x4xi32>) -> tensor<2x4xi32> {
    %t1 = tt.trans %x {order = array<i32: 1, 0>} : tensor<2x4xi32> -> tensor<4x2xi32>
    %t2 = tt.trans %t1 {order = array<i32: 1, 0>} : tensor<4x2xi32> -> tensor<2x4xi32>
    tt.return %t2 : tensor<2x4xi32>
  }
  tt.func public @tgt(%x: tensor<2x4xi32>) -> tensor<2x4xi32> {
    tt.return %x : tensor<2x4xi32>
  }
}
