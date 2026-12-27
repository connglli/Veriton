// Ported from Alive2: alive-tv/vector/interleave/deinterleave2-shuffle.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%v: tensor<8xi32>) -> tensor<4xi32> {
    %r = tt.reshape %v : tensor<8xi32> -> tensor<4x2xi32>
    %even, %odd = tt.split %r : tensor<4x2xi32> -> tensor<4xi32>
    tt.return %odd : tensor<4xi32>
  }
  tt.func public @tgt(%v: tensor<8xi32>) -> tensor<4xi32> {
    %idx = arith.constant dense<[1, 3, 5, 7]> : tensor<4xi32>
    %odd = tt.gather %v[%idx] {axis = 0 : i32} : (tensor<8xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %odd : tensor<4xi32>
  }
}
