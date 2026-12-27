// Ported from Alive2: alive-tv/extractelement-narrow-idx.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%v: tensor<4xi32>) -> i32 {
    %idx2 = arith.constant dense<1> : tensor<1xi2>
    %idx = arith.extui %idx2 : tensor<1xi2> to tensor<1xi32>
    %g = tt.gather %v[%idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
    %e = tt.unsplat %g : tensor<1xi32>
    tt.return %e : i32
  }
  tt.func public @tgt(%v: tensor<4xi32>) -> i32 {
    %c42 = arith.constant 42 : i32
    tt.return %c42 : i32
  }
}
