// Ported from Alive2: alive-tv/insertelement-narrow-idx.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%v: tensor<2xi32>) -> i32 {
    %mask = arith.constant dense<[false, true]> : tensor<2xi1>
    %c7 = arith.constant dense<7> : tensor<2xi32>
    %w = arith.select %mask, %c7, %v : tensor<2xi1>, tensor<2xi32>
    %idx = arith.constant dense<1> : tensor<1xi32>
    %g = tt.gather %w[%idx] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %e = tt.unsplat %g : tensor<1xi32>
    tt.return %e : i32
  }
  tt.func public @tgt(%v: tensor<2xi32>) -> i32 {
    %c8 = arith.constant 8 : i32
    tt.return %c8 : i32
  }
}
