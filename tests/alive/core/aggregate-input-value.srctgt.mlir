// Ported from Alive2: alive-tv/aggregate-input-value.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%x: tensor<2x2xi32>) -> i32 {
    %flat = tt.reshape %x : tensor<2x2xi32> -> tensor<4xi32>
    %idx = arith.constant dense<1> : tensor<1xi32>
    %g = tt.gather %flat[%idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
    %v = tt.unsplat %g : tensor<1xi32>
    tt.return %v : i32
  }
  tt.func public @tgt(%x: tensor<2x2xi32>) -> i32 {
    %flat = tt.reshape %x : tensor<2x2xi32> -> tensor<4xi32>
    %idx = arith.constant dense<2> : tensor<1xi32>
    %g = tt.gather %flat[%idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
    %v = tt.unsplat %g : tensor<1xi32>
    tt.return %v : i32
  }
}
