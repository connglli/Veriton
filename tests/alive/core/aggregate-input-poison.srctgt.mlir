// Ported from Alive2: alive-tv/aggregate-input-poison.srctgt.ll
// TEST-ARGS: --allow-poison-input
// ERROR: Target is more poisonous than source
// Represents { <2 x i32>, <2 x i32> } as tensor<2x2xi32> (per-element poison tracking).
module {
  tt.func public @src(%x: tensor<2x2xi32>) -> i32 {
    %flat = tt.reshape %x : tensor<2x2xi32> -> tensor<4xi32>
    %idx = arith.constant dense<1> : tensor<1xi32>
    %g = tt.gather %flat[%idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
    %v = tt.unsplat %g : tensor<1xi32>
    %c0 = arith.constant 0 : i32
    %r = arith.muli %v, %c0 : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%x: tensor<2x2xi32>) -> i32 {
    %flat = tt.reshape %x : tensor<2x2xi32> -> tensor<4xi32>
    %idx = arith.constant dense<2> : tensor<1xi32>
    %g = tt.gather %flat[%idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<1xi32>) -> tensor<1xi32>
    %v = tt.unsplat %g : tensor<1xi32>
    %c0 = arith.constant 0 : i32
    %r = arith.muli %v, %c0 : i32
    tt.return %r : i32
  }
}
