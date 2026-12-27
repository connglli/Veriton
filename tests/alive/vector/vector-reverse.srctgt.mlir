// Ported from Alive2: alive-tv/vector/vector-reverse.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: tensor<4xi32>) -> tensor<4xi32> {
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c3 = arith.constant dense<3> : tensor<4xi32>
    %rev_idx = arith.subi %c3, %rng : tensor<4xi32>
    %r = tt.gather %a[%rev_idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
  tt.func public @tgt(%a: tensor<4xi32>) -> tensor<4xi32> {
    %idx = arith.constant dense<[3, 2, 1, 0]> : tensor<4xi32>
    %r = tt.gather %a[%idx] {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<4xi32>
    tt.return %r : tensor<4xi32>
  }
}
