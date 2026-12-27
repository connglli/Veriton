// Ported from Alive2: alive-tv/shufflevec-undef.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%a: i32) -> tensor<2xi32> {
    %sa = tt.splat %a : i32 -> tensor<1xi32>
    %p = ub.poison : tensor<1xi32>
    %j = tt.join %sa, %p : tensor<1xi32> -> tensor<1x2xi32>
    %ie = tt.reshape %j : tensor<1x2xi32> -> tensor<2xi32>
    %idx = arith.constant dense<[0, 0]> : tensor<2xi32>
    %ret = tt.gather %ie[%idx] {axis = 0 : i32} : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi32>
    tt.return %ret : tensor<2xi32>
  }
  tt.func public @tgt(%a: i32) -> tensor<2xi32> {
    %ret = tt.splat %a : i32 -> tensor<2xi32>
    tt.return %ret : tensor<2xi32>
  }
}
