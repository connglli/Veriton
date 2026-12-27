// Ported from Alive2: alive-tv/vector/vector-poison-2.srctgt.ll
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%a: i32) -> i32 {
    %max = arith.constant 2147483647 : i32
    %c100 = arith.constant 100 : i32
    %poison = arith.addi %max, %c100 overflow<nsw> : i32
    %sa = tt.splat %a : i32 -> tensor<2xi32>
    %sp = tt.splat %poison : i32 -> tensor<2xi32>
    %m = arith.constant dense<[false, true]> : tensor<2xi1>
    %v2 = arith.select %m, %sa, %sp : tensor<2xi1>, tensor<2xi32>
    %idx1 = arith.constant dense<[1]> : tensor<1xi32>
    %g = tt.gather %v2[%idx1] {axis = 0 : i32} : (tensor<2xi32>, tensor<1xi32>) -> tensor<1xi32>
    %w = tt.unsplat %g : tensor<1xi32>
    tt.return %w : i32
  }
  tt.func public @tgt(%a: i32) -> i32 {
    %max = arith.constant 2147483647 : i32
    %c100 = arith.constant 100 : i32
    %poison = arith.addi %max, %c100 overflow<nsw> : i32
    tt.return %poison : i32
  }
}
