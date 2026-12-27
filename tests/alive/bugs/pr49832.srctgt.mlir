// Ported from Alive2: alive-tv/bugs/pr49832.srctgt.ll
// ERROR: Value mismatch
module {
  tt.func public @src(%input: tensor<2xi32>) -> tensor<2xi32> {
    %zeros = arith.constant dense<0> : tensor<2xi32>
    %swap_idx = arith.constant dense<[1, 0]> : tensor<2xi32>
    %cond = arith.cmpi eq, %input, %zeros : tensor<2xi32>
    %swapped = tt.gather %input[%swap_idx] {axis = 0 : i32} : (tensor<2xi32>, tensor<2xi32>) -> tensor<2xi32>
    %res = arith.select %cond, %swapped, %input : tensor<2xi1>, tensor<2xi32>
    tt.return %res : tensor<2xi32>
  }
  tt.func public @tgt(%input: tensor<2xi32>) -> tensor<2xi32> {
    tt.return %input : tensor<2xi32>
  }
}
