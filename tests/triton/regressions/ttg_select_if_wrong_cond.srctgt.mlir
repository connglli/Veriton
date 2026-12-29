// Upstream Triton regression: test/TritonGPU/combine-select-if.mlir
// Merging arith.select(%c2, a, b) into an scf.if(%c1) with a different condition miscompiles.
// ERROR: Value mismatch
module {
  tt.func public @src(%c1: i1, %c2: i1, %a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %sel = arith.select %c2, %a, %b : tensor<4xi32>
    %ifv = scf.if %c1 -> (tensor<4xi32>) {
      %d = arith.subi %a, %b : tensor<4xi32>
      scf.yield %d : tensor<4xi32>
    } else {
      scf.yield %a : tensor<4xi32>
    }
    tt.return %sel, %ifv : tensor<4xi32>, tensor<4xi32>
  }

  tt.func public @tgt(%c1: i1, %c2: i1, %a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %r:2 = scf.if %c1 -> (tensor<4xi32>, tensor<4xi32>) {
      %d = arith.subi %a, %b : tensor<4xi32>
      scf.yield %a, %d : tensor<4xi32>, tensor<4xi32>
    } else {
      scf.yield %b, %a : tensor<4xi32>, tensor<4xi32>
    }
    tt.return %r#0, %r#1 : tensor<4xi32>, tensor<4xi32>
  }
}
