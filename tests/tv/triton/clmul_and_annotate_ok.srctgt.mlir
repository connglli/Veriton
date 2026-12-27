// Verify tt.clmul (GF(2) carry-less multiply) and tt.annotate identity semantics.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func @src(%x: tensor<4xi32>, %a: tensor<4xi8>, %b: tensor<4xi8>) -> (tensor<4xi32>, tensor<4xi8>) {
    %c3 = arith.constant dense<3> : tensor<4xi32>
    %p = tt.clmul %x, %c3 : tensor<4xi32>
    %q = tt.clmul %a, %b : tensor<4xi8>
    %qa = tt.annotate %q {tt.divisibility = dense<1> : tensor<1xi32>} : tensor<4xi8>
    tt.return %p, %qa : tensor<4xi32>, tensor<4xi8>
  }

  tt.func @tgt(%x: tensor<4xi32>, %a: tensor<4xi8>, %b: tensor<4xi8>) -> (tensor<4xi32>, tensor<4xi8>) {
    %c1 = arith.constant dense<1> : tensor<4xi32>
    %x1 = arith.shli %x, %c1 : tensor<4xi32>
    %p = arith.xori %x, %x1 : tensor<4xi32>
    %q = tt.clmul %b, %a : tensor<4xi8>
    tt.return %p, %q : tensor<4xi32>, tensor<4xi8>
  }
}
