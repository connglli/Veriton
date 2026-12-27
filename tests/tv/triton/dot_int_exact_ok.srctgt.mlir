// Sound: 2x2 integer dot product matches explicit scalar math.
module {
  tt.func public @src(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>) -> tensor<2x2xi32> {
    %c0 = arith.constant dense<0> : tensor<2x2xi32>
    %d = tt.dot %a, %b, %c0 : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xi32>
    tt.return %d : tensor<2x2xi32>
  }
  tt.func public @tgt(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>) -> tensor<2x2xi32> {
    %c0 = arith.constant dense<0> : tensor<2x2xi32>
    %d = tt.dot %a, %b, %c0 : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xi32>
    tt.return %d : tensor<2x2xi32>
  }
}
