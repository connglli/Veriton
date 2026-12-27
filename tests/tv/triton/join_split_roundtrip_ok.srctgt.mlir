// Sound: split(join(a, b)) == (a, b).
module {
  tt.func public @src(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %j = tt.join %a, %b : tensor<4xi32> -> tensor<4x2xi32>
    %x, %y = tt.split %j : tensor<4x2xi32> -> tensor<4xi32>
    tt.return %x, %y : tensor<4xi32>, tensor<4xi32>
  }
  tt.func public @tgt(%a: tensor<4xi32>, %b: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    tt.return %a, %b : tensor<4xi32>, tensor<4xi32>
  }
}
