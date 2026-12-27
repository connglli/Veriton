// Ported from Alive2: unit/vector/vadd.opt
module {
  tt.func @add_i4() -> tensor<2xi4> {
    %a = arith.constant dense<[3, -5]> : tensor<2xi4>
    %b = arith.constant dense<[3, 6]> : tensor<2xi4>
    %r = arith.addi %a, %b : tensor<2xi4>
    tt.return %r : tensor<2xi4>
  }

  tt.func @add_i8() -> tensor<2xi8> {
    %a = arith.constant dense<[3, 11]> : tensor<2xi8>
    %b = arith.constant dense<[3, 6]> : tensor<2xi8>
    %r = arith.addi %a, %b : tensor<2xi8>
    tt.return %r : tensor<2xi8>
  }
}
