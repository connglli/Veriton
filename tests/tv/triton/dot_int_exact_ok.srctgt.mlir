// Sound: 2x2 integer dot product with accumulator equals zero-init dot plus arith.addi.
// Non-identical @src/@tgt ensures syntactic_fastpath=no and full Z3 verification.
// RUN: bash -c 'set -o pipefail; out=$(%veriton-tv --smt-stats %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "Transformation seems to be correct!" && echo "$out" | grep -q "syntactic_fastpath=no"'
module {
  tt.func public @src(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>, %c: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %d = tt.dot %a, %b, %c : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xi32>
    tt.return %d : tensor<2x2xi32>
  }
  tt.func public @tgt(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>, %c: tensor<2x2xi32>) -> tensor<2x2xi32> {
    %c0 = arith.constant dense<0> : tensor<2x2xi32>
    %d0 = tt.dot %a, %b, %c0 : tensor<2x2xi8> * tensor<2x2xi8> -> tensor<2x2xi32>
    %d = arith.addi %d0, %c : tensor<2x2xi32>
    tt.return %d : tensor<2x2xi32>
  }
}
