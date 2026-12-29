// Verify entry tt.constancy on f8E4M3FN enforces bitwise equality (including
// +NaN 0x7f vs -NaN 0xff) so bitcast + gather constancy optimizations verify.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: bash -c 'out=$(%veriton-eval --arg=0="[0x7f, 0xff]" %s); rc=$?; test "$rc" -eq 3 && echo "$out" | grep -q "DISAGREE_SRC_UB"'
module {
  tt.func public @src(%x: tensor<2xf8E4M3FN> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xi8> {
    %b = arith.bitcast %x : tensor<2xf8E4M3FN> to tensor<2xi8>
    tt.return %b : tensor<2xi8>
  }

  tt.func public @tgt(%x: tensor<2xf8E4M3FN> {tt.constancy = dense<2> : tensor<1xi32>}) -> tensor<2xi8> {
    %b = arith.bitcast %x : tensor<2xf8E4M3FN> to tensor<2xi8>
    %c0 = arith.constant dense<[0, 0]> : tensor<2xi32>
    %g = tt.gather %b[%c0] {axis = 0 : i32} : (tensor<2xi8>, tensor<2xi32>) -> tensor<2xi8>
    tt.return %g : tensor<2xi8>
  }
}
