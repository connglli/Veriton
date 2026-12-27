// Verify tt.gather widens narrow signed indices (avoiding axisLen=128 wrapping
// to -128 in i8) so valid gathers are not collapsed to poison.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func @src(%x: tensor<128xf32>, %idx: tensor<128xi8>) -> tensor<128xf32> {
    %g = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<128xf32>, tensor<128xi8>) -> tensor<128xf32>
    tt.return %g : tensor<128xf32>
  }
  tt.func @tgt(%x: tensor<128xf32>, %idx: tensor<128xi8>) -> tensor<128xf32> {
    %p = ub.poison : tensor<128xf32>
    tt.return %p : tensor<128xf32>
  }
}
