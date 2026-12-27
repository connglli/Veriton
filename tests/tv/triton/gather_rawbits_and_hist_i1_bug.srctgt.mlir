// Verify tt.gather preserves NaN rawBits (for bitcast) and tt.histogram keeps
// bins >= 2^bw at zero rather than aliasing modulo 2^bw.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
module {
  tt.func @src(%x: tensor<4xf32>, %idx: tensor<4xi32>, %b: tensor<4xi1>) -> (tensor<4xi32>, tensor<4xi32>) {
    %g = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>
    %bc = tt.bitcast %g : tensor<4xf32> -> tensor<4xi32>
    %h = tt.histogram %b : tensor<4xi1> -> tensor<4xi32>
    tt.return %bc, %h : tensor<4xi32>, tensor<4xi32>
  }
  tt.func @tgt(%x: tensor<4xf32>, %idx: tensor<4xi32>, %b: tensor<4xi1>) -> (tensor<4xi32>, tensor<4xi32>) {
    %g = tt.gather %x[%idx] {axis = 0 : i32} : (tensor<4xf32>, tensor<4xi32>) -> tensor<4xf32>
    %isnan = arith.cmpf uno, %g, %g : tensor<4xf32>
    %qnan = arith.constant dense<2143289344> : tensor<4xi32>
    %bc = tt.bitcast %g : tensor<4xf32> -> tensor<4xi32>
    %r = arith.select %isnan, %qnan, %bc : tensor<4xi1>, tensor<4xi32>
    %h = tt.histogram %b : tensor<4xi1> -> tensor<4xi32>
    %rng = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %c2 = arith.constant dense<2> : tensor<4xi32>
    %c0 = arith.constant dense<0> : tensor<4xi32>
    %lt = arith.cmpi slt, %rng, %c2 : tensor<4xi32>
    %h2 = arith.select %lt, %h, %c0 : tensor<4xi1>, tensor<4xi32>
    tt.return %r, %h2 : tensor<4xi32>, tensor<4xi32>
  }
}
