// Verify tt.gather zero-extends sub-32-bit indices (i1, i8, i16) per Triton's
// GatherOpToLLVM lowering, rather than sign-extending i1(1) -> -1 or i8(200) -> -56.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-tv --concrete-precheck %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-eval --eval --func=src --arg=0="[10.0, 20.0]" --arg=1="[1, 0]" %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "ret_0 = \[20 (0x41a00000), 10 (0x41200000)\]" && echo "$out" | grep -q "Return poison: no"'
// RUN: %veriton-exec --check-ub --check-poison --func=gather_i8_hi --arg=0=200 %s | grep -q "Return poison: unreachable"
// RUN: bash -c 'out=$(%veriton-eval --eval --func=gather_i8_hi --arg=0=200 %s); rc=$?; test "$rc" -eq 0 && echo "$out" | grep -q "ret_0 = \[0xc8, 0xc8\]" && echo "$out" | grep -q "Return poison: no"'
module {
  tt.func public @src(%s: tensor<2xf32>, %idx: tensor<2xi1>) -> tensor<2xf32> {
    %r = tt.gather %s[%idx] {axis = 0 : i32} : (tensor<2xf32>, tensor<2xi1>) -> tensor<2xf32>
    tt.return %r : tensor<2xf32>
  }

  tt.func public @tgt(%s: tensor<2xf32>, %idx: tensor<2xi1>) -> tensor<2xf32> {
    %r = tt.gather %s[%idx] {axis = 0 : i32} : (tensor<2xf32>, tensor<2xi1>) -> tensor<2xf32>
    %bogus = arith.constant dense<999.0> : tensor<2xf32>
    %sel = arith.select %idx, %bogus, %r : tensor<2xi1>, tensor<2xf32>
    tt.return %sel : tensor<2xf32>
  }

  tt.func public @gather_i8_hi(%idx: tensor<2xi8>) -> tensor<2xi32> {
    %src = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %g = tt.gather %src[%idx] {axis = 0 : i32} : (tensor<256xi32>, tensor<2xi8>) -> tensor<2xi32>
    tt.return %g : tensor<2xi32>
  }
}
