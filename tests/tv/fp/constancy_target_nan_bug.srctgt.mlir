// Verify target tt.constancy on f8E4M3FN enforces bitwise equality (including
// NaN sign 0x7f vs 0xff), so strengthening constancy on NaNs is rejected.
// RUN: bash -c 'out=$(%veriton-tv %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "Transformation doesn'\''t verify!"'
// RUN: bash -c 'out=$(%veriton-eval --arg=0="[0x7f, 0xff]" %s); rc=$?; test "$rc" -eq 1 && echo "$out" | grep -q "CONFIRMED_UB"'
module {
  tt.func public @src(%x: tensor<2xf8E4M3FN>) -> i32 {
    %u = arith.cmpf uno, %x, %x : tensor<2xf8E4M3FN>
    tt.assert %u, "both nan" : tensor<2xi1>
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }

  tt.func public @tgt(%x: tensor<2xf8E4M3FN> {tt.constancy = dense<2> : tensor<1xi32>}) -> i32 {
    %u = arith.cmpf uno, %x, %x : tensor<2xf8E4M3FN>
    tt.assert %u, "both nan" : tensor<2xi1>
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
