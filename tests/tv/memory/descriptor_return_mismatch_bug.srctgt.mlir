// Verify returning mismatched !tt.tensordesc values is caught by veriton-tv,
// --concrete-precheck, and veriton-eval (not silently skipped).
// RUN: not %veriton-tv %s | grep -q "Value mismatch"
// RUN: not %veriton-tv --concrete-precheck %s | grep -q "Value mismatch"
// RUN: not %veriton-eval --arg=0=0x10000 --arg=1=8 --arg=2=16 %s | grep -q "CONFIRMED_VAL: ret\[0\]\.shape\[0\] mismatch"
module {
  tt.func @src(%base: !tt.ptr<i32>, %sh0: i32, %sh1: i32) -> !tt.tensordesc<1x8xi32> {
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%sh0, %sh1], [%c8, %c1] : <i32>, <1x8xi32>
    tt.return %d : !tt.tensordesc<1x8xi32>
  }

  tt.func @tgt(%base: !tt.ptr<i32>, %sh0: i32, %sh1: i32) -> !tt.tensordesc<1x8xi32> {
    %c1_32 = arith.constant 1 : i32
    %bad = arith.addi %sh0, %c1_32 : i32
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%bad, %sh1], [%c8, %c1] : <i32>, <1x8xi32>
    tt.return %d : !tt.tensordesc<1x8xi32>
  }
}
