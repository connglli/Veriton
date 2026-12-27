// Verify equivalent !tt.tensordesc return values pass in both veriton-tv and veriton-eval.
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
// RUN: %veriton-eval --arg=0=0x10000 --arg=1=8 --arg=2=16 %s | grep -q "DISAGREE_EQUAL"
module {
  tt.func @src(%base: !tt.ptr<i32>, %sh0: i32, %sh1: i32) -> !tt.tensordesc<1x8xi32> {
    %c0 = arith.constant 0 : i32
    %s0 = arith.addi %sh0, %c0 : i32
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%s0, %sh1], [%c8, %c1] : <i32>, <1x8xi32>
    tt.return %d : !tt.tensordesc<1x8xi32>
  }

  tt.func @tgt(%base: !tt.ptr<i32>, %sh0: i32, %sh1: i32) -> !tt.tensordesc<1x8xi32> {
    %c8 = arith.constant 8 : i64
    %c1 = arith.constant 1 : i64
    %d = tt.make_tensor_descriptor %base, [%sh0, %sh1], [%c8, %c1] : <i32>, <1x8xi32>
    tt.return %d : !tt.tensordesc<1x8xi32>
  }
}
