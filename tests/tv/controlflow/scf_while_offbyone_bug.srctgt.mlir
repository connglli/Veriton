// Off-by-one condition (sge vs sgt) in scf.while causes mismatch.
// TEST-ARGS: --unroll=6
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %r:2 = scf.while (%i = %c3, %acc = %c0) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi sgt, %i, %c0 : i32
      scf.condition(%cond) %i, %acc : i32, i32
    } do {
    ^bb0(%i: i32, %acc: i32):
      %ni = arith.subi %i, %c1 : i32
      %na = arith.addi %acc, %c1 : i32
      scf.yield %ni, %na : i32, i32
    }
    tt.return %r#1 : i32
  }
  tt.func public @tgt() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c3 = arith.constant 3 : i32
    %r:2 = scf.while (%i = %c3, %acc = %c0) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi sge, %i, %c0 : i32
      scf.condition(%cond) %i, %acc : i32, i32
    } do {
    ^bb0(%i: i32, %acc: i32):
      %ni = arith.subi %i, %c1 : i32
      %na = arith.addi %acc, %c1 : i32
      scf.yield %ni, %na : i32, i32
    }
    tt.return %r#1 : i32
  }
}
