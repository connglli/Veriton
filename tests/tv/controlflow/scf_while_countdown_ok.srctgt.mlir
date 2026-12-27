// Sound: scf.while counting down from 3 to 0 executes 3 iterations.
// TEST-ARGS: --unroll=6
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
      %na = arith.addi %acc, %i : i32
      scf.yield %ni, %na : i32, i32
    }
    tt.return %r#1 : i32
  }
  tt.func public @tgt() -> i32 {
    %c6 = arith.constant 6 : i32
    tt.return %c6 : i32
  }
}
