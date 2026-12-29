// Upstream Triton regression: python/test/unit/language/test_core.py (test_while_condition)
// Replacing slt with sle in scf.while condition runs one extra iteration.
// TEST-ARGS: --unroll=6
// ERROR: Value mismatch
module {
  tt.func public @src(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res:2 = scf.while (%i = %c0, %s = %c0) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi slt, %i, %n : i32
      scf.condition(%cond) %i, %s : i32, i32
    } do {
    ^bb0(%i: i32, %s: i32):
      %ni = arith.addi %i, %c1 : i32
      %ns = arith.addi %s, %i : i32
      scf.yield %ni, %ns : i32, i32
    }
    tt.return %res#1 : i32
  }

  tt.func public @tgt(%n: i32) -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %res:2 = scf.while (%i = %c0, %s = %c0) : (i32, i32) -> (i32, i32) {
      %cond = arith.cmpi sle, %i, %n : i32
      scf.condition(%cond) %i, %s : i32, i32
    } do {
    ^bb0(%i: i32, %s: i32):
      %ni = arith.addi %i, %c1 : i32
      %ns = arith.addi %s, %i : i32
      scf.yield %ni, %ns : i32, i32
    }
    tt.return %res#1 : i32
  }
}
