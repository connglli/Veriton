// Upstream Triton regression: python/test/unit/language/test_core.py (test_for_iv)
// Narrowing a 64-bit loop induction variable (2^35..2^35+4) to i32 loses the high bits.
// ERROR: Value mismatch
module {
  tt.func public @src() -> i64 {
    %lo = arith.constant 34359738368 : i64
    %hi = arith.constant 34359738372 : i64
    %c1 = arith.constant 1 : i64
    %c0 = arith.constant 0 : i64
    %res = scf.for %i = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i64) : i64 {
      %n = arith.addi %acc, %i : i64
      scf.yield %n : i64
    }
    tt.return %res : i64
  }

  tt.func public @tgt() -> i64 {
    %lo = arith.constant 0 : i32
    %hi = arith.constant 4 : i32
    %c1 = arith.constant 1 : i32
    %c0 = arith.constant 0 : i64
    %res = scf.for %i = %lo to %hi step %c1 iter_args(%acc = %c0) -> (i64) : i32 {
      %ie = arith.extsi %i : i32 to i64
      %n = arith.addi %acc, %ie : i64
      scf.yield %n : i64
    }
    tt.return %res : i64
  }
}
