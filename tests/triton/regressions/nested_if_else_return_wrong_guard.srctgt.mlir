// Upstream Triton regression: python/test/unit/language/test_core.py (test_nested_if_else_return)
// Dropping the outer branch guard in a 3-level nested early-return sequence returns the wrong value.
// ERROR: Value mismatch
module {
  tt.func public @src(%c1: i1, %c2: i1, %c3: i1) -> i32 {
    %k1 = arith.constant 1 : i32
    %k2 = arith.constant 2 : i32
    %k3 = arith.constant 3 : i32
    %k4 = arith.constant 4 : i32
    %r = scf.if %c1 -> (i32) {
      %r1 = scf.if %c2 -> (i32) {
        scf.yield %k1 : i32
      } else {
        %r2 = scf.if %c3 -> (i32) {
          scf.yield %k2 : i32
        } else {
          scf.yield %k3 : i32
        }
        scf.yield %r2 : i32
      }
      scf.yield %r1 : i32
    } else {
      scf.yield %k4 : i32
    }
    tt.return %r : i32
  }

  tt.func public @tgt(%c1: i1, %c2: i1, %c3: i1) -> i32 {
    %k1 = arith.constant 1 : i32
    %k2 = arith.constant 2 : i32
    %k3 = arith.constant 3 : i32
    %k4 = arith.constant 4 : i32
    %r = scf.if %c1 -> (i32) {
      %r1 = scf.if %c2 -> (i32) {
        scf.yield %k1 : i32
      } else {
        scf.yield %k2 : i32
      }
      scf.yield %r1 : i32
    } else {
      scf.yield %k4 : i32
    }
    tt.return %r : i32
  }
}
