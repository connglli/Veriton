// Sound: scf.for with >64-bit i128 induction bounds falls back cleanly without truncating APInt.
module {
  tt.func public @src(%init: i128) -> i128 {
    %c0 = arith.constant 0 : i128
    %c3 = arith.constant 3 : i128
    %c1 = arith.constant 1 : i128
    %r = scf.for %i = %c0 to %c3 step %c1 iter_args(%acc = %init) -> (i128) : i128 {
      %next = arith.addi %acc, %i : i128
      scf.yield %next : i128
    }
    tt.return %r : i128
  }
  tt.func public @tgt(%init: i128) -> i128 {
    %c3 = arith.constant 3 : i128
    %r = arith.addi %init, %c3 : i128
    tt.return %r : i128
  }
}
