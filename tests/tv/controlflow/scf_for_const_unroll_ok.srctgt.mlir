// Sound: constant-bound scf.for summing 0..4 equals 6.
module {
  tt.func public @src() -> i32 {
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c4 = arith.constant 4 : i32
    %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %c0) -> (i32) : i32 {
      %n = arith.addi %acc, %i : i32
      scf.yield %n : i32
    }
    tt.return %r : i32
  }
  tt.func public @tgt() -> i32 {
    %c6 = arith.constant 6 : i32
    tt.return %c6 : i32
  }
}
