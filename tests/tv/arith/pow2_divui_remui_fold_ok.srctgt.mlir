// Sound: power-of-2 divui/remui and BV algebraic identities fold cleanly in Z3Wrap.
module {
  tt.func public @src(%x: i64) -> i64 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c16 = arith.constant 16 : i64
    %c3 = arith.constant 3 : i64
    %q = arith.divui %x, %c16 : i64
    %r = arith.remui %x, %c16 : i64
    %t1 = arith.addi %q, %c0 : i64
    %t2 = arith.muli %t1, %c1 : i64
    %z = arith.xori %r, %r : i64
    %t3 = arith.ori %t2, %z : i64
    %s = arith.shli %t3, %c3 : i64
    %out = arith.addi %s, %r : i64
    tt.return %out : i64
  }
  tt.func public @tgt(%x: i64) -> i64 {
    %c4 = arith.constant 4 : i64
    %c3 = arith.constant 3 : i64
    %c15 = arith.constant 15 : i64
    %q = arith.shrui %x, %c4 : i64
    %r = arith.andi %x, %c15 : i64
    %s = arith.shli %q, %c3 : i64
    %out = arith.addi %s, %r : i64
    tt.return %out : i64
  }
}
