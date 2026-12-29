// Upstream Triton regression: branching on an unguarded nsw comparison introduces poison-branch UB.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c0 = arith.constant 0 : i32
    %s = arith.addi %x, %c1 : i32
    %lt = arith.cmpi slt, %s, %c0 : i32
    cf.cond_br %lt, ^bb1, ^bb2
  ^bb1:
    tt.return %c1 : i32
  ^bb2:
    tt.return %c0 : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %c1 = arith.constant 1 : i32
    %c0 = arith.constant 0 : i32
    %s = arith.addi %x, %c1 overflow<nsw> : i32
    %lt = arith.cmpi slt, %s, %c0 : i32
    cf.cond_br %lt, ^bb1, ^bb2
  ^bb1:
    tt.return %c1 : i32
  ^bb2:
    tt.return %c0 : i32
  }
}
