// Ported from Alive2: alive-tv/unreachable-fail.tgt.ll
module {
  tt.func public @f() -> i32 {
    %false = arith.constant false
    llvm.intr.assume %false : i1
    %p = ub.poison : i32
    tt.return %p : i32
  }
}
