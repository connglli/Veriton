// Ported from Alive2: alive-tv/unreachable-void-1.src.ll
module {
  tt.func public @f() {
    %false = arith.constant false
    llvm.intr.assume %false : i1
    tt.return
  }
}
