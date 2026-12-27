// Ported from Alive2: alive-tv/unreachable-void-2.src.ll
module {
  tt.func public @f() {
    cf.br ^bb
  ^bb:
    %false = arith.constant false
    llvm.intr.assume %false : i1
    tt.return
  ^exit:
    %false2 = arith.constant false
    llvm.intr.assume %false2 : i1
    tt.return
  }
}
