// Ported from Alive2: alive-tv/unreachable-2.src.ll
module {
  tt.func public @f() -> i32 {
    cf.br ^bb
  ^bb:
    %false = arith.constant false
    llvm.intr.assume %false : i1
    %p = ub.poison : i32
    tt.return %p : i32
  ^exit:
    %c1 = arith.constant 1 : i32
    tt.return %c1 : i32
  }
}
