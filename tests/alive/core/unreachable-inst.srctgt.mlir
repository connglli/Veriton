// Ported from Alive2: alive-tv/unreachable-inst.srctgt.ll
module {
  tt.func public @src() {
    tt.return
  ^bogusBB(%inc: f64):
    %c1 = arith.constant 1.000000e+00 : f64
    %inc1 = arith.addf %inc, %c1 : f64
    %inc2 = arith.addf %inc1, %c1 : f64
    cf.br ^bogusBB(%inc2 : f64)
  }
  tt.func public @tgt() {
    tt.return
  }
}
