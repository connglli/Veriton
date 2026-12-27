// Ported from Alive2: alive-tv/memory/store-poison.srctgt.ll
module {
  tt.func public @src() {
    %p = ub.poison : !tt.ptr<i8>
    %z = arith.constant 0 : i8
    tt.store %p, %z : !tt.ptr<i8>
    tt.return
  }
  tt.func public @tgt() {
    tt.return
  }
}
