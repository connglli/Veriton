// Ported from Alive2: alive-tv/trap.srctgt.ll
module {
  tt.func public @src(%dummyptr: !tt.ptr<i8>) {
    %f = arith.constant false
    tt.assert %f, "trap" : i1
    %c0 = arith.constant 0 : i8
    tt.store %dummyptr, %c0 : !tt.ptr<i8>
    tt.return
  }
  tt.func public @tgt(%dummyptr: !tt.ptr<i8>) {
    %f = arith.constant false
    tt.assert %f, "trap" : i1
    tt.return
  }
}
