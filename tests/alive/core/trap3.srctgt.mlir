// Ported from Alive2: alive-tv/trap3.srctgt.ll
module {
  tt.func public @src(%ptr: !tt.ptr<i8>) {
    %c0 = arith.constant 0 : i8
    tt.store %ptr, %c0 : !tt.ptr<i8>
    %f = arith.constant false
    tt.assert %f, "trap" : i1
    tt.return
  }
  tt.func public @tgt(%ptr: !tt.ptr<i8>) {
    %c1 = arith.constant 1 : i8
    tt.store %ptr, %c1 : !tt.ptr<i8>
    %f = arith.constant false
    tt.assert %f, "trap" : i1
    tt.return
  }
}
