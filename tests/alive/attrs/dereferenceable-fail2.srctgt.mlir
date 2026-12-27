// Ported from Alive2: alive-tv/attrs/dereferenceable-fail2.srctgt.ll
// ERROR: Source is more defined than target
// dereferenceable(1) guarantees readability only, NOT writability (validWrite may be false when *p == 42).
module {
  tt.func public @src(%p: !tt.ptr<i8>) {
    %v = tt.load %p : !tt.ptr<i8>
    %c42 = arith.constant 42 : i8
    %c = arith.cmpi ne, %v, %c42 : i8
    scf.if %c {
      tt.store %p, %c42 : !tt.ptr<i8>
      scf.yield
    }
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i8>) {
    %c42 = arith.constant 42 : i8
    tt.store %p, %c42 : !tt.ptr<i8>
    tt.return
  }
}
