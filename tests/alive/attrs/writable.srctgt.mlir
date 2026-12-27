// Ported from Alive2: alive-tv/attrs/writable.srctgt.ll
// writable dereferenceable(4) (modeled by read+write-back precondition in src) allows unconditional store.
module {
  tt.func public @src(%p: !tt.ptr<i32>) {
    %v = tt.load %p : !tt.ptr<i32>
    tt.store %p, %v : !tt.ptr<i32>
    %c42 = arith.constant 42 : i32
    %c = arith.cmpi ne, %v, %c42 : i32
    scf.if %c {
      tt.store %p, %c42 : !tt.ptr<i32>
      scf.yield
    }
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) {
    %c42 = arith.constant 42 : i32
    tt.store %p, %c42 : !tt.ptr<i32>
    tt.return
  }
}
