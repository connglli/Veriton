// Ported from Alive2: alive-tv/attrs/memory_globals.srctgt.ll
// ERROR: Mismatch in global memory
module {
  tt.func public @src(%x: !tt.ptr<i32>) {
    %z = arith.constant 0 : i32
    tt.store %x, %z : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%x: !tt.ptr<i32>) {
    %c1 = arith.constant 1 : i32
    tt.store %x, %c1 : !tt.ptr<i32>
    tt.return
  }
}
