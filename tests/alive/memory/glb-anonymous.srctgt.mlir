// Ported from Alive2: alive-tv/memory/glb-anonymous.src.ll
module {
  tt.func public @src(%p0: !tt.ptr<i8>, %p1: !tt.ptr<i32>) {
    %unused = tt.load %p0 : !tt.ptr<i8>
    %c1 = arith.constant 1 : i32
    tt.store %p1, %c1 : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p0: !tt.ptr<i8>, %p1: !tt.ptr<i32>) {
    %c1 = arith.constant 1 : i32
    tt.store %p1, %c1 : !tt.ptr<i32>
    tt.return
  }
}
