// Ported from Alive2: alive-tv/memory/store-removal.src.ll
module {
  tt.func public @f(%p: !tt.ptr<i8>) {
    %v = tt.load %p : !tt.ptr<i8>
    tt.store %p, %v : !tt.ptr<i8>
    tt.return
  }
  tt.func public @f2(%p: !tt.ptr<i64>) {
    %v = tt.load %p : !tt.ptr<i64>
    tt.store %p, %v : !tt.ptr<i64>
    tt.return
  }
}
