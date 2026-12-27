// Sound in single-CTA sequential model: atomic_store writes same bytes as tt.store.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) {
    tt.atomic_store release, gpu, %p, %v : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) {
    tt.store %p, %v : !tt.ptr<i32>
    tt.return
  }
}
