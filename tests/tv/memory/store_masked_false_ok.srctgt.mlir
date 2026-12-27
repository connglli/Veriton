// Sound: store with mask=false is a no-op.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) {
    %f = arith.constant false
    tt.store %p, %v, %f : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) {
    tt.return
  }
}
