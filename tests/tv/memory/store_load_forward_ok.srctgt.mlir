// Sound: storing %v to %p then loading %p yields %v.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    tt.store %p, %v : !tt.ptr<i32>
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    tt.store %p, %v : !tt.ptr<i32>
    tt.return %v : i32
  }
}
