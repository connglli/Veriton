// Sound: masked overwrite to the same slot resolves via pure-BV read-over-write unroll to select(mask, y, x).
module {
  tt.func public @src(%p: !tt.ptr<i32>, %x: i32, %y: i32, %m: i1) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    tt.store %p, %y, %m : !tt.ptr<i32>
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %x: i32, %y: i32, %m: i1) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    tt.store %p, %y, %m : !tt.ptr<i32>
    %r = arith.select %m, %y, %x : i32
    tt.return %r : i32
  }
}
