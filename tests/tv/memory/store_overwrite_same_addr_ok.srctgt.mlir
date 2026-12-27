// Sound: repeated overwrites to the same address deduplicate writtenAddrs_ and forward the latest value.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %a: i32, %b: i32, %c: i32) -> i32 {
    tt.store %p, %a : !tt.ptr<i32>
    tt.store %p, %b : !tt.ptr<i32>
    tt.store %p, %c : !tt.ptr<i32>
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %a: i32, %b: i32, %c: i32) -> i32 {
    tt.store %p, %c : !tt.ptr<i32>
    tt.return %c : i32
  }
}
