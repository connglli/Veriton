// Unsound: non-escaping pointers %p and %q can still alias under compact pointer bitwidth.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %v: i32) -> i32 {
    %x = tt.load %q : !tt.ptr<i32>
    tt.store %p, %v : !tt.ptr<i32>
    tt.return %x : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>, %v: i32) -> i32 {
    tt.store %p, %v : !tt.ptr<i32>
    %x = tt.load %q : !tt.ptr<i32>
    tt.return %x : i32
  }
}
