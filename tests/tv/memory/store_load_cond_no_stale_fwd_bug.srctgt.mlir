// Unsound: conditional store or scf.if store must NOT be bypassed by stale store-to-load forwarding.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%p: !tt.ptr<i32>, %x: i32, %y: i32, %c: i1) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    scf.if %c {
      tt.store %p, %y : !tt.ptr<i32>
    }
    %r = tt.load %p : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %x: i32, %y: i32, %c: i1) -> i32 {
    tt.store %p, %x : !tt.ptr<i32>
    scf.if %c {
      tt.store %p, %y : !tt.ptr<i32>
    }
    tt.return %x : i32
  }
}
