// Upstream Triton regression: confusing leading-zero count (math.ctlz) with trailing-zero count (math.cttz).
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i32) -> i32 {
    %r = math.ctlz %x : i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i32) -> i32 {
    %r = math.cttz %x : i32
    tt.return %r : i32
  }
}
