// Upstream Triton regression: confusing arith.index_cast (sign-extending) with arith.index_castui (zero-extending).
// ERROR: Value mismatch
module {
  tt.func public @src(%x: i32) -> i64 {
    %idx = arith.index_castui %x : i32 to index
    %r = arith.index_castui %idx : index to i64
    tt.return %r : i64
  }

  tt.func public @tgt(%x: i32) -> i64 {
    %idx = arith.index_cast %x : i32 to index
    %r = arith.index_cast %idx : index to i64
    tt.return %r : i64
  }
}
