// Upstream Triton regression: adding nneg to arith.extui produces poison on negative signed inputs.
// ERROR: Target is more poisonous than source
module {
  tt.func public @src(%x: i16) -> i32 {
    %r = arith.extui %x : i16 to i32
    tt.return %r : i32
  }

  tt.func public @tgt(%x: i16) -> i32 {
    %r = arith.extui %x nneg : i16 to i32
    tt.return %r : i32
  }
}
