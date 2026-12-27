// Sound: tt.bitcast f32 -> i32 -> f32 preserves all bits.
module {
  tt.func public @src(%x: f32) -> f32 {
    %i = tt.bitcast %x : f32 -> i32
    %r = tt.bitcast %i : i32 -> f32
    tt.return %r : f32
  }
  tt.func public @tgt(%x: f32) -> f32 {
    tt.return %x : f32
  }
}
