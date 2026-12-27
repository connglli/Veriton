// Sound: negf(negf(%x)) bitcast to i32 preserves exact NaN payload bits when bitcast is present.
module {
  tt.func public @src(%x: f32) -> i32 {
    %n1 = arith.negf %x : f32
    %n2 = arith.negf %n1 : f32
    %b = arith.bitcast %n2 : f32 to i32
    tt.return %b : i32
  }
  tt.func public @tgt(%x: f32) -> i32 {
    %b = arith.bitcast %x : f32 to i32
    tt.return %b : i32
  }
}
