// Sound: storing negf(negf(%x)) to global memory preserves exact NaN payload bits.
module {
  tt.func public @src(%p: !tt.ptr<f32>, %x: f32) {
    %n1 = arith.negf %x : f32
    %n2 = arith.negf %n1 : f32
    tt.store %p, %n2 : !tt.ptr<f32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<f32>, %x: f32) {
    tt.store %p, %x : !tt.ptr<f32>
    tt.return
  }
}
