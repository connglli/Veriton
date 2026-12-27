// Ported from Alive2: alive-tv/attrs/dereferenceable2.srctgt.ll
module {
  tt.func public @src(%p: !tt.ptr<f32>) -> f32 {
    %r = tt.load %p : !tt.ptr<f32>
    tt.return %r : f32
  }
  tt.func public @tgt(%p: !tt.ptr<f32>) -> f32 {
    %c0 = arith.constant 0 : i64
    %bc = tt.addptr %p, %c0 : !tt.ptr<f32>, i64
    %r = tt.load %bc : !tt.ptr<f32>
    tt.return %r : f32
  }
}
