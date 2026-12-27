// Ported from Alive2: alive-tv/memory/store-nan.src.ll
module {
  tt.func public @src(%ptr: !tt.ptr<f16>) -> f16 {
    %z = arith.constant 0.0 : f16
    %f = arith.divf %z, %z : f16
    tt.store %ptr, %f : !tt.ptr<f16>
    %x = tt.load %ptr : !tt.ptr<f16>
    tt.return %x : f16
  }
  tt.func public @tgt(%ptr: !tt.ptr<f16>) -> f16 {
    %z = arith.constant 0.0 : f16
    %f = arith.divf %z, %z : f16
    tt.store %ptr, %f : !tt.ptr<f16>
    tt.return %f : f16
  }
}
