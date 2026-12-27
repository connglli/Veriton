// Ported from Alive2: alive-tv/memory/punning-floatint.src.ll
module {
  tt.func public @src(%ptr: !tt.ptr<i32>, %f: f32) -> f32 {
    %if = tt.bitcast %f : f32 -> i32
    tt.store %ptr, %if : !tt.ptr<i32>
    %pf = tt.bitcast %ptr : !tt.ptr<i32> -> !tt.ptr<f32>
    %f2 = tt.load %pf : !tt.ptr<f32>
    tt.return %f2 : f32
  }
  tt.func public @tgt(%ptr: !tt.ptr<i32>, %f: f32) -> f32 {
    %if = tt.bitcast %f : f32 -> i32
    tt.store %ptr, %if : !tt.ptr<i32>
    tt.return %f : f32
  }
}
