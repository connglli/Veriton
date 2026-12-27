// Ported from Alive2: alive-tv/bugs/pr43501.srctgt.ll
module {
  tt.func public @src(%A: !tt.ptr<f32>) -> !tt.ptr<f32> {
    tt.return %A : !tt.ptr<f32>
  }
  tt.func public @tgt(%A: !tt.ptr<f32>) -> !tt.ptr<f32> {
    %c0 = arith.constant 0 : i64
    %c = tt.addptr %A, %c0 : !tt.ptr<f32>, i64
    tt.return %c : !tt.ptr<f32>
  }
}
