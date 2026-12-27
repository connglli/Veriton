// Ported from Alive2: alive-tv/refinement/global-fail.tgt.ll
module {
  tt.func public @f(%x: !tt.ptr<i32>) {
    %c20 = arith.constant 20 : i32
    tt.store %x, %c20 : !tt.ptr<i32>
    tt.return
  }
}
