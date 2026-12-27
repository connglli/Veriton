// Ported from Alive2: alive-tv/refinement/global-fail.src.ll
// ERROR: Mismatch in global memory
module {
  tt.func public @f(%x: !tt.ptr<i32>) {
    %c10 = arith.constant 10 : i32
    tt.store %x, %c10 : !tt.ptr<i32>
    tt.return
  }
}
