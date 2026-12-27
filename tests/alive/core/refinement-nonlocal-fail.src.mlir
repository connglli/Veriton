// Ported from Alive2: alive-tv/refinement/nonlocal-fail.src.ll
// ERROR: Mismatch in global memory
module {
  tt.func public @f(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) {
    %c10 = arith.constant 10 : i32
    %c20 = arith.constant 20 : i32
    tt.store %p, %c10 : !tt.ptr<i32>
    tt.store %q, %c20 : !tt.ptr<i32>
    tt.return
  }
}
