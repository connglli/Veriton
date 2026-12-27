// Writing back the same value already at %p (loaded first) is silent to value diff,
// but writing when %c == false touches an address %src never wrote -> CONFIRMED_OOB_WRITE_UB!
// RUN: not %veriton-eval --arg=0=#x2000 --arg=1=0 %s | grep -q "CONFIRMED_OOB_WRITE_UB"
module {
  tt.func public @src(%p: !tt.ptr<i32>, %c: i1) {
    %v = tt.load %p : !tt.ptr<i32>
    tt.store %p, %v, %c : !tt.ptr<i32>
    tt.return
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %c: i1) {
    %v = tt.load %p : !tt.ptr<i32>
    tt.store %p, %v : !tt.ptr<i32>
    tt.return
  }
}
