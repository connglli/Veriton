// Verify global memory side effects inside a tt.call callee are tracked
// accurately by both analyzeGlobalMem and symbolic execution.
// RUN: not %veriton-tv %s | grep -q "Mismatch in global memory"
module {
  tt.func private @write_helper(%p: !tt.ptr<i32>, %v: i32) {
    tt.store %p, %v : !tt.ptr<i32>
    tt.return
  }

  tt.func @src(%p: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %v: i32) {
    tt.call @write_helper(%p, %v) : (!tt.ptr<i32>, i32) -> ()
    tt.return
  }

  tt.func @tgt(%p: !tt.ptr<i32> {tt.divisibility = 16 : i32}, %v: i32) {
    %c1 = arith.constant 1 : i32
    %v2 = arith.addi %v, %c1 : i32
    tt.store %p, %v2 : !tt.ptr<i32>
    tt.return
  }
}
