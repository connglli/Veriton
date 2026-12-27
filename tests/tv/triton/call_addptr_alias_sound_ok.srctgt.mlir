// Verify analyzeGlobalMem keeps full 64-bit pointers when interprocedural calls
// exist (so repeated callee addptr offsets cannot under-approximate displacement).
// RUN: %veriton-tv --smt-stats %s | grep -q "ptr_bits=64"
// RUN: %veriton-tv %s | grep -q "Transformation seems to be correct!"
module {
  tt.func private @step(%p: !tt.ptr<i32>) -> !tt.ptr<i32> {
    %c1 = arith.constant 1 : i32
    %q = tt.addptr %p, %c1 : !tt.ptr<i32>, i32
    tt.return %q : !tt.ptr<i32>
  }

  tt.func @src(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %p1 = tt.call @step(%p) : (!tt.ptr<i32>) -> !tt.ptr<i32>
    %p2 = tt.call @step(%p1) : (!tt.ptr<i32>) -> !tt.ptr<i32>
    tt.store %p2, %v : !tt.ptr<i32>
    %r = tt.load %p2 : !tt.ptr<i32>
    tt.return %r : i32
  }

  tt.func @tgt(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %c2 = arith.constant 2 : i32
    %p2 = tt.addptr %p, %c2 : !tt.ptr<i32>, i32
    tt.store %p2, %v : !tt.ptr<i32>
    tt.return %v : i32
  }
}
