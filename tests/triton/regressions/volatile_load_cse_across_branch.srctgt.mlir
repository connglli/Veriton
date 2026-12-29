// Upstream Triton regression: test/Triton/canonicalize.mlir (volatile load semantics)
// CSEing two volatile loads removes an observable volatile read and collapses distinct readings.
// ERROR: Value mismatch
module {
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %v0 = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    %v1 = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    %s = arith.addi %v0, %v1 : i32
    tt.return %s : i32
  }

  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %v0 = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    %s = arith.addi %v0, %v0 : i32
    tt.return %s : i32
  }
}
