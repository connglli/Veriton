// Unsound: changing the address of a dead volatile load violates volatile trace refinement.
// Non-volatile loads establish that both %p and %q are valid readable addresses so Check 4 triggers.
// ERROR: Volatile memory access mismatch
// EXPECT-EVAL: CONFIRMED_VOLATILE
module {
  tt.func public @src(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) -> i32 {
    %a = tt.load %p : !tt.ptr<i32>
    %b = tt.load %q : !tt.ptr<i32>
    %u = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    %s = arith.addi %a, %b : i32
    tt.return %s : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %q: !tt.ptr<i32>) -> i32 {
    %a = tt.load %p : !tt.ptr<i32>
    %b = tt.load %q : !tt.ptr<i32>
    %u = tt.load %q {isVolatile = true} : !tt.ptr<i32>
    %s = arith.addi %a, %b : i32
    tt.return %s : i32
  }
}
