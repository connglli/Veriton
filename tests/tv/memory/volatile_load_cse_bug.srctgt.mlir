// Unsound: CSE'ing two consecutive volatile loads from the same address violates volatile semantics.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %a = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    %b = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    %d = arith.subi %a, %b : i32
    tt.return %d : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %a = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    %c0 = arith.constant 0 : i32
    tt.return %c0 : i32
  }
}
