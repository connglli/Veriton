// Sound: preserving an identical volatile load at the same address verifies cleanly.
module {
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %r = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    %c0 = arith.constant 0 : i32
    %s = arith.addi %r, %c0 : i32
    tt.return %s : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %r = tt.load %p {isVolatile = true} : !tt.ptr<i32>
    tt.return %r : i32
  }
}
