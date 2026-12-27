// Ported from Alive2: alive-tv/memory/glb-fail-2.src.ll
// ERROR: Value mismatch
// Non-constant global memory cannot be folded to an assumed constant.
module {
  tt.func public @src(%x: !tt.ptr<i32>) -> i32 {
    %v = tt.load %x : !tt.ptr<i32>
    tt.return %v : i32
  }
  tt.func public @tgt(%x: !tt.ptr<i32>) -> i32 {
    %c3 = arith.constant 3 : i32
    tt.return %c3 : i32
  }
}
