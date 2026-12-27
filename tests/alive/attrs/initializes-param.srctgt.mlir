// Ported from Alive2: alive-tv/attrs/initializes-param.srctgt.ll
module {
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %z = arith.constant 0 : i32
    tt.store %p, %z : !tt.ptr<i32>
    %v = tt.load %p : !tt.ptr<i32>
    tt.return %v : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %z = arith.constant 0 : i32
    tt.store %p, %z : !tt.ptr<i32>
    tt.return %z : i32
  }
}
