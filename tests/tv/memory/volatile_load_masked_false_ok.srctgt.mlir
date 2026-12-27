// Sound: a volatile load whose mask is statically false emits no volatile access.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    %false = arith.constant false
    %u = tt.load %p, %false, %v {isVolatile = true} : !tt.ptr<i32>
    tt.return %u : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %v: i32) -> i32 {
    tt.return %v : i32
  }
}
