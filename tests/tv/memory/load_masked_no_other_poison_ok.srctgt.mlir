// Sound: masked-off load without `other` yields poison, so replacing with 0 is a valid refinement.
module {
  tt.func public @src(%p: !tt.ptr<i32>) -> i32 {
    %f = arith.constant false
    %v = tt.load %p, %f : !tt.ptr<i32>
    tt.return %v : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>) -> i32 {
    %z = arith.constant 0 : i32
    tt.return %z : i32
  }
}
