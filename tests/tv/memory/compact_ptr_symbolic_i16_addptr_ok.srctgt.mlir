// Sound: non-escaping pointer with symbolic i16 addptr verifies under compact pointer width.
module {
  tt.func public @src(%p: !tt.ptr<i32>, %off: i16, %v: i32) -> i32 {
    %c1 = arith.constant 1 : i16
    %q0 = tt.addptr %p, %off : !tt.ptr<i32>, i16
    %q1 = tt.addptr %q0, %c1 : !tt.ptr<i32>, i16
    tt.store %q1, %v : !tt.ptr<i32>
    %r = tt.load %q1 : !tt.ptr<i32>
    tt.return %r : i32
  }
  tt.func public @tgt(%p: !tt.ptr<i32>, %off: i16, %v: i32) -> i32 {
    %c1 = arith.constant 1 : i16
    %p1 = tt.addptr %p, %c1 : !tt.ptr<i32>, i16
    %q1 = tt.addptr %p1, %off : !tt.ptr<i32>, i16
    tt.store %q1, %v : !tt.ptr<i32>
    tt.return %v : i32
  }
}
