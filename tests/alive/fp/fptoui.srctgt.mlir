// Ported from Alive2: alive-tv/fp/fptoui.srctgt.ll
// TEST-ARGS: --allow-poison-input
module {
  tt.func public @src(%f: f32) -> i32 {
    %r = arith.fptoui %f : f32 to i32
    tt.return %r : i32
  }
  tt.func public @tgt(%f: f32) -> i32 {
    %c2g = arith.constant 2147483648.0 : f32
    %cmin = arith.constant -2147483648 : i32
    %reduced = arith.subf %f, %c2g : f32
    %reduced_int = arith.fptosi %reduced : f32 to i32
    %big = arith.ori %reduced_int, %cmin : i32
    %small = arith.fptosi %f : f32 to i32
    %is_big = arith.cmpf oge, %f, %c2g : f32
    %r = arith.select %is_big, %big, %small : i32
    tt.return %r : i32
  }
}
