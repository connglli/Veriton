// Sound: integer addition is commutative.
module {
  tt.func public @src(%a: i32, %b: i32) -> i32 {
    %r = arith.addi %a, %b : i32
    tt.return %r : i32
  }
  tt.func public @tgt(%a: i32, %b: i32) -> i32 {
    %r = arith.addi %b, %a : i32
    tt.return %r : i32
  }
}
