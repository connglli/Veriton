// Sound: tt.reduce sum over [0, 1, 2, 3] equals 6.
module {
  tt.func public @src() -> i32 {
    %r = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %s = "tt.reduce"(%r) <{axis = 0 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %x = arith.addi %a, %b : i32
      tt.reduce.return %x : i32
    }) : (tensor<4xi32>) -> i32
    tt.return %s : i32
  }
  tt.func public @tgt() -> i32 {
    %c6 = arith.constant 6 : i32
    tt.return %c6 : i32
  }
}
