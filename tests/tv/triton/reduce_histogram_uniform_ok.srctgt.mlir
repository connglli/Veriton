// Sound: uniform 16x16 reduce and 64-lane histogram exercise slice and multiplicity CSE cleanly.
module {
  tt.func public @src(%x: i32) -> tensor<16xi32> {
    %s16 = tt.splat %x : i32 -> tensor<16x16xi32>
    %red = "tt.reduce"(%s16) <{axis = 1 : i32}> ({
    ^bb0(%a: i32, %b: i32):
      %sum = arith.addi %a, %b : i32
      tt.reduce.return %sum : i32
    }) : (tensor<16x16xi32>) -> tensor<16xi32>
    %c3 = arith.constant 3 : i32
    %bin = arith.andi %x, %c3 : i32
    %s64 = tt.splat %bin : i32 -> tensor<64xi32>
    %h = tt.histogram %s64 : tensor<64xi32> -> tensor<16xi32>
    %res = arith.addi %red, %h : tensor<16xi32>
    tt.return %res : tensor<16xi32>
  }
  tt.func public @tgt(%x: i32) -> tensor<16xi32> {
    %c16 = arith.constant 16 : i32
    %mul = arith.muli %x, %c16 : i32
    %red = tt.splat %mul : i32 -> tensor<16xi32>
    %c3 = arith.constant 3 : i32
    %bin = arith.andi %x, %c3 : i32
    %rng = tt.make_range {start = 0 : i32, end = 16 : i32} : tensor<16xi32>
    %sbin = tt.splat %bin : i32 -> tensor<16xi32>
    %eq = arith.cmpi eq, %rng, %sbin : tensor<16xi32>
    %c64 = arith.constant dense<64> : tensor<16xi32>
    %c0 = arith.constant dense<0> : tensor<16xi32>
    %h = arith.select %eq, %c64, %c0 : tensor<16xi1>, tensor<16xi32>
    %res = arith.addi %red, %h : tensor<16xi32>
    tt.return %res : tensor<16xi32>
  }
}
