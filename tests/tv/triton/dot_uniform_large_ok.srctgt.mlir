// Sound: 16x16x16 tt.dot of uniform i8 matrices memoizes all 256 identical outputs to 1 dot product.
module {
  tt.func public @src(%a: i8, %b: i8) -> tensor<16x16xi32> {
    %sa = tt.splat %a : i8 -> tensor<16x16xi8>
    %sb = tt.splat %b : i8 -> tensor<16x16xi8>
    %z = arith.constant dense<0> : tensor<16x16xi32>
    %d = tt.dot %sa, %sb, %z, inputPrecision = ieee : tensor<16x16xi8> * tensor<16x16xi8> -> tensor<16x16xi32>
    tt.return %d : tensor<16x16xi32>
  }
  tt.func public @tgt(%a: i8, %b: i8) -> tensor<16x16xi32> {
    %ea = arith.extsi %a : i8 to i32
    %eb = arith.extsi %b : i8 to i32
    %p = arith.muli %ea, %eb : i32
    %c16 = arith.constant 16 : i32
    %s = arith.muli %p, %c16 : i32
    %out = tt.splat %s : i32 -> tensor<16x16xi32>
    tt.return %out : tensor<16x16xi32>
  }
}
