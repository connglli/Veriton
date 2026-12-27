// Unsound: 32-lane tensor where lanes 0..30 match and ONLY lane 31 differs.
// Exercises single-lane probe UNSAT fallback to the full disjunction.
// ERROR: Value mismatch
// EXPECT-EVAL: CONFIRMED_VAL
module {
  tt.func public @src(%x: tensor<32xi32>) -> tensor<32xi32> {
    tt.return %x : tensor<32xi32>
  }
  tt.func public @tgt(%x: tensor<32xi32>) -> tensor<32xi32> {
    %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %c31 = arith.constant dense<31> : tensor<32xi32>
    %isLast = arith.cmpi eq, %r, %c31 : tensor<32xi32>
    %c1 = arith.constant dense<1> : tensor<32xi32>
    %x1 = arith.addi %x, %c1 : tensor<32xi32>
    %out = arith.select %isLast, %x1, %x : tensor<32xi1>, tensor<32xi32>
    tt.return %out : tensor<32xi32>
  }
}
