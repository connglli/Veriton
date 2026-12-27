// Sound: 128-bit arith.divsi by 1 returns x without C++ shift UB in bvSDivSafe.
module {
  tt.func public @src(%x: i128) -> i128 {
    %c1 = arith.constant 1 : i128
    %r = arith.divsi %x, %c1 : i128
    tt.return %r : i128
  }
  tt.func public @tgt(%x: i128) -> i128 {
    tt.return %x : i128
  }
}
