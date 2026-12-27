// Unsound: strengthening tt.divisibility from 8 to 16 introduces UB on odd multiples of 8.
// ERROR: Source is more defined than target
module {
  tt.func public @src(%x: i64 {tt.divisibility = 8 : i32}) -> i64 {
    tt.return %x : i64
  }
  tt.func public @tgt(%x: i64 {tt.divisibility = 16 : i32}) -> i64 {
    tt.return %x : i64
  }
}
