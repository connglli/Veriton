// Ported from Alive2: alive-tv/memory/bitcast.ident.ll
module {
  tt.func public @f(%src: !tt.ptr<i64>) -> (f32, f32) {
    %data = tt.load %src : !tt.ptr<i64>
    %lo32 = arith.trunci %data : i64 to i32
    %c32 = arith.constant 32 : i64
    %hi64 = arith.shrui %data, %c32 : i64
    %hi32 = arith.trunci %hi64 : i64 to i32
    %f0 = tt.bitcast %lo32 : i32 -> f32
    %f1 = tt.bitcast %hi32 : i32 -> f32
    tt.return %f0, %f1 : f32, f32
  }
}
