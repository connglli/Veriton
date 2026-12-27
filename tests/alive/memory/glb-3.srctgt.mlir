// Ported from Alive2: alive-tv/memory/glb-3.src.ll
module {
  tt.func public @src(%x: !tt.ptr<i8>) -> i8 {
    %v = tt.load %x : !tt.ptr<i8>
    %w = tt.load %x : !tt.ptr<i8>
    tt.return %v : i8
  }
  tt.func public @tgt(%x: !tt.ptr<i8>) -> i8 {
    %v = tt.load %x : !tt.ptr<i8>
    %w = tt.load %x : !tt.ptr<i8>
    tt.return %w : i8
  }
}
