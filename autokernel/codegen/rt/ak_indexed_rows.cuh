#pragma once

namespace ak {

// Device view of a packed axis. Group ends are padded to the tile alignment; counts exclude padding.
template <int BM, int BK, bool RaggedK>
struct IndexedRows {
  struct Tile {
    int m, n, group, k0, count, row_end;
    bool valid;
  };

  const int* ends;
  const int* counts;
  int groups, m_tiles, n_tiles, k;

  __device__ int units() const {
    return m_tiles * n_tiles * (RaggedK ? groups : 1);
  }

  __device__ Tile at(int unit) const {
    if constexpr (RaggedK) {
      const int mn = m_tiles * n_tiles;
      const int group = unit / mn, tile = unit % mn;
      const int first = group ? ends[group - 1] : 0;
      return {tile / n_tiles, tile % n_tiles, group, first / BK, (ends[group] - first) / BK, 0, true};
    } else {
      const int m = unit / n_tiles, row = m * BM, n = unit % n_tiles;
      int lo = 0, hi = groups;
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (ends[mid] <= row) lo = mid + 1;
        else hi = mid;
      }
      if (lo == groups) return {m, n, lo, 0, 0, 0, false};
      const int first = lo ? ends[lo - 1] : 0;
      const int end = first + counts[lo];
      return {m, n, lo, 0, (k + BK - 1) / BK, end, row < end};
    }
  }
};

}  // namespace ak
