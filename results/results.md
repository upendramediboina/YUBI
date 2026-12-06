# Benchmark Results

## Environment Parameters

- Steps per run: 800
- Tick size: 0.01
- Initial price: 100.0
- Seeds (10): [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
- Informed lookahead: 4 ticks
- Latency assumption: 0-tick quote update at the start of each discrete step; informed traders observe the latent fundamental 4 ticks ahead.
- Sharpe ratio: unannualized per-step PnL return Sharpe (`mean(dPnL) / std(dPnL)`).
- Fill rate: `filled_qty / submitted_qty`.
- SpreadCap: quantity-weighted average `side_sign * (mid_at_fill - fill_price)`.
- AdvCost: quantity-weighted average `max(0, -markout)` at a 4-tick horizon.

## Scenario Averages

| Scenario       | Strategy |   PnL   | Sharpe  | MaxDD  | FillRate | SpreadCap | AdvCost | Mean|Inv| | Max|Inv| |
|----------------|----------|---------|---------|--------|----------|-----------|---------|-----------|----------|
| calm           | Agent    |   29.40 |  0.6351 |   0.55 |    0.223 |    0.0246 |  0.0006 |      4.24 |       16 |
| calm           | FixedMM  |   32.16 |  0.2939 |   4.01 |    0.182 |    0.0302 |  0.0002 |     20.61 |       40 |
| calm           | SkewMM   |   27.97 |  0.6133 |   0.48 |    0.159 |    0.0293 |  0.0004 |      2.52 |       11 |
| high_vol       | Agent    |  -18.46 | -0.0674 |  27.74 |    0.229 |    0.0267 |  0.0199 |      5.89 |       22 |
| high_vol       | FixedMM  |  -72.57 | -0.1296 |  82.36 |    0.215 |    0.0309 |  0.0175 |     24.17 |       40 |
| high_vol       | SkewMM   |  -45.94 | -0.1119 |  53.10 |    0.202 |    0.0274 |  0.0215 |      6.92 |       39 |
| heavy_informed | Agent    |    7.35 |  0.0816 |   7.60 |    0.260 |    0.0249 |  0.0067 |      5.64 |       20 |
| heavy_informed | FixedMM  |  -26.92 | -0.0775 |  42.63 |    0.229 |    0.0303 |  0.0055 |     22.17 |       40 |
| heavy_informed | SkewMM   |    6.29 |  0.0830 |   9.52 |    0.194 |    0.0285 |  0.0071 |      4.35 |       26 |
| flash_jump     | Agent    |  -57.48 | -0.0574 |  78.64 |    0.262 |    0.1062 |  0.2253 |      3.55 |       23 |
| flash_jump     | FixedMM  | -145.29 | -0.1493 | 155.10 |    0.278 |    0.0314 |  0.0328 |     24.52 |       40 |
| flash_jump     | SkewMM   | -117.66 | -0.1545 | 125.14 |    0.252 |    0.0273 |  0.0379 |      8.36 |       40 |
| one_sided      | Agent    |   -8.67 | -0.0305 |  15.78 |    0.153 |    0.0301 |  0.0138 |      6.62 |       20 |
| one_sided      | FixedMM  |  -86.24 | -0.2991 |  88.67 |    0.131 |    0.0315 |  0.0025 |     34.36 |       40 |
| one_sided      | SkewMM   |    0.88 |  0.0295 |   7.43 |    0.114 |    0.0285 |  0.0041 |      4.78 |       19 |
