# Timing and rasterization

ADC dwell-time selection with ADC and gradient raster constraints, and
time quantisation to a specified raster. Times are in s.
Receiver bandwidth is `1 / dwell` in Hz; bandwidth per pixel is
`1 / (num_samples * dwell)`. {doc}`../explanations/pulseq-file`
describes the four rasters and the coupling between the ADC and gradient
rasters.

```{eval-rst}
.. currentmodule:: pypulseqpp
```

## ADC timing

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.calc_adc_segments` | Samples, dwell, system limits, `shorten` or `lengthen` | Number of segments; samples per segment | Equal-sample ADC segmentation. |
| {obj}`~pypulseqpp.calc_adc_timing` | Samples, target dwell or receiver bandwidth, gradient and ADC rasters | Dwell (s); acquisition duration (s) | Search for a common-raster duration given a target dwell or bandwidth. If the bounded search fails, the duration may be off the gradient raster. |

## Raster quantization

| Object | Input | Returns | Purpose |
| --- | --- | --- | --- |
| {obj}`~pypulseqpp.round_to_raster` | Time (s), raster (s) | Nearest raster multiple (s), ties to even | Round to nearest. |
| {obj}`~pypulseqpp.ceil_to_raster` | Time (s), raster (s) | Next raster multiple (s), 1e-10 relative tolerance | Round up. |
