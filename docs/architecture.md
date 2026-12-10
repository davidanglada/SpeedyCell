# Final architecture and coordinates

Input: RGB floats in[0,1], normalized internally by ImageNet mean/std. Native sizes:640 BCData,256 PanNuke,224 Patherea. All are multiples of32. No resize is performed. ResNeXt strides2,4,8,16,32 have64,256,512,1024,2048 channels. ConvNeXt-B has stage depths3,3,27,3 and widths128,256,512,1024 at strides4,8,16,32. Four1×1 adapters map to256,512,1024,2048. A separate128→64 adapter plus bilinear upsampling creates the shallow stride2 skip; it is not an independent backbone depth.

Five decoder blocks use nearest-neighbour2× upsampling, skip concatenation, and two3×3 convolution/BatchNorm/ReLU operations. Decoder widths:256,128,64,32,16. The last block has no encoder skip.

Detection: concatenate intermediate64@stride4 with average-pooled final16@stride4;1×1 convolution→32 and ReLU; separate3×3/ReLU towers, then1×1 projections to one correspondence logit and five Gaussian parameters. Offsets are1.5*tanh(raw). Cholesky diagonal is softplus(raw)+0.001; lower off-diagonal is unconstrained. Grid covariance=L Lᵀ. This is a direct Gaussian, not NIW.

Classification: pixel-centred bilinear interpolation at the floating predicted centre, border clamping, final16 features duplicated to32, then Linear32→64,ReLU,Linear64→C. Duplication is intentionally preserved for checkpoint parity.

For zero-based candidate grid index(j,i), anchor=(j+0.5,i+0.5):

`centre_pixel = clip(4*(anchor + offset) - 0.5, 0, size-1)`

`Sigma_pixel2 = 16 * L L^T`

Coordinates are x,y. Local classifier samples before any integer evaluation conversion. Patherea evaluation integer-truncates predicted coordinates for matching; GT coordinates are used as supplied; exported annotation coordinates remain floating. Residuals are explicitly calculated from exported floating centres. There is no global translation correction.

NMS: stable descending correspondence order; suppress a later candidate if Euclidean distance is strictly less than8 pixels; equality survives. Class independent. Ties retain original candidate order. Threshold uses>=. Tiling uses native-size patches,32px overlap, reflection padding only outside input, removal of detections in padding, translation to original coordinates, then the same global NMS. Translation does not alter covariance. For external resize, covariance must transform as AΣAᵀ; `uncertainty.transform` provides this operation. Tiling is a deployment utility, not a claim of equivalence to a full-image forward pass at patch boundaries.

Checkpoint layouts `named` and `sequential` retain historical state-dict names for the same final computations. There are no dual detection heads, semantic decoders, or ablation switches.
