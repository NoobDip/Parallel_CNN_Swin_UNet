# Parallel CNN-Swin U-Net for Polyp Segmentation

A PyTorch implementation of a parallel convolution and Swin Transformer U-shaped network for binary polyp segmentation in colonoscopy images, trained and evaluated on Kvasir-SEG. The design adapts the parallel CNN and Swin Transformer idea of CSU-Net (Chen et al., 2022), originally proposed for 3D brain tumour MRI, to 2D endoscopic images.

The whole project is a single Colab notebook: `colon_polyp_seg.ipynb`.

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Motivation](#motivation)
3. [Architecture](#architecture)
4. [Differences from the original CSU-Net](#differences-from-the-original-csu-net)
5. [Dataset](#dataset)
6. [Training setup](#training-setup)
7. [Results](#results)
8. [Limitations](#limitations)
9. [How to run](#how-to-run)
10. [Repository layout](#repository-layout)
11. [References](#references)

## Results at a glance

All numbers come from a single training run on the Kvasir-SEG dataset. Dice and IoU are computed per image at a 0.5 threshold on 480 x 480 masks, then averaged.

| Split | Images | Dice | IoU |
|---|---|---|---|
| Validation (best epoch, 53) | 100 | 0.7991 | 0.7169 |
| Test | 100 | 0.7656 | 0.6639 |

The model has 13.7 million parameters and was trained from scratch, with no pretrained weights.

## Motivation

Polyp segmentation is difficult for three reasons: polyps vary widely in size and shape, their borders often blend into the surrounding mucosa, and specular highlights and folds can mislead a model.

Convolutions are good at local texture and edges and train reasonably well on small datasets, but their view of the image grows only gradually with depth. Self-attention can relate distant regions directly, but plain global attention is too costly at segmentation resolution and tends to need more data. Swin Transformers restrict attention to local windows and shift them between layers, which keeps the cost manageable.

CSU-Net runs a convolution branch and a Swin Transformer branch in parallel and fuses them at each encoder level, so that local detail and wider context are both available. This project tests that idea on a 2D polyp dataset.

## Architecture

The network is a four-level U-shape for 480 x 480 RGB input.

| Level | Resolution | Channels | Attention heads |
|---|---|---|---|
| 1 | 240 x 240 | 64 | 2 |
| 2 | 120 x 120 | 128 | 4 |
| 3 | 60 x 60 | 256 | 8 |
| Bottleneck | 30 x 30 | 512 | 16 |

```
                 RGB image 480 x 480
                   |            |
         conv branch            Swin branch
        (strided conv stem)   (strided conv embedding)
                   |            |
   level 1   DConv block --concat--> 1x1 fuse --> Swin stage ----skip----+
                   |            |  (patch merging)                      |
   level 2   DConv block --concat--> 1x1 fuse --> Swin stage ----skip--+ |
                   |            |  (patch merging)                    | |
   level 3   DConv block --concat--> 1x1 fuse --> Swin stage --skip--+ | |
                                |  (patch merging)                  | | |
   bottleneck                Swin stage (30 x 30)                   | | |
                                |                                   | | |
   decoder   patch expand, concat skip, 1x1 reduce, Swin stage -----+-+-+
                                |
        bilinear upsample to 480, concat 16-channel image detail features
                                |
                   3x3 conv, 1x1 conv  ->  mask logits
```

Building blocks:

- **Convolution branch (DConv block):** a 31 x 31 depthwise convolution in parallel with a 3 x 3 depthwise convolution, followed by group normalisation and a pointwise MLP (expansion factor 4) with a residual connection. Between levels, strided 3 x 3 convolutions halve the resolution. The large kernel gives wide context cheaply, and the small kernel keeps fine detail.
- **Swin branch:** each stage is a regular window attention block followed by a shifted window attention block, with a window size of 5 and relative position bias. The window size divides every feature-map size used (240, 120, 60, 30). Stochastic depth of 0.1 is used.
- **Fusion:** at each of the first three levels, the two branches are concatenated along channels and mixed with a 1 x 1 convolution.
- **Patch merging and expanding:** merging halves the resolution and doubles channels in the encoder. Expanding does the reverse in the decoder.
- **Decoder:** expand, concatenate the matching skip features, reduce with a 1 x 1 convolution, then apply a Swin stage.
- **Output head:** features are upsampled to full resolution, joined with 16 channels of shallow features computed directly from the image, and passed through two convolutions to produce one logit per pixel.
- **Loss:** 0.5 x binary cross-entropy with logits + 0.5 x Dice loss.

## Differences from the original CSU-Net

The original paper is Chen et al., "CSU-Net: A CNN-Transformer Parallel Network for Multimodal Brain Tumour Segmentation", Electronics 2022. This project keeps its central idea (parallel CNN and Swin encoders fused at several scales, Swin decoder, skip connections, Dice plus cross-entropy loss) but is not a reproduction. Differences:

| Aspect | Original CSU-Net | This project |
|---|---|---|
| Task and data | 3D multimodal brain tumour MRI (BraTS 2020), three tumour regions | 2D colonoscopy RGB images (Kvasir-SEG), one polyp mask |
| Input | 4 modalities, 128 x 128 x 128 volumes | RGB, 480 x 480 |
| Convolution branch | 3D convolutions with patch-style kernels, 7 x 7 convolution inside DConv | 2D strided downsampling, 31 x 31 and 3 x 3 depthwise convolutions with a residual MLP |
| Fusion of branches | Drawn as a multiplication symbol; the operator is not specified in the text | Concatenation followed by a 1 x 1 convolution |
| Decoder block | Two parallel Swin paths combined with two learnable weights | One path: a regular window block then a shifted window block |
| Encoder widths | 96, 192, 384 | 64, 128, 256, plus a 512-channel bottleneck stage |
| Loss weights | 0.7 Dice, 0.3 cross-entropy | 0.5 and 0.5 |
| Optimiser | Adam, learning rate 0.0001 | AdamW, learning rate 0.0003, 3 warmup epochs, cosine decay |
| Initialisation | Pretrained Swin-T | Random initialisation |
| Training length | 300 epochs, batch size 1 | 60 epochs, batch size 6 with 2-step gradient accumulation |
| Metrics | Dice, sensitivity | Dice, IoU |
| Parameters | 23.35 M | 13.7 M |

Reasons for the main changes: the data is 2D, so all operations were moved to 2D. A strided convolution stem replaces patch embedding to keep more fine detail. The single-path decoder is simpler, and its effect against the dual-path design has not been tested here. Pretrained Swin-T weights were not used because the blocks here use different widths, so training starts from scratch.

Scores from the two papers should not be compared directly, because the tasks, datasets and metrics are different.

## Dataset

[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) contains 1,000 gastrointestinal polyp images with expert-annotated binary masks. The data is **not included in this repository**; download it from the link above and follow the layout in [How to run](#how-to-run).

- **Split:** 800 training, 100 validation, 100 test images, shuffled with a fixed seed (7498).
- **Preprocessing:** images resized to 480 x 480 (bilinear), masks resized with nearest neighbour and thresholded to 0 or 1, images normalised with ImageNet mean and standard deviation.
- **Augmentation (training only):** random horizontal flip, vertical flip and 90 degree rotation applied identically to image and mask, plus random brightness, contrast and colour jitter (factors 0.8 to 1.2) applied to the image only.

Example images and masks from the training set:

![Dataset samples](assets/dataset_samples.png)

## Training setup

| Setting | Value |
|---|---|
| Hardware | Google Colab free tier GPU |
| Framework | PyTorch with automatic mixed precision |
| Optimiser | AdamW, learning rate 3e-4, weight decay 0.05 |
| Schedule | 3 warmup epochs, then cosine decay |
| Batch size | 6, with 2 accumulation steps (effective batch 12) |
| Epochs | 60 |
| Gradient clipping | Global norm 1.0 |
| Stochastic depth | 0.1 |
| Seed | 7498 |
| Epoch time | About 214 seconds in the logged epochs |
| Model selection | Checkpoint with the highest validation Dice |

Before the full run, the notebook trains on 8 images for 60 epochs as a sanity check. Dice on those images reached 0.867 at epoch 50 and finished at 0.849, which confirmed that the model and loss can fit data.

The notebook saves a checkpoint every epoch, so training can resume after a Colab disconnect. This run was resumed from a checkpoint at epoch 27, which is where the curves show a visible step.

## Results

### Training curves

![Training curves](assets/training_curves.png)
Validation Dice rose from about 0.34 in the first epoch to a plateau near 0.80. Training loss kept falling while validation loss flattened around 0.20 after about epoch 47, which suggests the model had largely converged for this setup.

### Quantitative results

| Split | Loss | Dice | IoU |
|---|---|---|---|
| Validation (best epoch) | - | 0.7991 | 0.7169 |
| Test | 0.2452 | 0.7656 | 0.6639 |

The checkpoint was selected on the validation set, so the test figures are the more honest estimate. The test set has only 100 images and one run was made, so small differences should not be over-interpreted.

### Qualitative results

Four test images, showing the input, the expert mask and the model prediction:

![Test predictions](assets/test_predictions.png)

The model finds the polyp in all four cases and follows the outline well for small and medium polyps (rows 2 and 4). It under-segments the large polyp in row 3 and leaves ragged edges and small holes on the large polyp in row 1.

## Limitations

- **Single run:** one seed and one split, so no confidence intervals.
- **No baseline:** a plain U-Net or other standard model was not trained under identical conditions, so this work does not show that the hybrid design is better. Ablations (convolution branch only, Swin branch only) were also not run.
- **From scratch:** no pretrained encoder was used. Polyp segmentation methods with pretrained backbones commonly report higher scores on Kvasir-SEG.
- **One dataset:** no evaluation on other polyp datasets such as CVC-ClinicDB, so generalisation is unknown.
- **Evaluation resolution:** scores are computed at 480 x 480, not at the original image sizes.
- **Training interruption:** the run was resumed once, and the effect of the resume on the curves was not investigated.

Possible next steps: train a U-Net baseline with the same split and augmentation, run the branch ablations, implement the dual-path decoder of the original paper, repeat with several seeds, and test on CVC-ClinicDB.

## How to run

The notebook is written for Google Colab and a GPU runtime.

1. Download Kvasir-SEG and place it in Google Drive with this layout:

   ```
   MyDrive/Colab Notebooks/Colon_Cancer/Kvasir-SEG/
       images/   (jpg files)
       masks/    (files with the same names as the images)
   ```

2. Open `colon_polyp_seg.ipynb` in Colab and choose Runtime, then Change runtime type, then a GPU.
3. If your Drive paths differ, edit `data_dir` and `out_dir` in the configuration cell.
4. Run the cells in order. The notebook copies the data to local disk, builds the model, runs the 8-image sanity check, trains, evaluates on the test set and plots predictions.
5. If you run out of GPU memory, lower `batch_size` in the configuration cell.

To run locally instead, install the dependencies with `pip install -r requirements.txt`, set `data_dir` and `out_dir` to local folders, and use a CUDA GPU.

Checkpoints (`best.pt`, `last.pt`) are written to `out_dir` and are not part of this repository.

## Repository layout

```
.
|-- README.md
|-- requirements.txt
|-- colon_polyp_seg.ipynb
`-- assets/
    |-- dataset_samples.png
    |-- training_curves.png
    `-- test_predictions.png
```

The `assets/` folder holds only the images shown in this README. The dataset and model checkpoints are not stored in the repository.

## References

1. Y. Chen, M. Yin, Y. Li, Q. Cai. CSU-Net: A CNN-Transformer Parallel Network for Multimodal Brain Tumour Segmentation. Electronics 11(14), 2226, 2022. https://doi.org/10.3390/electronics11142226
2. D. Jha, P. H. Smedsrud, M. A. Riegler, P. Halvorsen, T. de Lange, D. Johansen, H. D. Johansen. Kvasir-SEG: A Segmented Polyp Dataset. MultiMedia Modeling (MMM), 2020.
3. Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, B. Guo. Swin Transformer: Hierarchical Vision Transformer using Shifted Windows. ICCV, 2021.
4. H. Cao, Y. Wang, J. Chen, D. Jiang, X. Zhang, Q. Tian, M. Wang. Swin-Unet: Unet-like Pure Transformer for Medical Image Segmentation. arXiv:2105.05537, 2021.
