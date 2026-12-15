# DUDASR

DUDASR is a two-stage method for real-world single-image super-resolution from unpaired training data. It learns the degradation distribution from separate collections of clean high-resolution (HR) and real low-resolution (LR) images, then uses synthetic LR–HR pairs to train a restoration model.

## Stage 1 · Degradation learning

The **Domain-Adaptive Downsampling Network (DADN)** predicts a low-resolution (LR) mean and estimates degradation uncertainty. **Degradation Uncertainty-guided Contrastive Learning (DUCL)** uses pixel- and feature-domain uncertainty to weight negative similarities when learning degradation representations. **Domain adaptation** combines maximum mean discrepancy (MMD) and adversarial training to align generated LR images with the real LR distribution. The predicted mean and pixel-domain uncertainty are then used to sample multiple LR candidates for each source HR image.

The first-stage training and export code is available in [DADN](DADN/). [USR-DU reference](https://github.com/QianNing0/USR-DU)

## Stage 2 · Super-resolution

Each synthetic LR image is paired with its source HR image to train SwinIR for ×4 super-resolution. The paper adds a Sobel-gradient loss to encourage edge preservation. [KAIR/SwinIR reference](https://github.com/cszn/KAIR/blob/master/docs/README_SwinIR.md)

## Citation

Shengli He and Qingbei Guo. “UAgentSR: An Uncertainty-Guided Agentic-Inspired Workflow for Trustworthy Real-World Image Super-Resolution.” *Signal, Image and Video Processing*.
