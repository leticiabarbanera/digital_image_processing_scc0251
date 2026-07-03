# Latent Aesthetic Space Analysis: Manual Feature Extraction in Milan Fashion Week AW2026

This repository implements a comprehensive high-dimensional image processing pipeline to decode the visual DNA of the Milan Fashion Week Autumn/Winter 2026. By eschewing "black-box" deep learning in favor of **Classical Computer Vision Descriptors**, this project achieves high interpretability in mapping the stylistic boundaries and core aesthetic manifolds between luxury brands (such as Armani, Missoni, Diesel, and others).

## 🧥 Project Strategic Overview

Fashion imagery presents a significant challenge for automated computer vision analysis due to non-standardized image resolutions, inconsistent runway/studio lighting, and high-frequency textural noise. This project engineers an interpretable, multi-stage pipeline to:
1. **Standardize High-Variance Raw Data:** Pre-process 494 pairs of high-resolution fashion silhouettes and administrative segmentation masks.
2. **Multimodal Feature Engineering:** Extract 9,838 primitive visual descriptors spanning Color Dynamics, Structural Textures, Surface Prints, and Boundary Geometries.
3. **Manifold Discovery & Clustering:** Reduce dimensionality via modular decomposition and organize the latent aesthetic space using density-based (DBSCAN) and centroid-based (K-Means) clustering topologies.

## 🛠️ Engineering Pipeline & Technical Implementation

### 1. Advanced Pre-processing & Signal Enhancement
To ensure downstream feature extractors capture true garment signatures rather than environmental artifacts, the input vectors undergo rigorous mathematical standardization:
* **Morphological Refinement:** Executed sequential `Opening` and `Closing` morphological operations using structured elements (kernels) to scrub pixelated edge artifacts and structural noise from the administrative binary masks.
* **Spatial Standardization & Interpolation:** Resized raw assets using a dual-interpolation policy. Downsampling was handled via **Bicubic interpolation** to smooth high-frequency aliasing, while minimal resolution corrections utilized **Lanczos interpolation** to map edge boundaries without losing fine textile macro-coefficients.
* **Illumination Invariance:** Transformed standard RGB arrays into the non-linear **CIELab** color space. **CLAHE (Contrast Limited Adaptive Histogram Equalization)** was applied strictly to the L-channel (clip limit = 2.0, grid size = 8x8) to isolate and normalize lighting variance across disparate runways while preserving true chromaticity attributes ($a^*$ and $b^*$).

### 2. Low-Level Multimodal Feature Engineering
Rather than relying on uninterpretable neural abstractions, the pipeline implements dedicated mathematical descriptors computed directly from vectorized matrix regions:
* **Color Space Topographies:**
  * **Bivariate HSV Histograms:** Generated a joint 144-dimensional feature vector tracking the interaction of Hue and Saturation, ignoring pure brightness noise.
  * **Color Coherence Vectors (CCV):** Classified pixels as coherent or incoherent based on a spatial connectedness threshold (connected components), preserving the spatial distribution of prints.
  * **Directional Statistics:** Applied circular statistics to the Hue angles to extract robust chromatic centroids and circular variances per collection.
* **Textural and Spatial Fingerprinting:**
  * **Gray-Level Co-occurrence Matrix (GLCM):** Computed spatial dependency matrices across multiple pixel distances ($d=1, 2, 4$) and angular orientations ($\theta = 0^\circ, 45^\circ, 90^\circ, 135^\circ$), extracting Haralick descriptors (Contrast, Energy, Homogeneity, and Entropy).
  * **Local Binary Patterns (LBP):** Applied rotation-invariant, uniform LBP operators to identify micro-textures and fabric weave signatures.
  * **Gabor Filter Banks:** Passed luminosity arrays through a multi-scale, multi-orientation Gabor filter block to capture spatial frequency responses indicative of fabric folds and drapes.
* **Geometric Silhouette Analysis:**
  * **Fourier Descriptors:** Extracted the outer coordinate contours from the segmentation masks, converted them into a 1D complex signal ($x(t) + iy(t)$), and applied the Fast Fourier Transform (**FFT**). The resulting coefficients were normalized for scale and rotation, providing a shape descriptor that decouples low-frequency macro-silhouettes from high-frequency embellishments (e.g., ruffles or fringes).

### 3. High-Dimensional Dimensionality Reduction & Scrubbing
The heuristic engineering phase yielded an exhaustive feature matrix of **9,838 dimensions**, requiring a strict compression pipeline to guarantee computational efficiency and eliminate multi-collinearity:
* **Variance Filtering:** Computed the variance of each normalized column, automatically dropping 9,450 static or near-invariant attributes that offered no discriminatory power.
* **Correlation Pruning:** Formulated a massive pairwise Pearson correlation matrix across all remaining active features, pruning elements that demonstrated severe multi-collinearity ($r > 0.93$) to avoid mathematical redundancy.
* **Modular PCA Architecture:** Instead of a global PCA—which scrambles feature semantics—Principal Component Analysis was executed independently *within each specific descriptor family*. This preserved interpretability, capturing the top orthogonal eigenvectors per domain before concatenating them into a final condensed **25-dimensional master latent space** retaining >90% of global aesthetic variance.

## 📊 Unsupervised Learning & Aesthetic Insights

### Discovery of the "Fashion Backbone"
* **Space Density Assessment:** Benchmarked the master 25D vector space using the **Hopkins Statistic**, yielding an empirical score of **0.9774**. This mathematically proved a highly non-random, clustered topological structure within the collection dataset.
* **Density-Based Manifold Partitioning:** Implemented **DBSCAN** to exploit local density variances. The algorithm successfully isolated a massive, continuous "Mainstream Core" while dynamically flagging 74 runway looks as structural outliers (representing extreme avant-garde or conceptual designs).
* **Centroid Stratification:** Applied **K-Means** ($K=3$) with $K$-means++ initialization across the continuous core to partition the market into statistically distinct visual profiles based on the mathematical loading scores of their texture and color distributions.

### Independent Component Analysis (ICA)
To isolate pure, non-Gaussian stylistic forces that are typically mixed within standard PCA components, we implemented FastICA:
* **Factor 1 (Blue-Violet Saturation):** Demonstrates high positive eigenvalues for high-frequency cool-toned prints while mathematically suppressing green-cyan color signals.
* **Factor 2 (Teal Rejection & Lime Search):** Functions as an asymmetrical style marker, defining distinct brand spaces based on a complete absence of cyan-teal tones combined with heavy activation profiles in the lime-green Gabor spectrum.

## 📈 Key Findings
* **Color as the Dominant Discriminator:** Statistical factor loadings indicate that **chromatic palettes and color coherence** act as the most aggressive visual discriminators separating major luxury brands in the AW2026 season, whereas fabric texture and silhouette patterns exhibit more continuous, overlapping transitions across the market.
