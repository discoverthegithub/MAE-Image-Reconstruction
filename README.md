# 🎨 Masked Autoencoder (MAE) - Image Reconstruction

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)

Interactive PyTorch and Streamlit implementation of a Masked Autoencoder (MAE) for image reconstruction based on the architecture from the paper *Masked Autoencoders Are Scalable Vision Learners* (He et al., 2021). 

This project was built for **AI4009 - Generative AI | Assignment 2** at the National University of Computer and Emerging Sciences (FAST NUCES).

## 🌟 Features
- **Real-time Image Reconstruction:** Upload any image and watch the MAE reconstruct missing patches on the fly.
- **Adjustable Masking Ratio:** Interactively change the percentage of masked image patches (10% to 95%).
- **Vision Transformer (ViT) Architecture:** 
  - **Encoder:** ViT-Base/16 (Processes only visible patches).
  - **Decoder:** ViT-Small/16 (Reconstructs all patches).
- **Quality Metrics:** Automatically calculates PSNR (Peak Signal-to-Noise Ratio) and SSIM (Structural Similarity Index) for the resulting reconstructions.

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/discoverthegithub/MAE-Image-Reconstruction.git
   cd MAE-Image-Reconstruction
   ```

2. **Create a virtual environment (Optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Add Trained Model:**
   *Note: Due to file size limitations, the `.pth` model weights are not included in the repository by default.*
   Place your trained model weights (e.g., `mae_final.pth`) in the root directory.

5. **Run the Streamlit App:**
   ```bash
   streamlit run app.py
   ```

## 🧠 How It Works
1. The original image is split into 16x16 patches.
2. A random subset of patches is **masked** (e.g., 75% of them are hidden).
3. The **Encoder** takes only the *visible* unmasked patches and maps them to a latent representation.
4. The **Decoder** receives the encoded visible patches along with empty mask tokens and attempts to reconstruct the full original image.

## 📈 Model Information
| Parameter | Value |
|-----------|-------|
| Encoder | ViT-Base/16 |
| Decoder | ViT-Small/16 |
| Image Size | 224×224 |
| Patch Size | 16×16 |
| Total Patches | 196 |
| Default Masked Patches | 147 (75%) |

## 👥 Contributors
- 22F-3333
- 22F-3419

## 📄 License
This interactive project is open-sourced under the MIT License.
