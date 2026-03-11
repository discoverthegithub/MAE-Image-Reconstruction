"""
MAE Image Reconstruction - Streamlit App
AI4009 - Generative AI | Assignment 2
National University of Computer and Emerging Sciences
"""

import streamlit as st
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
from pathlib import Path
import tempfile
import os
import gdown

# ─────────────────────────────────────────────────────────────
# Configuration (must match training config)
# ─────────────────────────────────────────────────────────────
class Config:
    IMAGE_SIZE = 224
    PATCH_SIZE = 16
    NUM_PATCHES = (IMAGE_SIZE // PATCH_SIZE) ** 2  # 196
    MASK_RATIO = 0.75
    
    # Encoder (ViT-Base/16)
    ENC_DIM = 768
    ENC_DEPTH = 12
    ENC_HEADS = 12
    ENC_MLP_RATIO = 4
    
    # Decoder (ViT-Small/16)
    DEC_DIM = 384
    DEC_DEPTH = 12
    DEC_HEADS = 6
    DEC_MLP_RATIO = 4

cfg = Config()

# ─────────────────────────────────────────────────────────────
# Model Architecture (same as training)
# ─────────────────────────────────────────────────────────────
class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)
    
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class MLP(nn.Module):
    def __init__(self, dim, mlp_ratio=4, dropout=0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio, dropout)
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

def get_2d_sincos_pos_embed(embed_dim, grid_size):
    import numpy as np
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape(2, -1)
    assert embed_dim % 2 == 0
    emb_h = _get_1d_sincos_pos_embed(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed(embed_dim // 2, grid[1])
    emb = np.concatenate([emb_h, emb_w], axis=1)
    return torch.from_numpy(emb).float()

def _get_1d_sincos_pos_embed(embed_dim, pos):
    import numpy as np
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / (10000 ** omega)
    pos = pos.reshape(-1)
    out = np.outer(pos, omega)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    return emb

class MAEEncoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768,
                 depth=12, num_heads=12, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.embed_dim = embed_dim
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        pos_embed = get_2d_sincos_pos_embed(embed_dim, img_size // patch_size)
        cls_pos = torch.zeros(1, embed_dim)
        pos_embed = torch.cat([cls_pos, pos_embed], dim=0)
        self.register_buffer('pos_embed', pos_embed.unsqueeze(0))
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def random_masking(self, x, mask_ratio=0.75):
        B, N, D = x.shape
        num_keep = int(N * (1 - mask_ratio))
        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)
        ids_keep = ids_shuffle[:, :num_keep]
        x_visible = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, D))
        mask = torch.ones(B, N, device=x.device)
        mask[:, :num_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        return x_visible, mask, ids_restore
    
    def forward(self, x, mask_ratio=0.75):
        x = self.patch_embed(x)
        x = x + self.pos_embed[:, 1:, :]
        x, mask, ids_restore = self.random_masking(x, mask_ratio)
        cls = self.cls_token.expand(x.shape[0], -1, -1)
        cls = cls + self.pos_embed[:, :1, :]
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x, mask, ids_restore

class MAEDecoder(nn.Module):
    def __init__(self, num_patches=196, patch_size=16, encoder_dim=768, decoder_dim=384,
                 decoder_depth=12, decoder_heads=6, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.decoder_dim = decoder_dim
        self.encoder_to_decoder = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_dim))
        grid_size = int(num_patches ** 0.5)
        pos_embed = get_2d_sincos_pos_embed(decoder_dim, grid_size)
        cls_pos = torch.zeros(1, decoder_dim)
        pos_embed = torch.cat([cls_pos, pos_embed], dim=0)
        self.register_buffer('pos_embed', pos_embed.unsqueeze(0))
        self.blocks = nn.ModuleList([
            TransformerBlock(decoder_dim, decoder_heads, mlp_ratio, dropout)
            for _ in range(decoder_depth)
        ])
        self.norm = nn.LayerNorm(decoder_dim)
        pixel_per_patch = patch_size * patch_size * 3
        self.pred_head = nn.Linear(decoder_dim, pixel_per_patch)
        self._init_weights()
    
    def _init_weights(self):
        nn.init.normal_(self.mask_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, encoder_output, ids_restore):
        B = encoder_output.shape[0]
        N = self.num_patches
        x = self.encoder_to_decoder(encoder_output)
        cls_token = x[:, :1, :]
        patch_tokens = x[:, 1:, :]
        num_visible = patch_tokens.shape[1]
        num_masked = N - num_visible
        mask_tokens = self.mask_token.expand(B, num_masked, -1)
        full_tokens = torch.cat([patch_tokens, mask_tokens], dim=1)
        full_tokens = torch.gather(full_tokens, dim=1, 
                                   index=ids_restore.unsqueeze(-1).expand(-1, -1, self.decoder_dim))
        full_tokens = full_tokens + self.pos_embed[:, 1:, :]
        cls_token = cls_token + self.pos_embed[:, :1, :]
        full_tokens = torch.cat([cls_token, full_tokens], dim=1)
        for blk in self.blocks:
            full_tokens = blk(full_tokens)
        full_tokens = self.norm(full_tokens)
        patch_out = full_tokens[:, 1:, :]
        pred = self.pred_head(patch_out)
        return pred

class MaskedAutoencoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.encoder = MAEEncoder(
            img_size=cfg.IMAGE_SIZE, patch_size=cfg.PATCH_SIZE,
            embed_dim=cfg.ENC_DIM, depth=cfg.ENC_DEPTH, num_heads=cfg.ENC_HEADS,
            mlp_ratio=cfg.ENC_MLP_RATIO
        )
        self.decoder = MAEDecoder(
            num_patches=cfg.NUM_PATCHES, patch_size=cfg.PATCH_SIZE,
            encoder_dim=cfg.ENC_DIM, decoder_dim=cfg.DEC_DIM,
            decoder_depth=cfg.DEC_DEPTH, decoder_heads=cfg.DEC_HEADS,
            mlp_ratio=cfg.DEC_MLP_RATIO
        )
    
    def patchify(self, imgs):
        p = self.cfg.PATCH_SIZE
        assert imgs.shape[2] == imgs.shape[3]
        h = w = imgs.shape[2] // p
        x = imgs.reshape(imgs.shape[0], 3, h, p, w, p)
        x = torch.einsum('nchpwq->nhwpqc', x)
        x = x.reshape(imgs.shape[0], h * w, p * p * 3)
        return x
    
    def unpatchify(self, patches):
        p = self.cfg.PATCH_SIZE
        h = w = int(patches.shape[1] ** 0.5)
        x = patches.reshape(patches.shape[0], h, w, p, p, 3)
        x = torch.einsum('nhwpqc->nchpwq', x)
        x = x.reshape(patches.shape[0], 3, h * p, w * p)
        return x
    
    def forward(self, imgs, mask_ratio=0.75):
        enc_out, mask, ids_restore = self.encoder(imgs, mask_ratio)
        pred = self.decoder(enc_out, ids_restore)
        return None, pred, mask  # Loss not needed for inference

# ─────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────
def load_model(model_path, device='cpu'):
    """Load trained MAE model"""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    
    model = MaskedAutoencoder(cfg)
    
    # Handle DataParallel weights
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    return model

def preprocess_image(pil_image, image_size=224):
    """Preprocess PIL image for MAE inference"""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225]),
    ])
    return transform(pil_image).unsqueeze(0)

def denormalize(tensor):
    """Reverse ImageNet normalization"""
    mean = torch.tensor([0.485, 0.456, 0.406], device=tensor.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=tensor.device).view(3, 1, 1)
    return torch.clamp(tensor * std + mean, 0, 1)

def make_masked_image(img, mask, patch_size=16):
    """Grey-out masked patches for visualization"""
    img_out = img.clone()
    n = img.shape[1] // patch_size
    mask_2d = mask.reshape(n, n)
    for i in range(n):
        for j in range(n):
            if mask_2d[i, j] == 1:
                img_out[:, i*patch_size:(i+1)*patch_size, 
                       j*patch_size:(j+1)*patch_size] = 0.5
    return img_out

@torch.no_grad()
def reconstruct_image(model, img_tensor, mask_ratio=0.75, device='cpu'):
    """
    Reconstruct image using MAE.
    Returns: original_np, masked_np, recon_np (all numpy arrays in [0,1])
    """
    model.eval()
    m = model.module if hasattr(model, 'module') else model
    
    with torch.amp.autocast('cuda' if device == 'cuda' else 'cpu'):
        # Encode
        enc_out, mask, ids_restore = m.encoder(img_tensor, mask_ratio)
        # Decode
        pred = m.decoder(enc_out, ids_restore)
        
        # Per-patch un-normalization (CRITICAL for correct reconstruction)
        target_patches = m.patchify(img_tensor)
        patch_mean = target_patches.mean(dim=-1, keepdim=True)
        patch_std = (target_patches.var(dim=-1, keepdim=True) + 1e-6).sqrt()
        pred_unnorm = pred * patch_std + patch_mean
        
        # Blend: visible=original, masked=predicted
        mask_exp = mask.unsqueeze(-1)
        blended = target_patches * (1 - mask_exp) + pred_unnorm * mask_exp
        recon_img = m.unpatchify(blended)
        
        # Denormalize to [0, 1]
        orig = denormalize(img_tensor.squeeze(0).cpu())
        recon = denormalize(recon_img.squeeze(0).cpu())
        masked_vis = make_masked_image(orig.clone(), mask.squeeze(0).cpu(), cfg.PATCH_SIZE)
    
    # Convert to numpy
    to_np = lambda t: np.clip(t.numpy().transpose(1, 2, 0), 0, 1)
    return to_np(orig), to_np(masked_vis), to_np(recon)

def calculate_metrics(orig_np, recon_np):
    """Calculate PSNR and SSIM metrics"""
    from skimage.metrics import peak_signal_noise_ratio as psnr
    from skimage.metrics import structural_similarity as ssim
    
    p_score = psnr(orig_np, recon_np, data_range=1.0)
    s_score = ssim(orig_np, recon_np, data_range=1.0, channel_axis=2, win_size=3)
    return p_score, s_score

# ─────────────────────────────────────────────────────────────
# Streamlit App
# ─────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="MAE Image Reconstruction",
        page_icon="🎨",
        layout="wide"
    )
    
    st.title("🎨 Masked Autoencoder (MAE) - Image Reconstruction")
    st.markdown("""
    **AI4009 - Generative AI | Assignment 2**  
    *National University of Computer and Emerging Sciences*
    
    Upload an image and watch the MAE reconstruct missing patches!
    """)
    
    # Sidebar
    st.sidebar.header("⚙️ Settings")
    
    # Model file selection
    model_options = {
        "mae_final.pth (Recommended)": "mae_final.pth",
        "mae_best.pth": "mae_best.pth",
        "mae_gradio.pth": "mae_gradio.pth"
    }
    selected_model = st.sidebar.selectbox(
        "Select Model File",
        options=list(model_options.keys()),
        index=0
    )
    model_filename = model_options[selected_model]
    
    # Mask ratio slider
    mask_ratio = st.sidebar.slider(
        "Masking Ratio (%)",
        min_value=10,
        max_value=95,
        value=75,
        step=5
    )
    mask_ratio_decimal = mask_ratio / 100.0
    
    # Device selection
    device = st.sidebar.radio(
        "Compute Device",
        options=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"],
        index=0
    )
    
    # Load model (with caching)
    @st.cache_resource
    def get_model(path, dev):
        if not os.path.exists(path) and path == "mae_final.pth":
            file_id = '11m2eHyHiq5jneo3vq5k6Tn-RuJxNX-xW'
            url = f'https://drive.google.com/uc?id={file_id}'
            gdown.download(url, path, quiet=False)
        return load_model(path, device=dev)
    
    with st.spinner(f"Loading model: {model_filename}..."):
        try:
            model = get_model(model_filename, device)
            st.sidebar.success("✅ Model loaded successfully!")
        except Exception as e:
            st.sidebar.error(f"❌ Error loading model: {e}")
            st.stop()
    
    # Main content
    col1, col2 = st.columns(2)
    
    with col1:
        uploaded_file = st.file_uploader(
            "📤 Upload an image",
            type=['jpg', 'jpeg', 'png', 'bmp']
        )
    
    if uploaded_file is not None:
        # Display original image
        original_image = Image.open(uploaded_file).convert('RGB')
        
        with col1:
            st.image(original_image, caption="📷 Original Image", use_container_width=True)
        
        # Process button
        if st.button("🔄 Reconstruct Image", type="primary", use_container_width=True):
            with st.spinner("🎨 Reconstructing..."):
                try:
                    # Preprocess
                    img_tensor = preprocess_image(original_image).to(device)
                    
                    # Reconstruct
                    orig_np, masked_np, recon_np = reconstruct_image(
                        model, img_tensor, mask_ratio=mask_ratio_decimal, device=device
                    )
                    
                    # Calculate metrics
                    psnr_val, ssim_val = calculate_metrics(orig_np, recon_np)
                    
                    # Display results
                    with col2:
                        st.image(masked_np, caption=f"🎭 Masked Input ({mask_ratio}%)", use_container_width=True)
                        st.image(recon_np, caption="✨ MAE Reconstruction", use_container_width=True)
                    
                    # Metrics
                    st.markdown("### 📊 Quality Metrics")
                    col_m1, col_m2 = st.columns(2)
                    with col_m1:
                        st.metric("PSNR", f"{psnr_val:.2f} dB", 
                               help="Peak Signal-to-Noise Ratio (higher is better)")
                    with col_m2:
                        st.metric("SSIM", f"{ssim_val:.4f}",
                               help="Structural Similarity Index (higher is better)")
                    
                    # Model info
                    with st.expander("📋 Model Information"):
                        st.markdown(f"""
                        | Parameter | Value |
                        |-----------|-------|
                        | Encoder | ViT-Base/16 |
                        | Decoder | ViT-Small/16 |
                        | Image Size | {cfg.IMAGE_SIZE}×{cfg.IMAGE_SIZE} |
                        | Patch Size | {cfg.PATCH_SIZE}×{cfg.PATCH_SIZE} |
                        | Num Patches | {cfg.NUM_PATCHES} |
                        | Visible Patches | {int(cfg.NUM_PATCHES * (1-cfg.MASK_RATIO))} |
                        | Masked Patches | {int(cfg.NUM_PATCHES * cfg.MASK_RATIO)} |
                        | Model File | `{model_filename}` |
                        """)
                    
                except Exception as e:
                    st.error(f"❌ Error during reconstruction: {e}")
                    st.exception(e)
    
    else:
        # Placeholder when no image uploaded
        with col2:
            st.info("👆 Upload an image to get started!")
            st.markdown("""
            ### How it works:
            1. Upload any image
            2. Adjust the masking ratio (default: 75%)
            3. Click "Reconstruct Image"
            4. View the masked input and MAE reconstruction
            5. Check PSNR/SSIM quality metrics
            
            The MAE learns to reconstruct images by:
            - Masking random patches (75% by default)
            - Encoding only visible patches
            - Decoding to reconstruct ALL patches
            - Using per-patch normalization for better reconstruction
            """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray;'>
        <small>
        MAE Implementation based on "Masked Autoencoders Are Scalable Vision Learners" (He et al., 2021)<br>
        Trained on TinyImageNet | ViT-Base Encoder + ViT-Small Decoder
        </small>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()