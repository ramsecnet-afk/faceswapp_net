"""
Modelo faceswap PyTorch:
- Opción A (rápida, recomendada <2 USD): InsightFace InSwapper (ONNX) envolto en torch pipeline + enhancement GFPGAN/CodeFormer
- Opción B (entrenable): Autoencoder con separación identidad/atributo (SimSwap-like). Implementación minimal para fine-tune local y RunPod.

Este archivo provee clases para ambos.

Estructura:
- FaceSwapModel (abstract)
- InsightFaceSwap (usa onnxruntime)
- SimSwapAE (torch.nn.Module entrenable)
- IDLoss, Recon loss, etc.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from pathlib import Path

# --------------- SimSwap-like Architecture ---------------

class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3,1,1)
        self.norm1 = nn.InstanceNorm2d(dim, affine=True)
        self.conv2 = nn.Conv2d(dim, dim, 3,1,1)
        self.norm2 = nn.InstanceNorm2d(dim, affine=True)
    def forward(self,x):
        resid = x
        x = self.conv1(x); x = self.norm1(x); x = F.relu(x)
        x = self.conv2(x); x = self.norm2(x)
        return resid + x

class Encoder(nn.Module):
    def __init__(self, img_size=128):
        super().__init__()
        self.init = nn.Sequential(
            nn.Conv2d(3,64,7,1,3), nn.InstanceNorm2d(64, affine=True), nn.ReLU()
        )
        self.down1 = nn.Sequential(nn.Conv2d(64,128,4,2,1), nn.InstanceNorm2d(128, affine=True), nn.ReLU())
        self.down2 = nn.Sequential(nn.Conv2d(128,256,4,2,1), nn.InstanceNorm2d(256, affine=True), nn.ReLU())
        self.res = nn.Sequential(*[ResBlock(256) for _ in range(4)])
    def forward(self,x):
        x = self.init(x)
        x = self.down1(x)
        x = self.down2(x)
        x = self.res(x)
        return x # Bx256x32x32 para 128

class IDInjection(nn.Module):
    """AdaIN-like identity injection"""
    def __init__(self, attr_dim=256, id_dim=512):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(id_dim, attr_dim*2),
        )
    def forward(self, attr, id_vec):
        # attr: BxCxHxW, id_vec: BxID
        gamma_beta = self.fc(id_vec) # Bx(2*C)
        gamma, beta = gamma_beta.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        # normalize attr
        mean = attr.mean(dim=[2,3], keepdim=True)
        std = attr.std(dim=[2,3], keepdim=True)+1e-6
        norm = (attr - mean)/std
        return norm * (1+gamma) + beta

class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.res = nn.Sequential(*[ResBlock(256) for _ in range(3)])
        self.up1 = nn.Sequential(nn.ConvTranspose2d(256,128,4,2,1), nn.InstanceNorm2d(128, affine=True), nn.ReLU())
        self.up2 = nn.Sequential(nn.ConvTranspose2d(128,64,4,2,1), nn.InstanceNorm2d(64, affine=True), nn.ReLU())
        self.final = nn.Conv2d(64,3,7,1,3)
    def forward(self,x):
        x = self.res(x)
        x = self.up1(x)
        x = self.up2(x)
        x = self.final(x)
        return torch.tanh(x)

class SimSwapAE(nn.Module):
    """Modelo entrenable: attr = encoder, id = ArcFace embed (frozen)."""
    def __init__(self, id_dim=512):
        super().__init__()
        self.encoder = Encoder()
        self.id_inject = IDInjection(attr_dim=256, id_dim=id_dim)
        self.decoder = Decoder()
    def forward(self, target_img, source_id):
        # target_img: Bx3x128x128 normalizado [-1,1]
        # source_id: Bx512
        feat = self.encoder(target_img) # Bx256x32x32
        injected = self.id_inject(feat, source_id)
        out = self.decoder(injected)
        return out

# Losses
def id_loss_fn(id_embed_source, id_embed_swapped, cos_sim):
    # maximizar similitud coseno
    return 1 - cos_sim(id_embed_source, id_embed_swapped).mean()

# --------------- InsightFace Wrapper (inference rápida) ---------------

class InsightFaceSwap:
    """
    Usa inswapper_128.onnx con onnxruntime para swapping rápido.
    Costo bajísimo, ideal para RunPod <2 USD.
    """
    def __init__(self, model_path="inswapper_128.onnx", det_model='buffalo_l', device='cuda'):
        import insightface
        from insightface.app import FaceAnalysis
        import onnxruntime as ort
        self.device = device
        self.app = FaceAnalysis(name=det_model, providers=['CUDAExecutionProvider' if device=='cuda' else 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=0 if device=='cuda' else -1, det_size=(640,640))
        # inswapper
        model_path = Path(model_path)
        if not model_path.exists():
            print(f"[InsightFaceSwap] modelo no existe en {model_path}, descargando...")
            # descarga simple
            import requests
            url = "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"
            r = requests.get(url, stream=True)
            with open(model_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        self.swapper = insightface.model_zoo.get_model(str(model_path), providers=[f"{'CUDA' if device=='cuda' else 'CPU'}ExecutionProvider"])
        # enhancement opcional
        try:
            from gfpgan import GFPGANer
            self.gfpgan = GFPGANer(model_path='https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth',
                                   upscale=1, arch='clean', channel_multiplier=2, bg_upsampler=None)
        except:
            self.gfpgan = None

    def get_faces(self, frame):
        return self.app.get(frame)

    def swap(self, frame, source_face, target_face, enhance=True):
        # frame: BGR
        # source_face, target_face: insightface Face objects
        swapped = self.swapper.get(frame, target_face, source_face, paste=True)
        if enhance and self.gfpgan is not None:
            try:
                # recortar cara swapped para mejorar
                _, _, restored = self.gfpgan.enhance(swapped, has_aligned=False, only_center_face=False, paste_back=True)
                swapped = restored if restored is not None else swapped
            except Exception as e:
                print(f"GFPGAN fail: {e}")
        return swapped

    @staticmethod
    def blend_seamless(target_frame, swapped_frame, face_bbox, feather=12):
        # alpha blending con feather y máscara de face parsing futura
        x1,y1,x2,y2 = [int(v) for v in face_bbox]
        mask = np.zeros(target_frame.shape[:2], dtype=np.uint8)
        cv2.rectangle(mask, (x1,y1), (x2,y2), 255, -1)
        mask = cv2.GaussianBlur(mask, (0,0), feather)
        mask = mask.astype(float)/255.0
        mask = np.expand_dims(mask, axis=2)
        blended = swapped_frame.astype(float)*mask + target_frame.astype(float)*(1-mask)
        return blended.astype(np.uint8)

# Factory
def get_model(cfg):
    t = cfg.get('type','insightface_inswapper')
    if t in ['insightface_inswapper','simswap_pytorch'] and cfg.get('use_pretrained', True):
        return InsightFaceSwap(model_path=cfg.get('model_path','./weights/inswapper_128.onnx'))
    else:
        return SimSwapAE()
