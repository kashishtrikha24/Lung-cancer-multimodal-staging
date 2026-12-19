"""
Whole-slide images (.svs/.tif/.ndpi/...) -> one feature file per slide for prepare_real_data.py --wsi_features.

For each slide: find tissue on a thumbnail (saturation + Otsu), cut non-overlapping 224x224 patches at
~20x (0.5 um/pixel), encode them with a frozen network and save the [n_patches, d] array as <slide>.npy.
The slide embedding used by MATR is the mean of the patch features.

Encoders
  resnet50_trunc (default)  ImageNet ResNet-50 cut after layer3 -> 1024-d (the CLAM baseline; torchvision weights)
  timm:<name>               any timm model, e.g. timm:hf-hub:MahmoodLab/UNI (needs Hugging Face access approval)
  none                      random weights; only for testing that the pipeline runs

Usage
  python3 extract_wsi_features.py --slides /data/TCGA-LUAD/slides --out data/wsi_features --max_patches 2000
Slides can be .svs/.tif/... files or DICOM whole-slide images (.dcm, one folder per slide); DICOM needs OpenSlide >= 4.
Needs: pip install openslide-python openslide-bin torchvision   (and timm for timm: encoders). A GPU helps a lot.
"""
import argparse, os
import numpy as np
import torch

EXT = (".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".vms", ".bif")


def list_slides(root):
    """[(path_to_open, output_name)]. Ordinary slide files are used as they are. DICOM whole-slide images
    (e.g. TCGA slides from the NCI Imaging Data Commons: one folder per slide with one or more .dcm files)
    are grouped by folder; label/overview/thumbnail images are skipped and the largest image is opened
    (OpenSlide >= 4 reads the whole DICOM series from it)."""
    import pydicom
    out, dicom_dirs = [], {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if f.lower().endswith(EXT):
                out.append((p, os.path.basename(p).rsplit(".", 1)[0]))
            elif f.lower().endswith(".dcm"):
                dicom_dirs.setdefault(d, []).append(p)
    for d, files in sorted(dicom_dirs.items()):
        best = None
        for p in files:
            try:
                h = pydicom.dcmread(p, stop_before_pixels=True)
            except Exception:
                continue
            itype = " ".join(map(str, getattr(h, "ImageType", []))).upper()
            if str(getattr(h, "Modality", "SM")) != "SM" or any(t in itype for t in ("LABEL", "OVERVIEW", "THUMBNAIL")):
                continue
            size = int(getattr(h, "TotalPixelMatrixColumns", 0) or 0) * int(getattr(h, "TotalPixelMatrixRows", 0) or 0)
            if best is None or size > best[0]:
                best = (size, p, h)
        if best is None:
            continue
        _, p, h = best
        cid = str(getattr(h, "ContainerIdentifier", "") or "").strip()
        rel = os.path.relpath(d, root).split(os.sep)
        barcode = cid if cid.upper().startswith("TCGA-") else next((r for r in rel if r.upper().startswith("TCGA-")), str(getattr(h, "PatientID", rel[0])))
        out.append((p, f"{barcode}.{str(getattr(h, 'SeriesInstanceUID', rel[-1]))[-12:]}"))
    return sorted(out, key=lambda x: x[1])


class DicomTiles:
    """Fallback reader for DICOM whole-slide images that OpenSlide cannot decode (e.g. JPEG 2000 with
    YBR_FULL_422 colour, as in many IDC TCGA slides). Reads the encapsulated tiles with pydicom and
    decodes each one with Pillow. Each tile becomes one patch (resized to the encoder input size)."""

    def __init__(self, path):
        import pydicom
        from pydicom.encaps import generate_frames
        self.ds = ds = pydicom.dcmread(path)
        self.n = int(ds.NumberOfFrames)
        self.tile_h, self.tile_w = int(ds.Rows), int(ds.Columns)
        self.frames = list(generate_frames(ds.PixelData, number_of_frames=self.n))
        try:
            ps = ds.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing
            self.mpp = float(ps[1]) * 1000.0
        except Exception:
            self.mpp = None

    def tile(self, k):
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(self.frames[k]))
        im.load()
        if im.mode == "YCbCr":
            im = im.convert("RGB")
        return im.convert("RGB")


def dicom_tile_features(path, enc, mean, std, dev, a, rng):
    """Encode tissue regions of a DICOM slide that OpenSlide cannot open. Tiles are grouped f x f
    (f = target mpp / stored mpp, e.g. 2 x 2 tiles of 0.25 um/px for 0.5 um/px) so every slide is
    encoded at about the same magnification. Returns ([n, d] array or None, info)."""
    from skimage.filters import threshold_otsu
    from PIL import Image
    t = DicomTiles(path)
    ds = t.ds
    cols = -(-int(getattr(ds, "TotalPixelMatrixColumns", t.tile_w)) // t.tile_w)
    rows = -(-int(getattr(ds, "TotalPixelMatrixRows", t.tile_h)) // t.tile_h)
    tiled_full = str(getattr(ds, "DimensionOrganizationType", "TILED_FULL")).upper() == "TILED_FULL" and rows * cols <= t.n
    f = max(1, int(round(a.mpp / t.mpp))) if (t.mpp and tiled_full) else 1
    small = np.zeros(t.n)                          # tissue fraction of every tile (16 x 16 thumbnail, saturation)
    sats = []
    for k in range(t.n):
        try:
            sats.append(np.asarray(t.tile(k).resize((16, 16)).convert("HSV"))[..., 1].astype(float))
        except Exception:
            sats.append(np.zeros((16, 16)))
    sat = np.stack(sats)
    th = threshold_otsu(sat) if sat.max() > sat.min() else 255
    small = (sat > max(th, 20)).mean((1, 2))
    if f > 1:                                      # blocks of f x f tiles in the TILED_FULL row-major layout
        blocks = [[(r + i) * cols + (c + j) for i in range(f) for j in range(f)]
                  for r in range(0, rows - f + 1, f) for c in range(0, cols - f + 1, f)]
    else:
        blocks = [[k] for k in range(t.n)]
    keep = [b for b in blocks if np.mean(small[b]) > 0.5]
    if a.max_patches and len(keep) > a.max_patches:
        keep = [keep[i] for i in rng.choice(len(keep), a.max_patches, replace=False)]

    def patch(b):
        if len(b) == 1:
            return t.tile(b[0]).resize((a.patch, a.patch))
        canvas = Image.new("RGB", (f * t.tile_w, f * t.tile_h), (255, 255, 255))
        for n_, k in enumerate(b):
            canvas.paste(t.tile(k), ((n_ % f) * t.tile_w, (n_ // f) * t.tile_h))
        return canvas.resize((a.patch, a.patch))
    feats = []
    for i in range(0, len(keep), a.batch):
        ims = [np.asarray(patch(b)) for b in keep[i: i + a.batch]]
        x = torch.tensor(np.stack(ims), device=dev).permute(0, 3, 1, 2).float().div(255)
        with torch.no_grad():
            feats.append(enc((x - mean) / std).float().cpu().numpy())
    mpp_txt = f" at {t.mpp * f:.2f} um/px" if t.mpp else ""
    info = f"{len(keep)} patches of {f}x{f} tiles ({t.tile_w}px){mpp_txt} (pydicom fallback)"
    return (np.concatenate(feats) if feats else None), info


def build_encoder(name):
    if name.startswith("timm:"):
        import timm
        m = timm.create_model(name[5:], pretrained=True, num_classes=0)
        cfg = m.pretrained_cfg
        return m, cfg.get("mean", (0.485, 0.456, 0.406)), cfg.get("std", (0.229, 0.224, 0.225))
    import torchvision
    w = None if name == "none" else torchvision.models.ResNet50_Weights.IMAGENET1K_V1
    r = torchvision.models.resnet50(weights=w)
    m = torch.nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3,
                            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten())
    return m, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def tissue_coords(slide, patch_px_level0, thumb_max=2048):
    from skimage.filters import threshold_otsu
    W, H = slide.dimensions
    scale = max(W, H) / thumb_max
    th = np.asarray(slide.get_thumbnail((int(W / scale), int(H / scale))).convert("HSV"))[..., 1].astype(float)
    t = threshold_otsu(th) if th.max() > th.min() else 255
    mask = th > max(t, 20)
    step = patch_px_level0 / scale
    coords = []
    for y in np.arange(0, H - patch_px_level0 + 1, patch_px_level0):
        for x in np.arange(0, W - patch_px_level0 + 1, patch_px_level0):
            cy, cx = int((y + patch_px_level0 / 2) / scale), int((x + patch_px_level0 / 2) / scale)
            y0, x0 = int(y / scale), int(x / scale)
            block = mask[y0: y0 + max(1, int(step)), x0: x0 + max(1, int(step))]
            if cy < mask.shape[0] and cx < mask.shape[1] and block.size and block.mean() > 0.5:
                coords.append((int(x), int(y)))
    return coords


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slides", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--encoder", default="resnet50_trunc")
    ap.add_argument("--mpp", type=float, default=0.5, help="target microns per pixel (0.5 ~ 20x)")
    ap.add_argument("--patch", type=int, default=224)
    ap.add_argument("--max_patches", type=int, default=2000, help="random subset per slide (0 = all)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N slides (quick test)")
    a = ap.parse_args()
    import openslide
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    enc, mean, std = build_encoder(a.encoder); enc = enc.eval().to(dev)
    mean, std = torch.tensor(mean, device=dev)[:, None, None], torch.tensor(std, device=dev)[:, None, None]
    rng = np.random.default_rng(a.seed)
    paths = list_slides(a.slides)
    if a.limit:
        paths = paths[: a.limit]
    print(f"{len(paths)} slides, encoder {a.encoder} on {dev}")
    for n, (p, name) in enumerate(paths, 1):
        out = os.path.join(a.out, name + ".npy")
        if os.path.exists(out):
            continue
        try:
            s = openslide.OpenSlide(p)
            mpp0 = float(s.properties.get(openslide.PROPERTY_NAME_MPP_X, 0.25) or 0.25)
            down = a.mpp / mpp0                                    # level-0 pixels per output pixel
            level = s.get_best_level_for_downsample(down)
            lvl_down = s.level_downsamples[level]
            read_px = int(round(a.patch * down / lvl_down))        # patch size at the chosen level
            coords = tissue_coords(s, int(round(a.patch * down)))
            if a.max_patches and len(coords) > a.max_patches:
                coords = [coords[i] for i in rng.choice(len(coords), a.max_patches, replace=False)]
            feats = []
            for b in range(0, len(coords), a.batch):
                ims = [np.asarray(s.read_region(c, level, (read_px, read_px)).convert("RGB").resize((a.patch, a.patch)))
                       for c in coords[b: b + a.batch]]
                x = torch.tensor(np.stack(ims), device=dev).permute(0, 3, 1, 2).float().div(255)
                with torch.no_grad():
                    feats.append(enc((x - mean) / std).float().cpu().numpy())
            if not feats:
                print(f"[{n}/{len(paths)}] {name}: no tissue found, skipped"); continue
            np.save(out, np.concatenate(feats).astype(np.float16))
            print(f"[{n}/{len(paths)}] {name}: {len(coords)} patches", flush=True)
        except Exception as e:
            if not p.lower().endswith(".dcm"):
                print(f"[{n}/{len(paths)}] {name}: failed ({type(e).__name__}: {e})"); continue
            try:                                   # OpenSlide could not decode this DICOM slide: read tiles directly
                f, info = dicom_tile_features(p, enc, mean, std, dev, a, rng)
                if f is None:
                    print(f"[{n}/{len(paths)}] {name}: no tissue found, skipped"); continue
                np.save(out, f.astype(np.float16))
                print(f"[{n}/{len(paths)}] {name}: {info}", flush=True)
            except Exception as e2:
                print(f"[{n}/{len(paths)}] {name}: failed ({type(e).__name__}: {e}; fallback: {type(e2).__name__}: {e2})")


if __name__ == "__main__":
    main()
