"""Patient-ID handling shared by every reader, so CT/PET, clinical, genes and slides join on one key."""
import re


def norm_id(pid):
    """Upper-case and strip; TCGA barcodes are cut to the 12-character patient barcode (TCGA-XX-XXXX)."""
    if pid is None:
        return None
    s = str(pid).strip().upper()
    if not s or s in ("NAN", "NONE"):
        return None
    m = re.match(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", s)
    return m.group(1) if m else s
