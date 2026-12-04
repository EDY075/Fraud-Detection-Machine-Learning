"""Baixa o dataset Credit Card Fraud Detection (ULB/Worldline) para data/.

Fonte canônica: Kaggle mlg-ulb/creditcardfraud (licença DbCL-1.0).
O dataset NÃO é versionado neste repositório (ver .gitignore e docs/DATASET.md).

Ordem das tentativas:
  1. Kaggle API (requer conta no Kaggle e `pip install kaggle` configurado);
  2. OpenML (data_id=1597, download público, sem login);
  3. Espelho no Hugging Face (não canônico — usado só como fallback).

O arquivo é verificado por tamanho (150.828.752 bytes) e SHA-256.
Se todas as fontes falharem, o erro explica como baixar manualmente.

Uso:  python scripts/download_data.py
"""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "creditcard.csv"
EXPECTED_BYTES = 150_828_752
EXPECTED_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

OPENML_URL = "https://www.openml.org/data/get_csv/1597/dataset_1597_creditcard.csv"
# Espelho não canônico, apenas fallback (mesmo arquivo do Kaggle/OpenML).
HF_MIRROR_URL = (
    "https://huggingface.co/datasets/manaskangutkar/credit_card_fraud_detection"
    "/resolve/main/creditcard.csv"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(path: Path) -> bool:
    size = path.stat().st_size
    digest = sha256(path)
    ok = size == EXPECTED_BYTES and digest == EXPECTED_SHA256
    print(f"  tamanho: {size} (esperado {EXPECTED_BYTES})")
    print(f"  sha256:  {digest}")
    print(f"  verificação: {'OK' if ok else 'FALHOU'}")
    return ok


def download_url(url: str, dest: Path) -> bool:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, dest.open("wb") as f:
        shutil.copyfileobj(r, f)
    return True


def try_kaggle(dest: Path) -> bool:
    if shutil.which("kaggle") is None:
        print("  Kaggle CLI não encontrada (pip install kaggle).")
        return False
    tmp = dest.parent / "creditcardfraud.zip"
    r = subprocess.run(
        ["kaggle", "datasets", "download", "mlg-ulb/creditcardfraud",
         "-p", str(dest.parent), "--force"],
        capture_output=True, text=True,
    )
    if r.returncode != 0 or not tmp.exists():
        print(f"  Kaggle falhou: {(r.stderr or r.stdout).strip()[:200]}")
        return False
    import zipfile

    with zipfile.ZipFile(tmp) as z:
        z.extract("creditcard.csv", dest.parent)
    tmp.unlink(missing_ok=True)
    return True


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists() and verify(DEST):
        print(f"Dataset já presente e verificado: {DEST}")
        return 0

    attempts = [
        ("Kaggle (mlg-ulb/creditcardfraud)", lambda: try_kaggle(DEST)),
        ("OpenML (data_id=1597)", lambda: download_url(OPENML_URL, DEST)),
        ("Espelho Hugging Face (fallback)",
         lambda: download_url(HF_MIRROR_URL, DEST)),
    ]
    for name, fn in attempts:
        print(f"Tentando: {name}")
        try:
            if fn() and verify(DEST):
                print(f"Download concluído: {DEST}")
                return 0
        except Exception as exc:  # noqa: BLE001 - tenta a próxima fonte
            print(f"  falhou: {exc}")
        DEST.unlink(missing_ok=True)

    print("Não foi possível baixar o dataset automaticamente.", file=sys.stderr)
    print("Baixe manualmente em https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
          file=sys.stderr)
    print("e salve como data/creditcard.csv (ver docs/DATASET.md).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
