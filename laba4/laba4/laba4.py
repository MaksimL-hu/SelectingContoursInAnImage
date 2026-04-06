from pathlib import Path
from io import BytesIO
import requests
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------
# НАСТРОЙКИ
# -----------------------------
ORIGIN = "https://www.slavcorpora.ru"
SAMPLE_ID = "b008ae91-32cf-4d7d-84e4-996144e4edb7"
LIMIT = 3

OUTPUT_DIR = Path("lab4_output")
INPUT_DIR = OUTPUT_DIR / "input_png"
GRAY_DIR = OUTPUT_DIR / "grayscale"
GX_DIR = OUTPUT_DIR / "gx"
GY_DIR = OUTPUT_DIR / "gy"
G_DIR = OUTPUT_DIR / "g"
BINARY_DIR = OUTPUT_DIR / "binary"

THRESHOLD = 90   # порог бинаризации G, подбирается опытным путём

for folder in [OUTPUT_DIR, INPUT_DIR, GRAY_DIR, GX_DIR, GY_DIR, G_DIR, BINARY_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# -----------------------------
# МАСКИ ПРЮИТТА 5x5
# -----------------------------
# Gx: левая часть отрицательная, правая положительная
KERNEL_GX = np.array([
    [-1,  0,  0,  0,  1],
    [-1,  0,  0,  0,  1],
    [-1,  0,  0,  0,  1],
    [-1,  0,  0,  0,  1],
    [-1,  0,  0,  0,  1],
], dtype=np.float32)

# Gy: верхняя часть отрицательная, нижняя положительная
KERNEL_GY = np.array([
    [-1, -1, -1, -1, -1],
    [ 0,  0,  0,  0,  0],
    [ 0,  0,  0,  0,  0],
    [ 0,  0,  0,  0,  0],
    [ 1,  1,  1,  1,  1],
], dtype=np.float32)


# -----------------------------
# ЗАГРУЗКА ИЗОБРАЖЕНИЙ ИЗ API
# -----------------------------
def fetch_sample_image_urls(origin: str, sample_id: str, limit: int | None = None) -> list[str]:
    response = requests.get(f"{origin}/api/samples/{sample_id}", timeout=30)
    response.raise_for_status()
    sample_data = response.json()

    image_urls = [f"{origin}/images/{page['filename']}" for page in sample_data["pages"]]

    if limit is not None:
        image_urls = image_urls[:limit]

    return image_urls


def download_images_as_png(image_urls: list[str], out_dir: Path) -> list[Path]:
    saved_paths = []

    for idx, url in enumerate(image_urls, start=1):
        response = requests.get(url, timeout=30)
        response.raise_for_status()

        img = Image.open(BytesIO(response.content)).convert("RGB")
        out_path = out_dir / f"img_{idx:03d}.png"
        img.save(out_path, format="PNG")
        saved_paths.append(out_path)

        print(f"[OK] Скачано: {out_path}")

    return saved_paths


# -----------------------------
# RGB -> GRAYSCALE ВРУЧНУЮ
# -----------------------------
def rgb_to_grayscale_manual(rgb: np.ndarray) -> np.ndarray:
    rgb_f = rgb.astype(np.float32)

    r = rgb_f[:, :, 0]
    g = rgb_f[:, :, 1]
    b = rgb_f[:, :, 2]

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.clip(gray, 0, 255).astype(np.uint8)


def load_rgb_and_gray(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = Image.open(path).convert("RGB")
    rgb = np.array(img, dtype=np.uint8)
    gray = rgb_to_grayscale_manual(rgb)
    return rgb, gray


# -----------------------------
# СОХРАНЕНИЕ
# -----------------------------
def save_gray_image(img: np.ndarray, path: Path) -> None:
    Image.fromarray(img, mode="L").save(path)


# -----------------------------
# СВЁРТКА ВРУЧНУЮ
# -----------------------------
def convolve_manual(gray: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Ручная свёртка изображения с ядром.
    """
    h, w = gray.shape
    kh, kw = kernel.shape
    pad_y = kh // 2
    pad_x = kw // 2

    padded = np.pad(gray.astype(np.float32), ((pad_y, pad_y), (pad_x, pad_x)), mode="edge")
    result = np.zeros((h, w), dtype=np.float32)

    for ky in range(kh):
        for kx in range(kw):
            coeff = kernel[ky, kx]
            if coeff != 0:
                result += coeff * padded[ky:ky + h, kx:kx + w]

    return result


# -----------------------------
# НОРМАЛИЗАЦИЯ
# -----------------------------
def normalize_to_0_255(img: np.ndarray) -> np.ndarray:
    """
    Нормализация массива в диапазон 0..255.
    """
    img_min = float(img.min())
    img_max = float(img.max())

    if img_max - img_min < 1e-9:
        return np.zeros_like(img, dtype=np.uint8)

    norm = (img - img_min) / (img_max - img_min)
    norm = norm * 255.0
    return np.clip(norm, 0, 255).astype(np.uint8)


# -----------------------------
# БИНАРИЗАЦИЯ ВРУЧНУЮ
# -----------------------------
def threshold_binary(img: np.ndarray, threshold: int) -> np.ndarray:
    """
    Ручная бинаризация.
    """
    binary = np.where(img >= threshold, 255, 0).astype(np.uint8)
    return binary


# -----------------------------
# ДЕМОНСТРАЦИЯ
# -----------------------------
def save_demo(
    rgb: np.ndarray,
    gray: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    g: np.ndarray,
    binary: np.ndarray,
    out_path: Path
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(rgb)
    axes[0, 0].set_title("Исходное цветное")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(gray, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Полутоновое")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(gx, cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("Gx")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(gy, cmap="gray", vmin=0, vmax=255)
    axes[1, 0].set_title("Gy")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(g, cmap="gray", vmin=0, vmax=255)
    axes[1, 1].set_title("G")
    axes[1, 1].axis("off")

    axes[1, 2].imshow(binary, cmap="gray", vmin=0, vmax=255)
    axes[1, 2].set_title(f"Бинаризация G (T={THRESHOLD})")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# -----------------------------
# ОБРАБОТКА ОДНОГО ИЗОБРАЖЕНИЯ
# -----------------------------
def process_one_image(path: Path) -> None:
    stem = path.stem

    rgb, gray = load_rgb_and_gray(path)

    gx_raw = convolve_manual(gray, KERNEL_GX)
    gy_raw = convolve_manual(gray, KERNEL_GY)
    g_raw = np.sqrt(gx_raw ** 2 + gy_raw ** 2)

    gx_norm = normalize_to_0_255(gx_raw)
    gy_norm = normalize_to_0_255(gy_raw)
    g_norm = normalize_to_0_255(g_raw)

    binary = threshold_binary(g_norm, THRESHOLD)

    gray_path = GRAY_DIR / f"{stem}_gray.bmp"
    gx_path = GX_DIR / f"{stem}_gx.bmp"
    gy_path = GY_DIR / f"{stem}_gy.bmp"
    g_path = G_DIR / f"{stem}_g.bmp"
    binary_path = BINARY_DIR / f"{stem}_g_binary.bmp"

    save_gray_image(gray, gray_path)
    save_gray_image(gx_norm, gx_path)
    save_gray_image(gy_norm, gy_path)
    save_gray_image(g_norm, g_path)
    save_gray_image(binary, binary_path)

    print(f"[OK] Обработано: {path.name}")
    print(f"     gray:   {gray_path}")
    print(f"     gx:     {gx_path}")
    print(f"     gy:     {gy_path}")
    print(f"     g:      {g_path}")
    print(f"     binary: {binary_path}")


# -----------------------------
# MAIN
# -----------------------------
def main():
    print("=== Лабораторная работа: Выделение контуров ===")
    print("Оператор Прюитт 5x5")
    print(f"Порог бинаризации G: {THRESHOLD}")
    print()

    print("Загрузка изображений из API...")
    image_urls = fetch_sample_image_urls(ORIGIN, SAMPLE_ID, limit=LIMIT)
    print(f"Найдено изображений: {len(image_urls)}")

    input_paths = download_images_as_png(image_urls, INPUT_DIR)

    print("\nЗапуск обработки...")
    for path in input_paths:
        process_one_image(path)

    print("\nГотово.")
    print(f"Результаты сохранены в: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()