"""
Extractor OCR para Streamlit Community Cloud
===========================================

Convierte PDFs escaneados e imágenes (.png, .jpg, .jpeg) en texto editable
y ofrece descarga en Word (.docx) y texto plano (.txt).

Decisiones de arquitectura
--------------------------
1. **Cero APIs de pago.** Todo ocurre en el propio contenedor de Streamlit:
   Tesseract hace el OCR y pdf2image/Poppler rasteriza los PDFs.
2. **Memoria acotada.** Un PDF no se convierte entero a una lista de imágenes
   en RAM. Se rasteriza por lotes a archivos temporales, se abre una sola
   imagen por hilo y se cierra en cuanto Tesseract termina. Los archivos
   temporales se eliminan al finalizar cada página y el directorio completo
   se borra al salir del contexto.
3. **Paralelismo controlado.** ThreadPoolExecutor procesa varias páginas a la
   vez. Tesseract se ejecuta como subproceso, por lo que los hilos son útiles
   incluso con el GIL de Python. `OMP_THREAD_LIMIT=1` evita que cada
   Tesseract abra a su vez varios hilos y sature la CPU del plan gratuito.
4. **Sin reprocesar al descargar.** Streamlit vuelve a ejecutar el script
   cuando se pulsa un botón de descarga. El resultado se guarda en
   `st.session_state` y se reutiliza si coinciden el hash del archivo y el
   idioma. Nunca se cachea el archivo original ni las imágenes.
5. **Privacidad.** No se escribe en almacenamiento permanente. El uploader
   mantiene el archivo en memoria mientras dura la sesión; la copia temporal
   que necesita Poppler se borra al terminar. Los textos extraídos solo viven
   en la sesión del navegador.

Variables de entorno opcionales (útil en local, no necesarias en Cloud):
- `TESSERACT_CMD`: ruta al ejecutable de Tesseract.
- `POPPLER_PATH`: carpeta que contiene `pdftoppm` y `pdfinfo`.
"""

from __future__ import annotations

import gc
import hashlib
import io
import logging
import os
import re
import shutil
import tempfile
import time
import unicodedata
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

# Tesseract usa OpenMP. Si se ejecutan varios procesos en paralelo, conviene
# limitar cada uno a un hilo para no sobrevender la CPU del contenedor.
# Debe definirse antes de lanzar los subprocesos de Tesseract.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import pytesseract
import streamlit as st
from docx import Document
from PIL import Image, ImageOps, UnidentifiedImageError
from pdf2image import convert_from_path, pdfinfo_from_path
from pdf2image.exceptions import (
    PDFInfoNotInstalledError,
    PDFPageCountError,
    PDFPopplerTimeoutError,
    PDFSyntaxError,
    PopplerNotInstalledError,
)

LOGGER = logging.getLogger("ocr_streamlit")

# ---------------------------------------------------------------------------
# Configuración del producto
# ---------------------------------------------------------------------------

APP_TITLE = "OCR a Word y TXT"
MAX_FILE_MB = 50
MAX_FILE_BYTES = MAX_FILE_MB * 1024 * 1024

# Límites pensados para que la app siga siendo ágil en el plan gratuito.
MAX_PDF_PAGES = 100
PDF_DPI = 300
MAX_IMAGE_SIDE = 4_000
MAX_IMAGE_PIXELS = 80_000_000
OCR_TIMEOUT_SECONDS = 120
POPPLER_TIMEOUT_SECONDS = 120

# Dos páginas a la vez es el punto dulce para el plan gratuito (1 vCPU y
# ~1 GB de RAM). Más workers aceleran en local, pero multiplican la memoria
# de Tesseract y pueden provocar un OOM en Community Cloud.
MAX_WORKERS = 2

TESSERACT_CONFIG = "--oem 3 --psm 3 -c preserve_interword_spaces=1"
POPPLER_PATH = (os.getenv("POPPLER_PATH") or "").strip() or None

# Etiqueta visible -> código ISO que entiende Tesseract. `spa+eng` es más lento
# que un solo idioma, pero evita tener que adivinar en documentos bilingües.
LANGUAGE_OPTIONS: dict[str, str] = {
    "Español": "spa",
    "Inglés": "eng",
    "Español + Inglés": "spa+eng",
}

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg"}

DOCX_MIME = (
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
)


# ---------------------------------------------------------------------------
# Tesseract: ruta y comprobación de idiomas
# ---------------------------------------------------------------------------

def _configure_tesseract() -> None:
    """Ajusta la ruta del binario si el entorno la proporciona."""
    configured = (os.getenv("TESSERACT_CMD") or "").strip()
    if configured:
        pytesseract.pytesseract.tesseract_cmd = configured
        return

    found = shutil.which("tesseract")
    if found:
        pytesseract.pytesseract.tesseract_cmd = found


_configure_tesseract()


class OcrAppError(Exception):
    """Error esperado que se puede mostrar al usuario sin detalles técnicos."""


class ConfigurationError(OcrAppError):
    """Falta un binario o un paquete de idioma del sistema."""


class DocumentError(OcrAppError):
    """El archivo no se puede leer o no contiene texto aprovechable."""


@dataclass(frozen=True, slots=True)
class PageError:
    page: int
    detail: str


@dataclass(frozen=True, slots=True)
class OcrResult:
    pages: tuple[str, ...]
    errors: tuple[PageError, ...]
    elapsed_seconds: float

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def text(self) -> str:
        return _join_pages(self.pages)


# ---------------------------------------------------------------------------
# Utilidades de archivo y texto
# ---------------------------------------------------------------------------

def _join_pages(pages: Sequence[str]) -> str:
    """Une páginas omitiendo las vacías y conservando párrafos."""
    return "\n\n".join(page.strip() for page in pages if page.strip()).strip()


def _normalize_text(text: str) -> str:
    """Limpieza conservadora: no reescribe palabras ni corrige OCR."""
    text = text.replace("\x0c", "\n").replace("\r\n", "\n").replace("\r", "\n")
    # Elimina caracteres de control que Word/XML no admiten (Tesseract
    # puede dejarlos en escaneos muy ruidosos). Conserva tabuladores y saltos.
    text = "".join(
        character
        for character in text
        if character in "\n\t" or ord(character) >= 32
    )
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    # Tesseract puede dejar muchas líneas en blanco al final de una página.
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def _upload_digest(uploaded_file: Any) -> str:
    """SHA-256 leído por bloques para no duplicar el archivo en RAM."""
    digest = hashlib.sha256()
    uploaded_file.seek(0)
    while chunk := uploaded_file.read(1024 * 1024):
        digest.update(chunk)
    uploaded_file.seek(0)
    return digest.hexdigest()


def _copy_upload_to(uploaded_file: Any, destination: Path) -> None:
    """Copia el uploader a un archivo temporal sin cargarlo entero en memoria."""
    uploaded_file.seek(0)
    try:
        with destination.open("wb") as output:
            while chunk := uploaded_file.read(1024 * 1024):
                output.write(chunk)
    finally:
        # Streamlit conserva el objeto entre reruns; dejarlo al inicio evita
        # que una descarga posterior lea desde el final del archivo.
        uploaded_file.seek(0)


def _safe_unlink(path: str | Path) -> None:
    """Borra una imagen temporal; en Windows un lock no debe romper la app."""
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        LOGGER.warning("No se pudo borrar el temporal %s", path, exc_info=True)


def _safe_stem(name: str) -> str:
    """Nombre de descarga sin acentos, espacios ni caracteres problemáticos."""
    ascii_name = (
        unicodedata.normalize("NFKD", Path(name).stem)
        .encode("ascii", "ignore")
        .decode("ascii")
    )
    slug = re.sub(r"[^A-Za-z0-9]+", "-", ascii_name).strip("-")
    return (slug[:60] or "documento").lower()


def _human_size(size_bytes: int) -> str:
    size_mb = size_bytes / (1024 * 1024)
    if size_mb < 1:
        return f"{size_bytes / 1024:.0f} KB"
    return f"{size_mb:.1f} MB"


def _format_int(value: int) -> str:
    """Formato español: 12.345 en lugar de 12,345."""
    return f"{value:,}".replace(",", ".")


def _format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, remainder = divmod(int(seconds), 60)
    return f"{minutes} min {remainder} s"


# ---------------------------------------------------------------------------
# Comprobación de dependencias del sistema
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _available_tesseract_languages() -> frozenset[str]:
    """Devuelve los idiomas instalados. Se cachea: no cambian en caliente."""
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError as exc:
        raise ConfigurationError(
            "Tesseract OCR no está disponible en el servidor. "
            "Añade `tesseract-ocr` a `packages.txt` y vuelve a desplegar."
        ) from exc
    except OSError as exc:
        raise ConfigurationError(
            "No se pudo ejecutar Tesseract. Revisa `packages.txt` y la "
            "variable `TESSERACT_CMD`."
        ) from exc

    try:
        languages = pytesseract.get_languages(config="")
    except pytesseract.TesseractError as exc:
        raise ConfigurationError(
            "Tesseract está instalado, pero no se pudieron leer sus datos "
            "de idioma. Revisa los paquetes `tesseract-ocr-*`."
        ) from exc

    return frozenset(languages)


def _ensure_language_ready(language_code: str) -> None:
    available = _available_tesseract_languages()
    requested = {code for code in language_code.split("+") if code}
    missing = sorted(requested - available)
    if missing:
        packages = ", ".join(f"`tesseract-ocr-{code}`" for code in missing)
        raise ConfigurationError(
            f"Faltan datos de idioma para: {', '.join(missing)}. "
            f"Añade {packages} a `packages.txt` y vuelve a desplegar."
        )


# ---------------------------------------------------------------------------
# OCR de una imagen
# ---------------------------------------------------------------------------

def _ocr_image_path(path: str, language_code: str) -> str:
    """Abre una imagen, la OCRiza y la cierra inmediatamente.

    La imagen se mantiene abierta el mínimo tiempo posible. El `finally`
    garantiza el cierre incluso si Tesseract falla o se agota el tiempo.
    """
    image: Image.Image | None = None

    try:
        with Image.open(path) as source:
            # Comprobación barata basada en la cabecera, antes de cargar
            # decenas de megapíxeles en memoria.
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise DocumentError(
                    "La imagen tiene demasiados píxeles para el plan gratuito."
                )

            # Respeta la orientación EXIF de las fotos de móvil.
            oriented = ImageOps.exif_transpose(source)
            try:
                # Tesseract trabaja mejor en escala de grises y usa menos RAM.
                image = oriented.convert("L")
            finally:
                if oriented is not source:
                    oriented.close()

        # Un lado máximo de 4000 px conserva una página A4 a 300 DPI y evita
        # que una foto de 48 MP se convierta en un problema de memoria.
        if max(image.size) > MAX_IMAGE_SIDE:
            ratio = MAX_IMAGE_SIDE / max(image.size)
            new_size = (
                max(1, round(image.width * ratio)),
                max(1, round(image.height * ratio)),
            )
            resized = image.resize(new_size, Image.Resampling.LANCZOS)
            image.close()
            image = resized

        raw_text = pytesseract.image_to_string(
            image,
            lang=language_code,
            config=TESSERACT_CONFIG,
            timeout=OCR_TIMEOUT_SECONDS,
        )
        return _normalize_text(raw_text)

    except UnidentifiedImageError as exc:
        raise DocumentError(
            "Una de las imágenes no tiene un formato válido o está dañada."
        ) from exc
    except Image.DecompressionBombError as exc:
        raise DocumentError(
            "Una de las imágenes es demasiado grande para procesarla con seguridad."
        ) from exc
    finally:
        if image is not None:
            image.close()
            image = None


# ---------------------------------------------------------------------------
# PDF: rasterizado por lotes y OCR en paralelo
# ---------------------------------------------------------------------------

def _read_pdf_page_count(pdf_path: Path) -> int:
    try:
        info = pdfinfo_from_path(
            str(pdf_path),
            poppler_path=POPPLER_PATH,
            timeout=POPPLER_TIMEOUT_SECONDS,
        )
    except PDFInfoNotInstalledError as exc:
        raise ConfigurationError(
            "Falta `poppler-utils` en el servidor. Añádelo a `packages.txt` "
            "y vuelve a desplegar."
        ) from exc
    except PopplerNotInstalledError as exc:
        raise ConfigurationError(
            "No se encontró Poppler. Añade `poppler-utils` a `packages.txt`."
        ) from exc
    except PDFPageCountError as exc:
        raise DocumentError(
            "No se pudo leer el PDF. Comprueba que no esté dañado o protegido "
            "con contraseña."
        ) from exc
    except MemoryError:
        # No convertir un fallo de memoria en un mensaje de PDF dañado.
        raise
    except Exception as exc:  # pdfinfo devuelve errores muy distintos según SO
        LOGGER.warning("pdfinfo falló: %s", exc, exc_info=True)
        raise DocumentError(
            "No se pudo analizar el PDF. Prueba a exportarlo de nuevo."
        ) from exc

    total_pages = int(info.get("Pages", 0))
    if total_pages < 1:
        raise DocumentError("El PDF no contiene páginas legibles.")
    if total_pages > MAX_PDF_PAGES:
        raise DocumentError(
            f"El PDF tiene {total_pages} páginas. El límite es "
            f"{MAX_PDF_PAGES} para mantener la app rápida en el plan gratuito."
        )
    return total_pages


def _render_pdf_batch(
    pdf_path: Path,
    output_dir: Path,
    first_page: int,
    last_page: int,
) -> list[str]:
    """Rasteriza solo un lote a disco y devuelve rutas, nunca PIL Images."""
    try:
        rendered = convert_from_path(
            str(pdf_path),
            dpi=PDF_DPI,
            first_page=first_page,
            last_page=last_page,
            fmt="png",
            output_folder=str(output_dir),
            paths_only=True,          # clave: no carga las páginas en RAM
            grayscale=True,
            thread_count=1,           # el paralelismo lo hace ThreadPoolExecutor
            poppler_path=POPPLER_PATH,
            timeout=POPPLER_TIMEOUT_SECONDS,
        )
    except PDFPopplerTimeoutError as exc:
        raise DocumentError(
            "Poppler tardó demasiado en convertir el PDF. Prueba con menos páginas."
        ) from exc
    except PDFSyntaxError as exc:
        raise DocumentError(
            "El PDF tiene errores de sintaxis y no se pudo convertir."
        ) from exc
    except PDFInfoNotInstalledError as exc:
        raise ConfigurationError(
            "Falta `poppler-utils` en el servidor. Añádelo a `packages.txt`."
        ) from exc
    except PopplerNotInstalledError as exc:
        raise ConfigurationError(
            "No se encontró Poppler. Añade `poppler-utils` a `packages.txt`."
        ) from exc
    except MemoryError:
        raise
    except Exception as exc:
        LOGGER.warning("Conversión de PDF falló: %s", exc, exc_info=True)
        raise DocumentError(
            "No se pudieron convertir las páginas del PDF. "
            "Comprueba que no esté dañado o protegido."
        ) from exc

    return [str(path) for path in rendered]


def _page_number_from_path(path: str, fallback: int) -> int:
    """Recupera el número real que Poppler pone al final del nombre."""
    match = re.search(r"-(\d+)\.[A-Za-z0-9]+$", Path(path).name)
    if not match:
        return fallback
    return int(match.group(1))


def _process_pdf(
    pdf_path: Path,
    work_dir: Path,
    language_code: str,
    on_progress: Callable[[int, int, int], None],
) -> tuple[list[str], list[PageError]]:
    total_pages = _read_pdf_page_count(pdf_path)
    on_progress(0, total_pages, 1)

    page_texts: list[str] = [""] * total_pages
    errors: list[PageError] = []
    completed = 0
    workers = min(MAX_WORKERS, total_pages)
    # Dos lotes por trabajador mantiene la CPU ocupada sin llenar el disco.
    batch_size = max(workers * 2, 4)
    render_dir = work_dir / "pages"
    render_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="ocr-page",
    ) as executor:
        for first_page in range(1, total_pages + 1, batch_size):
            last_page = min(total_pages, first_page + batch_size - 1)
            paths = _render_pdf_batch(
                pdf_path, render_dir, first_page, last_page
            )
            expected = last_page - first_page + 1
            if len(paths) != expected:
                raise DocumentError(
                    "No se pudieron renderizar todas las páginas del PDF."
                )

            # pdf2image ordena por nombre; el número real del sufijo evita
            # depender del orden lexicográfico cuando hay más de 9 páginas.
            page_numbers: list[int] = []
            for offset, page_path in enumerate(paths):
                number = _page_number_from_path(
                    page_path, first_page + offset
                )
                if not first_page <= number <= last_page:
                    number = first_page + offset
                page_numbers.append(number)
            if len(set(page_numbers)) != len(page_numbers):
                page_numbers = list(range(first_page, last_page + 1))

            futures = {
                executor.submit(
                    _ocr_image_path, page_path, language_code
                ): (page_number, page_path)
                for page_number, page_path in zip(page_numbers, paths)
            }

            for future in as_completed(futures):
                page_number, page_path = futures[future]
                try:
                    page_texts[page_number - 1] = future.result()
                except MemoryError:
                    # Aborta el documento completo: seguir solo empeoraría.
                    raise
                except Exception as exc:
                    # Una página defectuosa no debe tirar las otras 99.
                    LOGGER.warning(
                        "Fallo de OCR en la página %s: %s",
                        page_number,
                        exc,
                        exc_info=True,
                    )
                    errors.append(
                        PageError(
                            page=page_number,
                            detail=_page_error_detail(exc),
                        )
                    )
                finally:
                    _safe_unlink(page_path)
                    completed += 1
                    on_progress(completed, total_pages, page_number)

    errors.sort(key=lambda error: error.page)
    return page_texts, errors


def _page_error_detail(exc: Exception) -> str:
    """Mensaje corto y sin rutas temporales para la interfaz."""
    if isinstance(exc, OcrAppError):
        return str(exc)
    if isinstance(exc, pytesseract.TesseractNotFoundError):
        return "Tesseract no está disponible en el servidor."
    message = str(exc).lower()
    if "timeout" in message or "timed out" in message:
        return "Tiempo de espera agotado al procesar la página."
    if isinstance(exc, pytesseract.TesseractError):
        return "Tesseract no pudo procesar la página."
    if isinstance(exc, OSError):
        return "No se pudo leer la imagen de la página."
    return f"Error inesperado ({type(exc).__name__})."


# ---------------------------------------------------------------------------
# Procesamiento completo
# ---------------------------------------------------------------------------

def process_document(
    uploaded_file: Any,
    language_code: str,
    on_progress: Callable[[int, int, int], None],
) -> OcrResult:
    """Procesa un uploader de Streamlit y devuelve solo texto (nunca imágenes)."""
    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise DocumentError(
            "Formato no admitido. Usa PDF, PNG, JPG o JPEG."
        )

    if int(getattr(uploaded_file, "size", 0) or 0) > MAX_FILE_BYTES:
        raise DocumentError(
            f"El archivo supera el límite de {MAX_FILE_MB} MB."
        )

    # Falla rápido si faltan Tesseract o el paquete de idioma.
    _ensure_language_ready(language_code)

    started_at = time.perf_counter()
    try:
        # En Linux (Cloud) el borrado es inmediato. En Windows, un antivirus
        # puede retener un archivo un instante; no debe tumbar el resultado.
        with tempfile.TemporaryDirectory(
            prefix="ocr_streamlit_",
            ignore_cleanup_errors=True,
        ) as tmp_dir:
            work_dir = Path(tmp_dir)
            source_path = work_dir / f"original{suffix}"
            _copy_upload_to(uploaded_file, source_path)

            if suffix == ".pdf":
                pages, errors = _process_pdf(
                    source_path,
                    work_dir,
                    language_code,
                    on_progress,
                )
            else:
                on_progress(0, 1, 1)
                text = _ocr_image_path(str(source_path), language_code)
                on_progress(1, 1, 1)
                pages, errors = [text], []

            text = _join_pages(pages)
            if not text:
                if errors:
                    first_error = errors[0]
                    raise DocumentError(
                        "No se pudo extraer texto. "
                        f"Primera página con error: {first_error.page} "
                        f"({first_error.detail})."
                    )
                raise DocumentError(
                    "No se detectó texto. Prueba con un escaneo más nítido, "
                    "otra resolución o revisa el idioma seleccionado."
                )

            return OcrResult(
                pages=tuple(pages),
                errors=tuple(errors),
                elapsed_seconds=time.perf_counter() - started_at,
            )
    except (ConfigurationError, DocumentError):
        raise
    except MemoryError as exc:
        raise DocumentError(
            "El documento agotó la memoria disponible. Prueba con menos "
            "páginas o un archivo más ligero."
        ) from exc
    except Exception as exc:
        LOGGER.exception("Error inesperado procesando un %s", suffix)
        raise DocumentError(
            "No se pudo procesar el documento. Revisa los logs de Streamlit."
        ) from exc
    finally:
        # Cierra ciclos de referencia de Pillow que el recolector podría
        # tardar en liberar; se hace una vez por documento, no por página.
        gc.collect()


# ---------------------------------------------------------------------------
# Exportación
# ---------------------------------------------------------------------------

def _build_docx(pages: Sequence[str]) -> bytes:
    """Genera un .docx con un salto de página por cada página con contenido."""
    document = Document()
    document.core_properties.title = "Texto extraído con OCR"
    document.core_properties.author = "Extractor OCR"
    document.core_properties.comments = (
        "Texto obtenido con Tesseract OCR desde un PDF o una imagen."
    )

    has_content = False
    for page_text in pages:
        clean_page = page_text.strip()
        if not clean_page:
            continue

        if has_content:
            document.add_page_break()

        # Conserva párrafos separados por una línea en blanco. Los saltos
        # simples dentro de un párrafo se mantienen como <w:br/> en Word.
        for block in re.split(r"\n\s*\n", clean_page):
            block = block.strip("\n")
            if block.strip():
                document.add_paragraph(block)

        has_content = True

    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _build_txt(pages: Sequence[str]) -> bytes:
    text = _join_pages(pages)
    return (text + "\n" if text else "").encode("utf-8")


# ---------------------------------------------------------------------------
# Interfaz de Streamlit
# ---------------------------------------------------------------------------

def _inject_css() -> None:
    st.markdown(
        """
        <style>
          .block-container {
            max-width: 900px;
            padding-top: 2.2rem;
            padding-bottom: 3rem;
          }
          .hero {
            padding: 1.6rem 1.7rem;
            border: 1px solid rgba(128, 128, 128, .22);
            border-radius: 18px;
            background: linear-gradient(
              135deg,
              rgba(20, 184, 166, .10),
              rgba(59, 130, 246, .06)
            );
            margin-bottom: 1rem;
          }
          .hero .kicker {
            color: #0f766e;
            font-size: .74rem;
            font-weight: 800;
            letter-spacing: .12em;
            text-transform: uppercase;
            margin-bottom: .45rem;
          }
          .hero h1 {
            font-size: clamp(1.65rem, 4vw, 2.35rem);
            line-height: 1.15;
            margin: 0 0 .55rem 0;
          }
          .hero p {
            margin: 0;
            opacity: .82;
            max-width: 62ch;
          }
          .privacy {
            padding: .8rem 1rem;
            border: 1px solid rgba(20, 184, 166, .28);
            border-radius: 12px;
            background: rgba(20, 184, 166, .07);
            font-size: .92rem;
            margin: .2rem 0 1.2rem 0;
          }
          div[data-testid="stFileUploaderDropzone"] {
            border-radius: 14px;
          }
          .stButton > button,
          .stDownloadButton > button {
            border-radius: 10px;
            font-weight: 650;
          }
          @media (max-width: 640px) {
            .block-container { padding-top: 1.2rem; }
            .hero { padding: 1.2rem; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_footer() -> None:
    st.caption(
        "Tesseract OCR · pdf2image/Poppler · python-docx · "
        "Streamlit Community Cloud"
    )


def _render_result(cached: dict[str, Any], source_name: str) -> None:
    """Muestra métricas, vista previa y descargas usando datos ya calculados."""
    text: str = cached["text"]
    errors: tuple[tuple[int, str], ...] = cached["errors"]

    st.success("Texto extraído correctamente.")
    st.caption(f"Idioma: {cached.get('language_label', '—')}")
    metric_columns = st.columns(3)
    metric_columns[0].metric("Páginas", _format_int(cached["page_count"]))
    metric_columns[1].metric("Caracteres", _format_int(len(text)))
    metric_columns[2].metric(
        "Tiempo", _format_seconds(cached["elapsed_seconds"])
    )

    if errors:
        st.warning(
            f"{len(errors)} página(s) no se pudieron procesar. "
            "El resto del documento sí se incluyó en las descargas."
        )
        with st.expander("Ver páginas con problemas"):
            for page_number, detail in errors:
                st.write(f"**Página {page_number}:** {detail}")

    # La vista previa se recorta para no renderizar varios MB de texto en el
    # navegador; los archivos descargables contienen el texto completo.
    preview_limit = 6_000
    preview = text[:preview_limit]
    if len(text) > preview_limit:
        preview += "\n\n[… vista previa recortada …]"

    st.text_area(
        "Vista previa del texto",
        value=preview,
        height=300,
        disabled=True,
        label_visibility="collapsed",
    )
    if len(text) > preview_limit:
        st.caption(
            f"Vista previa de {_format_int(preview_limit)} de "
            f"{_format_int(len(text))} caracteres."
        )

    st.divider()
    download_columns = st.columns(2)
    stem = _safe_stem(source_name)
    with download_columns[0]:
        st.download_button(
            "Descargar Word (.docx)",
            data=cached["docx"],
            file_name=f"{stem}_ocr.docx",
            mime=DOCX_MIME,
            type="primary",
            width="stretch",
            key="download_docx",
        )
    with download_columns[1]:
        st.download_button(
            "Descargar texto (.txt)",
            data=cached["txt"],
            file_name=f"{stem}_ocr.txt",
            mime="text/plain",
            width="stretch",
            key="download_txt",
        )
    st.caption(
        "Los archivos se generan en memoria y se descargan directamente. "
        "No se guardan en el servidor."
    )


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="📄",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    _inject_css()

    if "uploader_nonce" not in st.session_state:
        st.session_state["uploader_nonce"] = 0

    st.markdown(
        """
        <div class="hero">
          <div class="kicker">OCR local · Streamlit + Tesseract</div>
          <h1>De un PDF o una imagen a texto editable</h1>
          <p>
            Extrae el texto de documentos escaneados, elige el idioma y
            descarga el resultado en Word o TXT. Sin APIs de pago.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="privacy">
          🔒 <strong>Privacidad:</strong> tus archivos se eliminan al instante.
          No se envían a APIs externas ni se almacenan de forma permanente.
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Sube tu documento",
        type=["pdf", "png", "jpg", "jpeg"],
        accept_multiple_files=False,
        max_upload_size=MAX_FILE_MB,
        help=(
            "PDF escaneado o imagen. Cuanto más nítido sea el original, "
            "mejor será el resultado del OCR."
        ),
        key=f"uploader_{st.session_state['uploader_nonce']}",
    )

    if uploaded is None:
        # Si se quitó el archivo, libera también el texto y el DOCX cacheados.
        st.session_state.pop("ocr_result", None)
        st.info(
            "Sube un PDF o una imagen para comenzar. "
            f"Máximo {MAX_FILE_MB} MB y {MAX_PDF_PAGES} páginas por PDF."
        )
        _render_footer()
        return

    file_size = int(getattr(uploaded, "size", 0) or 0)
    if file_size > MAX_FILE_BYTES:
        st.error(f"El archivo supera el límite de {MAX_FILE_MB} MB.")
        _render_footer()
        return

    suffix = Path(uploaded.name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        st.error("Formato no admitido. Usa PDF, PNG, JPG o JPEG.")
        _render_footer()
        return

    st.caption(f"{uploaded.name} · {_human_size(file_size)}")
    language_label = st.selectbox(
        "Idioma del documento",
        options=list(LANGUAGE_OPTIONS),
        index=0,
        help=(
            "Elige el idioma predominante. Para documentos bilingües usa "
            "Español + Inglés; es algo más lento, pero más preciso."
        ),
    )
    language_code = LANGUAGE_OPTIONS[language_label]
    st.caption(
        f"PDF: {PDF_DPI} DPI · Hasta {MAX_PDF_PAGES} páginas · "
        f"Imágenes: lado máximo {MAX_IMAGE_SIDE} px"
    )

    try:
        digest = _upload_digest(uploaded)
    except Exception:
        LOGGER.exception("No se pudo leer el archivo subido")
        st.error("No se pudo leer el archivo. Vuelve a subirlo.")
        _render_footer()
        return

    signature = (digest, language_code)
    cached = st.session_state.get("ocr_result")
    if cached is not None and cached.get("signature") != signature:
        # Archivo o idioma distinto: libera el resultado anterior.
        st.session_state.pop("ocr_result", None)
        cached = None

    process_clicked = st.button(
        "Extraer texto",
        type="primary",
        width="stretch",
        disabled=file_size == 0,
    )

    if process_clicked:
        if cached is not None:
            st.toast("Este documento ya está procesado con el idioma elegido.")
        else:
            progress = st.progress(
                0.0, text="Preparando documento…"
            )
            status = st.empty()

            def on_progress(done: int, total: int, page: int) -> None:
                fraction = (done / total) if total else 0.0
                if done == 0:
                    progress.progress(
                        0.0,
                        text=f"Procesando página 1 de {total}…",
                    )
                    return
                progress.progress(
                    min(max(fraction, 0.0), 1.0),
                    text=f"Procesando… {done} de {total} páginas",
                )
                status.markdown(
                    f"Última página completada: **{page}** · "
                    f"**{done}/{total}**"
                )

            try:
                result = process_document(
                    uploaded,
                    language_code,
                    on_progress,
                )
            except ConfigurationError as exc:
                progress.empty()
                status.empty()
                st.error(str(exc))
            except DocumentError as exc:
                progress.empty()
                status.empty()
                st.error(str(exc))
            except MemoryError:
                progress.empty()
                status.empty()
                st.error(
                    "El documento agotó la memoria disponible. Prueba con "
                    "menos páginas o un archivo más ligero."
                )
            except Exception:
                LOGGER.exception("Error inesperado en la interfaz")
                progress.empty()
                status.empty()
                st.error(
                    "Ocurrió un error inesperado. Revisa los logs de Streamlit."
                )
            else:
                try:
                    docx_bytes = _build_docx(result.pages)
                    txt_bytes = _build_txt(result.pages)
                except Exception:
                    LOGGER.exception("No se pudieron generar las descargas")
                    progress.empty()
                    status.empty()
                    st.error(
                        "El texto se extrajo, pero no se pudieron generar "
                        "los archivos de descarga."
                    )
                else:
                    st.session_state["ocr_result"] = {
                        "signature": signature,
                        "text": result.text,
                        "txt": txt_bytes,
                        "docx": docx_bytes,
                        "page_count": result.page_count,
                        "elapsed_seconds": result.elapsed_seconds,
                        "errors": tuple(
                            (error.page, error.detail)
                            for error in result.errors
                        ),
                        "language_label": language_label,
                    }
                    progress.progress(
                        1.0, text="Extracción completada"
                    )
                    status.empty()
                    st.toast("Texto extraído correctamente.")

    cached = st.session_state.get("ocr_result")
    if cached is not None and cached.get("signature") == signature:
        _render_result(cached, uploaded.name)
        st.divider()
        if st.button(
            "Procesar otro documento",
            type="secondary",
            width="stretch",
            key="clear_document",
        ):
            st.session_state.pop("ocr_result", None)
            st.session_state["uploader_nonce"] += 1
            st.rerun()

    _render_footer()


if __name__ == "__main__":
    main()
