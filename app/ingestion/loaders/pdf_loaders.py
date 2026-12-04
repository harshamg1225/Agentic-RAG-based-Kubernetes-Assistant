import logfire
from pypdf import PdfReader


def parse_pdf(file_path: str) -> str:
    """
    Extract text from a PDF using pypdf.
    Falls back to pdfplumber for pages where pypdf returns no text.
    Preserves the original page order.
    """

    with logfire.span("PDF Parsing (local)", filename=file_path):
        try:
            reader = PdfReader(file_path)

            total_pages = len(reader.pages)
            logfire.info(f"PDF has {total_pages} pages.")

            # Store text separately for each page
            page_texts: list[str] = [""] * total_pages

            # Track pages where pypdf returns no text
            blank_pages: list[int] = []

            # Step 1: Extract text using pypdf
            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""

                if text.strip():
                    page_texts[i] = text
                else:
                    blank_pages.append(i)

            # Step 2: Fallback using pdfplumber
            if blank_pages:
                logfire.info(
                    f"pypdf returned blank on pages "
                    f"{[i + 1 for i in blank_pages]}. "
                    "Trying pdfplumber."
                )

                try:
                    import pdfplumber

                    with pdfplumber.open(file_path) as pdf:
                        for i in blank_pages:
                            fallback_text = pdf.pages[i].extract_text() or ""

                            if fallback_text.strip():
                                page_texts[i] = fallback_text

                except Exception as plumber_err:
                    logfire.warning(f"pdfplumber fallback failed: {plumber_err}")

            # Step 3: Combine pages in their original order
            full_text = "\n".join(page_texts)

            # Step 4: Log extraction result
            if not full_text.strip():
                logfire.warning(
                    f"No text extracted from {file_path}. "
                    "File may be fully image-based."
                )

            else:
                logfire.info(f"Extracted {len(full_text)} characters from {file_path}.")

            return full_text

        except Exception as e:
            logfire.error(f"PDF parse failed for {file_path}: {e}")
            raise


# result = parse_pdf(
#     r"DATA\noisy_data\5-Level Paging and 5-Level EPT - Intel - Revision 1.0 (December, 2016).pdf"
# )

# print(result)
